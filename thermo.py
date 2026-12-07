"""Module de calcul thermodynamique pour le cycle de Rankine OTEC à l'ammoniac.

Ce module est totalement indépendant de l'interface Streamlit et utilise CoolProp
avec le backend Peng-Robinson (« PR », comparable à DWSIM) ou le backend de
référence Helmholtz (« HEOS »).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Callable, Literal

import CoolProp.CoolProp as CP
import numpy as np

# Constantes de conversion d'unités
ATM_TO_PA: float = 101_325.0
KCAL_H_TO_KW: float = 4.184 / 3600.0
KW_TO_KCAL_H: float = 3600.0 / 4.184
KELVIN_OFFSET: float = 273.15
NH3_MOLAR_MASS_KG_MOL: float = 0.01703026
DEPTH_MIX_TARGET_VF: float = 0.1724

BackendType = Literal["PR", "HEOS"]
WaterModelType = Literal["IAPWS", "PR"]


class SimulationError(ValueError):
    """Erreur levée lorsque les paramètres d'entrée sont non physiques ou invalides."""


@dataclass(frozen=True)
class CycleInputs:
    """Paramètres d'entrée du cycle de Rankine OTEC à l'ammoniac."""

    backend: BackendType = "PR"
    # Courant 1 (entrée turbine)
    T1_C: float = 20.0
    m_nh3_kg_s: float = 1.0
    # Turbine X-1
    P2_Pa: float = 613_144.93
    eta_turbine: float = 0.75
    # Pompe PUMP-1
    eta_pompe: float = 0.75
    # Eau de surface (source chaude, HX-2)
    T_surf_in_C: float = 25.0
    P_surf_Pa: float = ATM_TO_PA
    m_surf_kg_s: float = 180.7714591
    # Eau profonde (source froide, HX-3)
    T_depth_in_C: float = 5.0
    P_depth_Pa: float = ATM_TO_PA
    m_depth_kg_s: float = 35.3563789
    # Pincement minimal souhaité au condenseur et corrections optionnelles DWSIM
    pinch_min_K: float = 1.0
    use_volume_translation: bool = False
    water_model: WaterModelType = "IAPWS"
    reproduce_dwsim_depth: bool = False


@dataclass(frozen=True)
class StreamState:
    """État thermodynamique complet d'un courant matière."""

    code: str
    nom: str
    fluide: str
    T_K: float
    P_Pa: float
    m_kg_s: float
    h_kJ_kg: float
    s_kJ_kgK: float
    vapor_fraction: float
    phase: str

    @property
    def T_C(self) -> float:
        """Température en degrés Celsius."""
        return self.T_K - KELVIN_OFFSET

    @property
    def P_atm(self) -> float:
        """Pression en atmosphères normales."""
        return self.P_Pa / ATM_TO_PA

    @property
    def m_g_s(self) -> float:
        """Débit massique en grammes par seconde."""
        return self.m_kg_s * 1000.0


@dataclass(frozen=True)
class EquipmentResults:
    """Résultats énergétiques et vérifications des équipements du procédé."""

    W_turb_kW: float
    W_turb_isentropic_kW: float
    W_pump_kW: float
    W_pump_isentropic_kW: float
    W_net_kW: float
    Q_cond_kW: float
    Q_evap_kW: float
    eta_therm: float
    eta_carnot: float
    carnot_ratio: float
    energy_balance_residual_kW: float
    # Pincements des échangeurs
    pinch_cond_K: float
    pinch_evap_K: float
    m_depth_min_kg_s: float | None
    cp_surf_kJ_kgK: float
    cp_depth_kJ_kgK: float
    # Écarts du Recycle R-1 (courant 1A vs courant 1)
    recycle_dT_K: float
    recycle_dP_Pa: float
    recycle_dh_kJ_kg: float
    recycle_ds_kJ_kgK: float
    # Point de bulle à P1 (pour le tracé exact sur le diagramme T-s)
    T_bubble_P1_C: float
    s_bubble_P1_kJ_kgK: float
    T2s_C: float
    # Paramètres calibrés des corrections optionnelles (None si inactives)
    volume_translation_c_m3_mol: float | None = None
    nh3_water_kij: float | None = None


@dataclass(frozen=True)
class DiagnosticMessage:
    """Message d'avertissement ou d'information issu des vérifications physiques."""

    niveau: Literal["error", "warning", "info"]
    equipement: str
    message: str


@dataclass(frozen=True)
class CycleResult:
    """Résultat complet de la simulation du cycle OTEC."""

    inputs: CycleInputs
    streams: dict[str, StreamState]
    equipment: EquipmentResults
    diagnostics: list[DiagnosticMessage] = field(default_factory=list)
    saturation_dome: dict[str, list[float]] = field(default_factory=dict)


# Valeurs de référence issues de la simulation DWSIM (Peng-Robinson)
# Utilisées uniquement pour comparer et valider les écarts (jamais dans les calculs).
DWSIM_REFERENCE: dict[str, float] = {
    "P1_Pa": 854_616.87,
    "P1_atm": 8.4344,
    "T2_K": 283.1501,
    "x2": 0.98468,
    "T3_K": 283.1501,
    "T4_K": 283.2271,
    "T1A_K": 293.1500,
    "W_turb_kW": 32.2096,
    "W_turb_kcal_h": 27_695.6,
    "W_pump_kW": 0.51675,
    "W_pump_kcal_h": 444.33,
    "W_net_kW": 31.6928,
    "Q_evap_kW": 1275.5253,
    "Q_cond_kW": 1243.8326,
    "eta_therm": 0.024847,
    "T_surf_out_K": 296.5842,
    "T_depth_out_K": 280.1933,
    "x_depth_in": 0.1724,
    "x_depth_out": 0.19005,
    "m_nh3_kg_s": 1.0,
}


def default_inputs() -> CycleInputs:
    """Retourne les paramètres par défaut du cas de référence DWSIM."""
    return CycleInputs()


def _bisect(
    fn: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-8,
    max_iter: int = 80,
) -> float:
    """Résout f(x) = 0 par dichotomie sur l'intervalle [a, b]."""
    fa = fn(a)
    fb = fn(b)
    if fa * fb > 0:
        raise SimulationError(
            f"Échec de calibration : pas de changement de signe sur [{a}, {b}]."
        )
    for _ in range(max_iter):
        mid = 0.5 * (a + b)
        fmid = fn(mid)
        if abs(fmid) < tol or abs(b - a) < tol:
            return mid
        if fa * fmid <= 0:
            b, fb = mid, fmid
        else:
            a, fa = mid, fmid
    return 0.5 * (a + b)


@lru_cache(maxsize=16)
def calibrate_volume_translation_c(P2_Pa: float) -> float:
    """Calibre le paramètre de translation de volume c (m³/mol) pour NH₃ PR.

    Calibré exclusivement à partir de la densité liquide saturée de référence HEOS à P2 :
        c = M_NH3 × (1 / ρ_PR − 1 / ρ_HEOS)
    """
    st_pr = CP.AbstractState("PR", "Ammonia")
    st_heos = CP.AbstractState("HEOS", "Ammonia")
    st_pr.update(CP.PQ_INPUTS, P2_Pa, 0.0)
    st_heos.update(CP.PQ_INPUTS, P2_Pa, 0.0)
    rho_pr = float(st_pr.rhomass())
    rho_heos = float(st_heos.rhomass())
    return NH3_MOLAR_MASS_KG_MOL * (1.0 / rho_pr - 1.0 / rho_heos)


@lru_cache(maxsize=8)
def calibrate_nh3_water_kij(
    T_ref_K: float = 278.15,
    P_ref_Pa: float = ATM_TO_PA,
    target_vf: float = DEPTH_MIX_TARGET_VF,
) -> float:
    """Calibre le paramètre binaire kij du mélange 50/50 mol NH₃-H₂O sous PR.

    Calibré pour reproduire la fraction vapeur d'entrée (0,1724 à 5 °C, 1 atm).
    """
    mix = CP.AbstractState("PR", "Ammonia&Water")
    mix.set_mole_fractions([0.5, 0.5])

    def _vf_error(kij: float) -> float:
        mix.set_binary_interaction_double(0, 1, "kij", kij)
        mix.update(CP.PT_INPUTS, P_ref_Pa, T_ref_K)
        if mix.phase() != CP.iphase_twophase:
            return -target_vf if mix.phase() == CP.iphase_liquid else 1.0 - target_vf
        return float(mix.Q()) - target_vf

    return float(_bisect(_vf_error, -0.5, 0.5))


def _create_nh3_state(
    backend: BackendType, use_volume_translation: bool, P2_Pa: float
) -> tuple[CP.AbstractState, float | None]:
    """Instancie l'objet CoolProp AbstractState pour NH₃ avec translation optionnelle."""
    state = CP.AbstractState(backend, "Ammonia")
    c_val: float | None = None
    if backend == "PR" and use_volume_translation:
        c_val = calibrate_volume_translation_c(P2_Pa)
        state.set_fluid_parameter_double(0, "c", c_val)
    return state, c_val


def _fluid_string(backend: BackendType, fluid: str = "Ammonia") -> str:
    """Construit l'identifiant de fluide CoolProp selon le backend."""
    return f"{backend}::{fluid}"


def _classify_phase_and_quality_state(
    h_J_kg: float, P_Pa: float, state: CP.AbstractState
) -> tuple[float, str]:
    """Détermine la fraction vapeur dans [0, 1] et le libellé de phase via AbstractState."""
    state.update(CP.PQ_INPUTS, P_Pa, 0.0)
    h_liq = float(state.hmass())
    state.update(CP.PQ_INPUTS, P2_Pa := P_Pa, 1.0)
    h_vap = float(state.hmass())
    tol = 1e-3  # J/kg

    if h_J_kg < h_liq - tol:
        return 0.0, "Liquide sous-refroidi"
    if abs(h_J_kg - h_liq) <= tol:
        return 0.0, "Liquide saturé"
    if h_J_kg > h_vap + tol:
        return 1.0, "Vapeur surchauffée"
    if abs(h_J_kg - h_vap) <= tol:
        return 1.0, "Vapeur saturée"

    x = (h_J_kg - h_liq) / (h_vap - h_liq)
    x_clamped = float(min(1.0, max(0.0, x)))
    return x_clamped, "Diphasique (L+V)"


def _mixture_quality_and_phase(state: CP.AbstractState) -> tuple[float, str]:
    """Retourne (fraction vapeur, libellé de phase) pour un état CoolProp déjà mis à jour."""
    ph = state.phase()
    if ph == CP.iphase_twophase:
        q = float(min(1.0, max(0.0, state.Q())))
        return q, "Diphasique (L+V)"
    if ph in (CP.iphase_gas, CP.iphase_supercritical_gas):
        return 1.0, "Vapeur"
    return 0.0, "Liquide"


def _validate_inputs(inputs: CycleInputs, nh3_fluid: str) -> None:
    """Valide la cohérence physique des paramètres avant les appels CoolProp."""
    if inputs.backend not in ("PR", "HEOS"):
        raise SimulationError(
            f"Backend thermodynamique inconnu : {inputs.backend!r} (attendu 'PR' ou 'HEOS')."
        )
    if inputs.water_model not in ("IAPWS", "PR"):
        raise SimulationError(
            f"Modèle d'eau inconnu : {inputs.water_model!r} (attendu 'IAPWS' ou 'PR')."
        )
    if inputs.m_nh3_kg_s <= 0:
        raise SimulationError("Le débit massique d'ammoniac doit être strictement positif.")
    if inputs.m_surf_kg_s <= 0:
        raise SimulationError("Le débit massique d'eau de surface doit être strictement positif.")
    if inputs.m_depth_kg_s <= 0:
        raise SimulationError("Le débit massique d'eau profonde doit être strictement positif.")
    if not (0.0 < inputs.eta_turbine <= 1.0):
        raise SimulationError("Le rendement isentropique de la turbine doit être compris dans ]0, 1].")
    if not (0.0 < inputs.eta_pompe <= 1.0):
        raise SimulationError("Le rendement de la pompe doit être compris dans ]0, 1].")
    if inputs.P2_Pa <= 0:
        raise SimulationError("La pression de sortie de la turbine (P2) doit être positive.")
    if inputs.pinch_min_K < 0:
        raise SimulationError("Le pincement minimal réglable doit être positif ou nul.")

    T1_K = inputs.T1_C + KELVIN_OFFSET
    Tmin = CP.PropsSI("Tmin", nh3_fluid)
    Tcrit = CP.PropsSI("Tcrit", nh3_fluid)
    if not (Tmin < T1_K < Tcrit - 0.5):
        raise SimulationError(
            f"La température T1 ({inputs.T1_C:.2f} °C) doit être comprise entre "
            f"{Tmin - KELVIN_OFFSET:.1f} °C et {Tcrit - KELVIN_OFFSET - 0.5:.1f} °C."
        )

    for label, T_C, P_Pa in (
        ("eau de surface", inputs.T_surf_in_C, inputs.P_surf_Pa),
        ("eau profonde", inputs.T_depth_in_C, inputs.P_depth_Pa),
    ):
        if P_Pa <= 0:
            raise SimulationError(f"La pression d'{label} doit être positive.")
        if not (0.0 <= T_C <= 99.0):
            raise SimulationError(
                f"La température d'{label} ({T_C:.2f} °C) doit être dans le domaine liquide [0, 99 °C]."
            )

    if inputs.T_surf_in_C <= inputs.T_depth_in_C:
        raise SimulationError(
            "La température d'eau de surface doit être strictement supérieure à celle de l'eau profonde."
        )


def compute_saturation_dome(
    backend: BackendType, T_min_C: float = -20.0, n_points: int = 80
) -> dict[str, list[float]]:
    """Calcule la cloche de saturation T-s de l'ammoniac pour le diagramme T-s."""
    fluid = _fluid_string(backend, "Ammonia")
    T_triple = CP.PropsSI("Ttriple", fluid) if backend == "HEOS" else CP.PropsSI("Tmin", fluid)
    T_crit = CP.PropsSI("Tcrit", fluid)
    s_crit = CP.PropsSI("S", "T", T_crit - 0.05, "Q", 0.5, fluid) / 1000.0

    T_start = max(T_min_C + KELVIN_OFFSET, T_triple + 2.0)
    T_end = T_crit - 0.2
    temperatures = np.linspace(T_start, T_end, n_points)

    T_liq_C: list[float] = []
    s_liq_kJ_kgK: list[float] = []
    T_vap_C: list[float] = []
    s_vap_kJ_kgK: list[float] = []

    for T_K in temperatures:
        try:
            s_l = CP.PropsSI("S", "T", float(T_K), "Q", 0.0, fluid) / 1000.0
            s_v = CP.PropsSI("S", "T", float(T_K), "Q", 1.0, fluid) / 1000.0
        except Exception:
            continue
        T_c = float(T_K) - KELVIN_OFFSET
        T_liq_C.append(T_c)
        s_liq_kJ_kgK.append(float(s_l))
        T_vap_C.append(T_c)
        s_vap_kJ_kgK.append(float(s_v))

    return {
        "T_C": T_liq_C + [float(T_crit) - KELVIN_OFFSET] + list(reversed(T_vap_C)),
        "s_kJ_kgK": s_liq_kJ_kgK + [float(s_crit)] + list(reversed(s_vap_kJ_kgK)),
        "T_liq_C": T_liq_C,
        "s_liq_kJ_kgK": s_liq_kJ_kgK,
        "T_vap_C": T_vap_C,
        "s_vap_kJ_kgK": s_vap_kJ_kgK,
    }


def simulate_cycle(inputs: CycleInputs) -> CycleResult:
    """Simule l'ensemble du cycle de Rankine OTEC à l'ammoniac et retourne les résultats."""
    nh3_fluid = _fluid_string(inputs.backend, "Ammonia")
    water_fluid = "HEOS::Water"

    _validate_inputs(inputs, nh3_fluid)

    nh3_state, c_applied = _create_nh3_state(
        inputs.backend, inputs.use_volume_translation, inputs.P2_Pa
    )

    # --- 1. Courant 1 : vapeur saturée à T1 ---
    T1_K = inputs.T1_C + KELVIN_OFFSET
    try:
        nh3_state.update(CP.QT_INPUTS, 1.0, T1_K)
        P1_Pa = float(nh3_state.p())
        h1_J = float(nh3_state.hmass())
        s1_J = float(nh3_state.smass())
    except Exception as exc:
        raise SimulationError(f"Échec CoolProp au courant 1 : {exc}") from exc

    if inputs.P2_Pa >= P1_Pa:
        raise SimulationError(
            f"La pression de sortie turbine P2 ({inputs.P2_Pa / ATM_TO_PA:.4f} atm) doit être "
            f"strictement inférieure à la pression haute P1 ({P1_Pa / ATM_TO_PA:.4f} atm)."
        )

    P_triple_est = float(CP.PropsSI("P", "T", 200.0, "Q", 0.0, nh3_fluid))
    if inputs.P2_Pa < P_triple_est:
        raise SimulationError(
            f"La pression P2 ({inputs.P2_Pa:.0f} Pa) est trop basse (inférieure au domaine de saturation utilisable)."
        )

    s1 = StreamState(
        code="1",
        nom="Entrée turbine",
        fluide="NH3",
        T_K=T1_K,
        P_Pa=P1_Pa,
        m_kg_s=inputs.m_nh3_kg_s,
        h_kJ_kg=h1_J / 1000.0,
        s_kJ_kgK=s1_J / 1000.0,
        vapor_fraction=1.0,
        phase="Vapeur saturée",
    )

    # --- 2. Turbine X-1 -> Courant 2 ---
    P2_Pa = inputs.P2_Pa
    try:
        nh3_state.update(CP.PSmass_INPUTS, P2_Pa, s1_J)
        h2s_J = float(nh3_state.hmass())
        T2s_K = float(nh3_state.T())
        h2_J = h1_J - inputs.eta_turbine * (h1_J - h2s_J)
        nh3_state.update(CP.HmassP_INPUTS, h2_J, P2_Pa)
        T2_K = float(nh3_state.T())
        s2_J = float(nh3_state.smass())
        x2, phase2 = _classify_phase_and_quality_state(h2_J, P2_Pa, nh3_state)
    except Exception as exc:
        raise SimulationError(f"Échec CoolProp dans la turbine X-1 : {exc}") from exc

    W_turb_kW = inputs.m_nh3_kg_s * (h1_J - h2_J) / 1000.0
    W_turb_iso_kW = inputs.m_nh3_kg_s * (h1_J - h2s_J) / 1000.0

    s2 = StreamState(
        code="2",
        nom="Sortie turbine",
        fluide="NH3",
        T_K=T2_K,
        P_Pa=P2_Pa,
        m_kg_s=inputs.m_nh3_kg_s,
        h_kJ_kg=h2_J / 1000.0,
        s_kJ_kgK=s2_J / 1000.0,
        vapor_fraction=x2,
        phase=phase2,
    )

    # --- 3. Condenseur HX-3 -> Courant 3 (liquide saturé à P2, Q = 0) ---
    try:
        nh3_state.update(CP.PQ_INPUTS, P2_Pa, 0.0)
        T3_K = float(nh3_state.T())
        h3_J = float(nh3_state.hmass())
        s3_J = float(nh3_state.smass())
    except Exception as exc:
        raise SimulationError(f"Échec CoolProp au condenseur HX-3 : {exc}") from exc

    Q_cond_kW = inputs.m_nh3_kg_s * (h2_J - h3_J) / 1000.0

    s3 = StreamState(
        code="3",
        nom="Sortie condenseur",
        fluide="NH3",
        T_K=T3_K,
        P_Pa=P2_Pa,
        m_kg_s=inputs.m_nh3_kg_s,
        h_kJ_kg=h3_J / 1000.0,
        s_kJ_kgK=s3_J / 1000.0,
        vapor_fraction=0.0,
        phase="Liquide saturé",
    )

    # --- 4. Pompe PUMP-1 -> Courant 4 ---
    try:
        nh3_state.update(CP.PSmass_INPUTS, P1_Pa, s3_J)
        h4s_J = float(nh3_state.hmass())
        h4_J = h3_J + (h4s_J - h3_J) / inputs.eta_pompe
        nh3_state.update(CP.HmassP_INPUTS, h4_J, P1_Pa)
        T4_K = float(nh3_state.T())
        s4_J = float(nh3_state.smass())
        x4, phase4 = _classify_phase_and_quality_state(h4_J, P1_Pa, nh3_state)
    except Exception as exc:
        raise SimulationError(f"Échec CoolProp dans la pompe PUMP-1 : {exc}") from exc

    W_pump_kW = inputs.m_nh3_kg_s * (h4_J - h3_J) / 1000.0
    W_pump_iso_kW = inputs.m_nh3_kg_s * (h4s_J - h3_J) / 1000.0

    s4 = StreamState(
        code="4",
        nom="Sortie pompe",
        fluide="NH3",
        T_K=T4_K,
        P_Pa=P1_Pa,
        m_kg_s=inputs.m_nh3_kg_s,
        h_kJ_kg=h4_J / 1000.0,
        s_kJ_kgK=s4_J / 1000.0,
        vapor_fraction=x4,
        phase=phase4,
    )

    # --- 5. Évaporateur HX-2 -> Courant 1A (vapeur saturée à P1) ---
    try:
        nh3_state.update(CP.PQ_INPUTS, P1_Pa, 1.0)
        T1A_K = float(nh3_state.T())
        h1A_J = float(nh3_state.hmass())
        s1A_J = float(nh3_state.smass())
        # Point de bulle côté évaporateur pour calcul exact du pincement interne
        nh3_state.update(CP.PQ_INPUTS, P1_Pa, 0.0)
        h_bubble_J = float(nh3_state.hmass())
        T_bubble_K = float(nh3_state.T())
        s_bubble_J = float(nh3_state.smass())
    except Exception as exc:
        raise SimulationError(f"Échec CoolProp à l'évaporateur HX-2 : {exc}") from exc

    Q_evap_kW = inputs.m_nh3_kg_s * (h1_J - h4_J) / 1000.0

    s1A = StreamState(
        code="1A",
        nom="Sortie évaporateur",
        fluide="NH3",
        T_K=T1A_K,
        P_Pa=P1_Pa,
        m_kg_s=inputs.m_nh3_kg_s,
        h_kJ_kg=h1A_J / 1000.0,
        s_kJ_kgK=s1A_J / 1000.0,
        vapor_fraction=1.0,
        phase="Vapeur saturée",
    )

    # --- 6. Eau de surface (HX-2) ---
    T_surf_in_K = inputs.T_surf_in_C + KELVIN_OFFSET
    if inputs.water_model == "PR":
        surf_water_state = CP.AbstractState("PR", "Water")
        surf_water_state.update(CP.PT_INPUTS, inputs.P_surf_Pa, T_surf_in_K)
        cp_surf_J = float(surf_water_state.cpmass())
        h_surf_in_J = float(surf_water_state.hmass())
        s_surf_in_J = float(surf_water_state.smass())
        h_surf_out_J = h_surf_in_J - (Q_evap_kW * 1000.0) / inputs.m_surf_kg_s
        surf_water_state.update(CP.HmassP_INPUTS, h_surf_out_J, inputs.P_surf_Pa)
        T_surf_out_K = float(surf_water_state.T())
        s_surf_out_J = float(surf_water_state.smass())
        surf_label = "H2O (PR)"
    else:
        cp_surf_J = float(CP.PropsSI("C", "T", T_surf_in_K, "P", inputs.P_surf_Pa, water_fluid))
        h_surf_in_J = float(CP.PropsSI("H", "T", T_surf_in_K, "P", inputs.P_surf_Pa, water_fluid))
        s_surf_in_J = float(CP.PropsSI("S", "T", T_surf_in_K, "P", inputs.P_surf_Pa, water_fluid))
        T_surf_out_K = T_surf_in_K - (Q_evap_kW * 1000.0) / (inputs.m_surf_kg_s * cp_surf_J)
        h_surf_out_J = h_surf_in_J - (Q_evap_kW * 1000.0) / inputs.m_surf_kg_s
        s_surf_out_J = s_surf_in_J + cp_surf_J * float(np.log(max(T_surf_out_K, 1.0) / T_surf_in_K))
        surf_label = "H2O"

    s_surf_in = StreamState(
        code="SW-IN",
        nom="Eau de surface entrée",
        fluide=surf_label,
        T_K=T_surf_in_K,
        P_Pa=inputs.P_surf_Pa,
        m_kg_s=inputs.m_surf_kg_s,
        h_kJ_kg=h_surf_in_J / 1000.0,
        s_kJ_kgK=s_surf_in_J / 1000.0,
        vapor_fraction=0.0,
        phase="Liquide",
    )
    s_surf_out = StreamState(
        code="SW-OUT",
        nom="Eau de surface sortie",
        fluide=surf_label,
        T_K=T_surf_out_K,
        P_Pa=inputs.P_surf_Pa,
        m_kg_s=inputs.m_surf_kg_s,
        h_kJ_kg=h_surf_out_J / 1000.0,
        s_kJ_kgK=s_surf_out_J / 1000.0,
        vapor_fraction=0.0,
        phase="Liquide",
    )

    # --- 7. Eau profonde (HX-3) ---
    T_depth_in_K = inputs.T_depth_in_C + KELVIN_OFFSET
    if inputs.water_model == "PR":
        depth_pure_state = CP.AbstractState("PR", "Water")
        depth_pure_state.update(CP.PT_INPUTS, inputs.P_depth_Pa, T_depth_in_K)
        cp_depth_J = float(depth_pure_state.cpmass())
        h_depth_pure_in_J = float(depth_pure_state.hmass())
        s_depth_pure_in_J = float(depth_pure_state.smass())
    else:
        cp_depth_J = float(CP.PropsSI("C", "T", T_depth_in_K, "P", inputs.P_depth_Pa, water_fluid))
        h_depth_pure_in_J = float(CP.PropsSI("H", "T", T_depth_in_K, "P", inputs.P_depth_Pa, water_fluid))
        s_depth_pure_in_J = float(CP.PropsSI("S", "T", T_depth_in_K, "P", inputs.P_depth_Pa, water_fluid))

    kij_applied: float | None = None
    if inputs.reproduce_dwsim_depth:
        kij_applied = calibrate_nh3_water_kij()
        mix_state = CP.AbstractState("PR", "Ammonia&Water")
        mix_state.set_mole_fractions([0.5, 0.5])
        mix_state.set_binary_interaction_double(0, 1, "kij", kij_applied)

        mix_state.update(CP.PT_INPUTS, inputs.P_depth_Pa, T_depth_in_K)
        h_depth_in_J = float(mix_state.hmass())
        s_depth_in_J = float(mix_state.smass())
        vf_depth_in, phase_depth_in = _mixture_quality_and_phase(mix_state)

        h_depth_out_J = h_depth_in_J + (Q_cond_kW * 1000.0) / inputs.m_depth_kg_s
        mix_state.update(CP.HmassP_INPUTS, h_depth_out_J, inputs.P_depth_Pa)
        T_depth_out_K = float(mix_state.T())
        s_depth_out_J = float(mix_state.smass())
        vf_depth_out, phase_depth_out = _mixture_quality_and_phase(mix_state)
        depth_fluid_label = "50% NH3 / 50% H2O (PR)"
    elif inputs.water_model == "PR":
        h_depth_in_J = h_depth_pure_in_J
        s_depth_in_J = s_depth_pure_in_J
        h_depth_out_J = h_depth_in_J + (Q_cond_kW * 1000.0) / inputs.m_depth_kg_s
        depth_pure_state.update(CP.HmassP_INPUTS, h_depth_out_J, inputs.P_depth_Pa)
        T_depth_out_K = float(depth_pure_state.T())
        s_depth_out_J = float(depth_pure_state.smass())
        vf_depth_in, phase_depth_in = 0.0, "Liquide"
        vf_depth_out, phase_depth_out = 0.0, "Liquide"
        depth_fluid_label = "H2O (PR)"
    else:
        h_depth_in_J = h_depth_pure_in_J
        s_depth_in_J = s_depth_pure_in_J
        T_depth_out_K = T_depth_in_K + (Q_cond_kW * 1000.0) / (inputs.m_depth_kg_s * cp_depth_J)
        h_depth_out_J = h_depth_in_J + (Q_cond_kW * 1000.0) / inputs.m_depth_kg_s
        s_depth_out_J = s_depth_in_J + cp_depth_J * float(np.log(max(T_depth_out_K, 1.0) / T_depth_in_K))
        vf_depth_in, phase_depth_in = 0.0, "Liquide"
        vf_depth_out, phase_depth_out = 0.0, "Liquide"
        depth_fluid_label = "H2O"

    s_depth_in = StreamState(
        code="DW-IN",
        nom="Eau profonde entrée",
        fluide=depth_fluid_label,
        T_K=T_depth_in_K,
        P_Pa=inputs.P_depth_Pa,
        m_kg_s=inputs.m_depth_kg_s,
        h_kJ_kg=h_depth_in_J / 1000.0,
        s_kJ_kgK=s_depth_in_J / 1000.0,
        vapor_fraction=vf_depth_in,
        phase=phase_depth_in,
    )
    s_depth_out = StreamState(
        code="DW-OUT",
        nom="Eau profonde sortie",
        fluide=depth_fluid_label,
        T_K=T_depth_out_K,
        P_Pa=inputs.P_depth_Pa,
        m_kg_s=inputs.m_depth_kg_s,
        h_kJ_kg=h_depth_out_J / 1000.0,
        s_kJ_kgK=s_depth_out_J / 1000.0,
        vapor_fraction=vf_depth_out,
        phase=phase_depth_out,
    )

    # --- 8. Bilans globaux et rendements ---
    W_net_kW = W_turb_kW - W_pump_kW
    eta_therm = W_net_kW / Q_evap_kW if Q_evap_kW > 0 else 0.0
    eta_carnot = 1.0 - (T_depth_in_K / T_surf_in_K)
    carnot_ratio = eta_therm / eta_carnot if eta_carnot > 0 else 0.0
    residual_kW = Q_evap_kW - Q_cond_kW - W_net_kW

    # --- 9. Pincements et débit minimal d'eau profonde (eau pure) ---
    # Évaporateur HX-2 (contre-courant) :
    # Extrémité chaude (T_surf_in - T1A), point de bulle NH3 (T_surf_bubble - T_bubble), extrémité froide (T_surf_out - T4)
    Q_lat_evap_W = inputs.m_nh3_kg_s * (h1A_J - h_bubble_J)
    T_surf_at_bubble_K = T_surf_in_K - Q_lat_evap_W / (inputs.m_surf_kg_s * cp_surf_J)
    pinch_evap_K = min(
        T_surf_in_K - T1A_K,
        T_surf_at_bubble_K - T_bubble_K,
        T_surf_out_K - T4_K,
    )

    # Condenseur HX-3 (contre-courant) :
    # L'ammoniac condense à T3_K (si surchauffé en 2, point de rosée également à T3_K)
    pinch_cond_K = min(T2_K - T_depth_out_K, T3_K - T_depth_out_K, T3_K - T_depth_in_K)

    # Débit minimal d'eau profonde PURE pour respecter pinch_min_K
    T_depth_out_max_K = T3_K - inputs.pinch_min_K
    if T_depth_out_max_K > T_depth_in_K:
        m_depth_min_kg_s: float | None = (Q_cond_kW * 1000.0) / (
            cp_depth_J * (T_depth_out_max_K - T_depth_in_K)
        )
    else:
        m_depth_min_kg_s = None

    # --- Diagnostics physiques (Second principe, diphasique, débit eau) ---
    diagnostics: list[DiagnosticMessage] = []

    if not (0.0 < x2 < 1.0):
        diagnostics.append(
            DiagnosticMessage(
                niveau="error",
                equipement="Turbine X-1",
                message=(
                    f"Le courant 2 n'est pas diphasique (fraction vapeur x2 = {x2:.4f}, "
                    f"phase : {phase2}). Ajustez P2 ou T1."
                ),
            )
        )

    if T_surf_out_K <= 273.15:
        diagnostics.append(
            DiagnosticMessage(
                niveau="error",
                equipement="Évaporateur HX-2",
                message=(
                    f"L'eau de surface gèlerait en sortie ({T_surf_out_K - KELVIN_OFFSET:.2f} °C) : "
                    "augmentez le débit d'eau de surface."
                ),
            )
        )

    if pinch_evap_K <= 0.0:
        diagnostics.append(
            DiagnosticMessage(
                niveau="error",
                equipement="Évaporateur HX-2",
                message=(
                    f"Violation du second principe dans HX-2 : pincement négatif ou nul "
                    f"({pinch_evap_K:.2f} K). L'eau de surface est trop froide ou son débit est insuffisant."
                ),
            )
        )
    elif pinch_evap_K < inputs.pinch_min_K:
        diagnostics.append(
            DiagnosticMessage(
                niveau="warning",
                equipement="Évaporateur HX-2",
                message=(
                    f"Pincement faible dans HX-2 ({pinch_evap_K:.2f} K < {inputs.pinch_min_K:.2f} K)."
                ),
            )
        )

    if inputs.reproduce_dwsim_depth:
        min_txt = f"{m_depth_min_kg_s:.2f} kg/s" if m_depth_min_kg_s is not None else "impossible"
        diagnostics.append(
            DiagnosticMessage(
                niveau="info",
                equipement="Condenseur HX-3",
                message=(
                    f"Mode DWSIM activé (kij = {kij_applied:.4f}) : le courant froid est un mélange "
                    f"50 % NH3 / 50 % H2O (sortie calculée : {T_depth_out_K - KELVIN_OFFSET:.3f} °C, "
                    f"x = {vf_depth_out:.4f}). Ce mélange n'a pas de sens physique pour de l'eau de mer "
                    f"et sert uniquement à reproduire le fichier DWSIM. Avec de l'eau pure et un pincement "
                    f"de {inputs.pinch_min_K:.1f} K, le débit minimal requis serait de {min_txt}."
                ),
            )
        )
    else:
        if m_depth_min_kg_s is None:
            diagnostics.append(
                DiagnosticMessage(
                    niveau="error",
                    equipement="Condenseur HX-3",
                    message=(
                        f"Impossible de condenser l'ammoniac à {T3_K - KELVIN_OFFSET:.2f} °C avec une eau profonde à "
                        f"{inputs.T_depth_in_C:.2f} °C et un pincement de {inputs.pinch_min_K:.2f} K."
                    ),
                )
            )
        elif pinch_cond_K <= 0.0:
            diagnostics.append(
                DiagnosticMessage(
                    niveau="error",
                    equipement="Condenseur HX-3",
                    message=(
                        f"Débit d'eau profonde insuffisant ({inputs.m_depth_kg_s:.2f} kg/s < {m_depth_min_kg_s:.2f} kg/s) : "
                        f"la température de sortie de l'eau ({T_depth_out_K - KELVIN_OFFSET:.2f} °C) dépasse "
                        f"celle de l'ammoniac ({T3_K - KELVIN_OFFSET:.2f} °C), ce qui viole le second principe "
                        f"(pincement = {pinch_cond_K:.2f} K)."
                    ),
                )
            )
        elif inputs.m_depth_kg_s < m_depth_min_kg_s:
            diagnostics.append(
                DiagnosticMessage(
                    niveau="warning",
                    equipement="Condenseur HX-3",
                    message=(
                        f"Débit d'eau profonde ({inputs.m_depth_kg_s:.2f} kg/s) inférieur au minimum requis "
                        f"({m_depth_min_kg_s:.2f} kg/s) pour un pincement de {inputs.pinch_min_K:.2f} K "
                        f"(pincement actuel : {pinch_cond_K:.2f} K)."
                    ),
                )
            )

    if W_net_kW <= 0.0:
        diagnostics.append(
            DiagnosticMessage(
                niveau="error",
                equipement="Bilan global",
                message=f"La puissance nette du cycle est négative ou nulle ({W_net_kW:.3f} kW).",
            )
        )

    equipment = EquipmentResults(
        W_turb_kW=W_turb_kW,
        W_turb_isentropic_kW=W_turb_iso_kW,
        W_pump_kW=W_pump_kW,
        W_pump_isentropic_kW=W_pump_iso_kW,
        W_net_kW=W_net_kW,
        Q_cond_kW=Q_cond_kW,
        Q_evap_kW=Q_evap_kW,
        eta_therm=eta_therm,
        eta_carnot=eta_carnot,
        carnot_ratio=carnot_ratio,
        energy_balance_residual_kW=residual_kW,
        pinch_cond_K=pinch_cond_K,
        pinch_evap_K=pinch_evap_K,
        m_depth_min_kg_s=m_depth_min_kg_s,
        cp_surf_kJ_kgK=cp_surf_J / 1000.0,
        cp_depth_kJ_kgK=cp_depth_J / 1000.0,
        recycle_dT_K=abs(T1A_K - T1_K),
        recycle_dP_Pa=0.0,
        recycle_dh_kJ_kg=abs(h1A_J - h1_J) / 1000.0,
        recycle_ds_kJ_kgK=abs(s1A_J - s1_J) / 1000.0,
        T_bubble_P1_C=T_bubble_K - KELVIN_OFFSET,
        s_bubble_P1_kJ_kgK=s_bubble_J / 1000.0,
        T2s_C=T2s_K - KELVIN_OFFSET,
        volume_translation_c_m3_mol=c_applied,
        nh3_water_kij=kij_applied,
    )

    streams = {
        "1": s1,
        "2": s2,
        "3": s3,
        "4": s4,
        "1A": s1A,
        "SW-IN": s_surf_in,
        "SW-OUT": s_surf_out,
        "DW-IN": s_depth_in,
        "DW-OUT": s_depth_out,
    }

    dome = compute_saturation_dome(inputs.backend)

    return CycleResult(
        inputs=inputs,
        streams=streams,
        equipment=equipment,
        diagnostics=diagnostics,
        saturation_dome=dome,
    )


@dataclass(frozen=True)
class ComparisonRow:
    """Ligne de comparaison entre la simulation Python et la référence DWSIM."""

    grandeur: str
    unite: str
    dwsim: float
    python: float
    ecart_pct: float
    ecart_abs: float
    remarque: str = ""


def build_dwsim_comparison(result: CycleResult) -> list[ComparisonRow]:
    """Construit le tableau de comparaison entre le résultat Python et DWSIM."""
    s = result.streams
    eq = result.equipment

    depth_note = (
        f"Mélange 50/50 NH3-H2O PR (kij={eq.nh3_water_kij:.4f})"
        if result.inputs.reproduce_dwsim_depth and eq.nh3_water_kij is not None
        else "Eau pure (dans DWSIM : mélange 50/50 NH3-H2O)"
    )
    pump_note = (
        f"Translation de volume PR (c={eq.volume_translation_c_m3_mol:.2e} m³/mol)"
        if eq.volume_translation_c_m3_mol is not None
        else "Écart attendu 10-12 % (densité liquide PR)"
    )

    items: list[tuple[str, str, float, float, str]] = [
        ("Pression courant 1 (P1)", "Pa", DWSIM_REFERENCE["P1_Pa"], s["1"].P_Pa, ""),
        ("Température sortie turbine (T2)", "K", DWSIM_REFERENCE["T2_K"], s["2"].T_K, ""),
        ("Fraction vapeur sortie turbine (x2)", "-", DWSIM_REFERENCE["x2"], s["2"].vapor_fraction, ""),
        ("Température sortie condenseur (T3)", "K", DWSIM_REFERENCE["T3_K"], s["3"].T_K, ""),
        ("Température sortie pompe (T4)", "K", DWSIM_REFERENCE["T4_K"], s["4"].T_K, ""),
        ("Température sortie évaporateur (T1A)", "K", DWSIM_REFERENCE["T1A_K"], s["1A"].T_K, ""),
        ("Puissance turbine (E1)", "kW", DWSIM_REFERENCE["W_turb_kW"], eq.W_turb_kW, ""),
        ("Puissance pompe (E4)", "kW", DWSIM_REFERENCE["W_pump_kW"], eq.W_pump_kW, pump_note),
        ("Chaleur évaporateur (HX-2)", "kW", DWSIM_REFERENCE["Q_evap_kW"], eq.Q_evap_kW, ""),
        ("Chaleur condenseur (HX-3)", "kW", DWSIM_REFERENCE["Q_cond_kW"], eq.Q_cond_kW, ""),
        ("Température eau de surface sortie", "K", DWSIM_REFERENCE["T_surf_out_K"], s["SW-OUT"].T_K, ""),
        ("Température eau profonde sortie", "K", DWSIM_REFERENCE["T_depth_out_K"], s["DW-OUT"].T_K, depth_note),
    ]

    rows: list[ComparisonRow] = []
    for grandeur, unite, ref_val, py_val, remarque in items:
        ecart_abs = py_val - ref_val
        ecart_pct = abs(ecart_abs) / abs(ref_val) * 100.0 if ref_val != 0 else 0.0
        rows.append(
            ComparisonRow(
                grandeur=grandeur,
                unite=unite,
                dwsim=ref_val,
                python=py_val,
                ecart_pct=ecart_pct,
                ecart_abs=ecart_abs,
                remarque=remarque,
            )
        )
    return rows


@dataclass(frozen=True)
class MultiComparisonRow:
    """Ligne comparant DWSIM avec PR brut, PR corrigé (A+B+C) et HEOS."""

    grandeur: str
    unite: str
    is_temperature: bool
    dwsim: float
    pr_brut: float
    ecart_pr_brut: float  # K si température, % sinon (signé : Python - DWSIM ou % relatif)
    pr_corrige: float
    ecart_pr_corrige: float
    heos: float
    ecart_heos: float
    remarque: str = ""


def build_full_dwsim_comparison(base_inputs: CycleInputs) -> list[MultiComparisonRow]:
    """Compare DWSIM aux 3 configurations Python : PR brut, PR corrigé (A+B+C) et HEOS."""
    res_raw = simulate_cycle(
        replace(
            base_inputs,
            backend="PR",
            use_volume_translation=False,
            water_model="IAPWS",
            reproduce_dwsim_depth=False,
        )
    )
    res_corr = simulate_cycle(
        replace(
            base_inputs,
            backend="PR",
            use_volume_translation=True,
            water_model="PR",
            reproduce_dwsim_depth=True,
        )
    )
    res_heos = simulate_cycle(
        replace(
            base_inputs,
            backend="HEOS",
            use_volume_translation=False,
            water_model="IAPWS",
            reproduce_dwsim_depth=False,
        )
    )

    def _dev(py_val: float, ref_val: float, is_temp: bool) -> float:
        if is_temp:
            return py_val - ref_val
        return (py_val - ref_val) / abs(ref_val) * 100.0 if ref_val != 0 else 0.0

    items: list[tuple[str, str, bool, float, float, float, float, str]] = [
        (
            "Pression haute (P1)",
            "Pa",
            False,
            DWSIM_REFERENCE["P1_Pa"],
            res_raw.streams["1"].P_Pa,
            res_corr.streams["1"].P_Pa,
            res_heos.streams["1"].P_Pa,
            "",
        ),
        (
            "Température sortie turbine (T2)",
            "K",
            True,
            DWSIM_REFERENCE["T2_K"],
            res_raw.streams["2"].T_K,
            res_corr.streams["2"].T_K,
            res_heos.streams["2"].T_K,
            "",
        ),
        (
            "Fraction vapeur sortie turbine (x2)",
            "-",
            False,
            DWSIM_REFERENCE["x2"],
            res_raw.streams["2"].vapor_fraction,
            res_corr.streams["2"].vapor_fraction,
            res_heos.streams["2"].vapor_fraction,
            "",
        ),
        (
            "Température sortie condenseur (T3)",
            "K",
            True,
            DWSIM_REFERENCE["T3_K"],
            res_raw.streams["3"].T_K,
            res_corr.streams["3"].T_K,
            res_heos.streams["3"].T_K,
            "",
        ),
        (
            "Température sortie pompe (T4)",
            "K",
            True,
            DWSIM_REFERENCE["T4_K"],
            res_raw.streams["4"].T_K,
            res_corr.streams["4"].T_K,
            res_heos.streams["4"].T_K,
            "",
        ),
        (
            "Température sortie évaporateur (T1A)",
            "K",
            True,
            DWSIM_REFERENCE["T1A_K"],
            res_raw.streams["1A"].T_K,
            res_corr.streams["1A"].T_K,
            res_heos.streams["1A"].T_K,
            "",
        ),
        (
            "Puissance turbine (E1)",
            "kW",
            False,
            DWSIM_REFERENCE["W_turb_kW"],
            res_raw.equipment.W_turb_kW,
            res_corr.equipment.W_turb_kW,
            res_heos.equipment.W_turb_kW,
            "Correction A : translation de volume NH3",
        ),
        (
            "Puissance pompe (E4)",
            "kW",
            False,
            DWSIM_REFERENCE["W_pump_kW"],
            res_raw.equipment.W_pump_kW,
            res_corr.equipment.W_pump_kW,
            res_heos.equipment.W_pump_kW,
            "Correction A : densité liquide PR recalée sur HEOS",
        ),
        (
            "Puissance nette (W_net)",
            "kW",
            False,
            DWSIM_REFERENCE["W_net_kW"],
            res_raw.equipment.W_net_kW,
            res_corr.equipment.W_net_kW,
            res_heos.equipment.W_net_kW,
            "",
        ),
        (
            "Chaleur évaporateur (HX-2)",
            "kW",
            False,
            DWSIM_REFERENCE["Q_evap_kW"],
            res_raw.equipment.Q_evap_kW,
            res_corr.equipment.Q_evap_kW,
            res_heos.equipment.Q_evap_kW,
            "",
        ),
        (
            "Chaleur condenseur (HX-3)",
            "kW",
            False,
            DWSIM_REFERENCE["Q_cond_kW"],
            res_raw.equipment.Q_cond_kW,
            res_corr.equipment.Q_cond_kW,
            res_heos.equipment.Q_cond_kW,
            "",
        ),
        (
            "Rendement thermique (η_th)",
            "%",
            False,
            DWSIM_REFERENCE["eta_therm"] * 100.0,
            res_raw.equipment.eta_therm * 100.0,
            res_corr.equipment.eta_therm * 100.0,
            res_heos.equipment.eta_therm * 100.0,
            "",
        ),
        (
            "Température eau de surface sortie",
            "K",
            True,
            DWSIM_REFERENCE["T_surf_out_K"],
            res_raw.streams["SW-OUT"].T_K,
            res_corr.streams["SW-OUT"].T_K,
            res_heos.streams["SW-OUT"].T_K,
            "Correction B : eau en PR (sinon IAPWS)",
        ),
        (
            "Température eau profonde sortie",
            "K",
            True,
            DWSIM_REFERENCE["T_depth_out_K"],
            res_raw.streams["DW-OUT"].T_K,
            res_corr.streams["DW-OUT"].T_K,
            res_heos.streams["DW-OUT"].T_K,
            "Correction C : mélange 50/50 NH3-H2O vs eau pure",
        ),
        (
            "Fraction vapeur eau profonde sortie",
            "-",
            False,
            DWSIM_REFERENCE["x_depth_out"],
            res_raw.streams["DW-OUT"].vapor_fraction,
            res_corr.streams["DW-OUT"].vapor_fraction,
            res_heos.streams["DW-OUT"].vapor_fraction,
            "Correction C : 0 en eau pure, ~0,191 en 50/50",
        ),
    ]

    return [
        MultiComparisonRow(
            grandeur=g,
            unite=u,
            is_temperature=is_t,
            dwsim=dw,
            pr_brut=raw_v,
            ecart_pr_brut=_dev(raw_v, dw, is_t),
            pr_corrige=corr_v,
            ecart_pr_corrige=_dev(corr_v, dw, is_t),
            heos=heos_v,
            ecart_heos=_dev(heos_v, dw, is_t),
            remarque=rem,
        )
        for g, u, is_t, dw, raw_v, corr_v, heos_v, rem in items
    ]

