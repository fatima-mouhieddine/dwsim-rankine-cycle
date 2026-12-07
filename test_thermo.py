"""Tests unitaires de validation du modèle thermodynamique (thermo.py)."""

from __future__ import annotations

import pytest

from thermo import (
    ATM_TO_PA,
    DWSIM_REFERENCE,
    KCAL_H_TO_KW,
    KW_TO_KCAL_H,
    CycleInputs,
    SimulationError,
    build_dwsim_comparison,
    build_full_dwsim_comparison,
    calibrate_nh3_water_kij,
    calibrate_volume_translation_c,
    default_inputs,
    simulate_cycle,
)


def test_pr_matches_dwsim_reference() -> None:
    """Vérifie la concordance du backend Peng-Robinson avec les valeurs DWSIM."""
    res = simulate_cycle(default_inputs())
    s = res.streams
    eq = res.equipment

    # P1 ≈ 8,4344 atm (±0,5 %)
    assert s["1"].P_atm == pytest.approx(DWSIM_REFERENCE["P1_atm"], rel=0.005)
    # W_turbine ≈ 32,210 kW (±1 %)
    assert eq.W_turb_kW == pytest.approx(DWSIM_REFERENCE["W_turb_kW"], rel=0.01)
    # Q_evap ≈ 1275,5 kW (±1 %)
    assert eq.Q_evap_kW == pytest.approx(DWSIM_REFERENCE["Q_evap_kW"], rel=0.01)
    # Q_cond ≈ 1243,8 kW (±1 %)
    assert eq.Q_cond_kW == pytest.approx(DWSIM_REFERENCE["Q_cond_kW"], rel=0.01)
    # Fraction vapeur sortie turbine x2 ≈ 0,98468 (±0,5 %)
    assert s["2"].vapor_fraction == pytest.approx(DWSIM_REFERENCE["x2"], rel=0.005)
    # Températures à moins de 1 % (en Kelvin)
    assert s["2"].T_K == pytest.approx(DWSIM_REFERENCE["T2_K"], rel=0.01)
    assert s["3"].T_K == pytest.approx(DWSIM_REFERENCE["T3_K"], rel=0.01)
    assert s["4"].T_K == pytest.approx(DWSIM_REFERENCE["T4_K"], rel=0.01)
    assert s["1A"].T_K == pytest.approx(DWSIM_REFERENCE["T1A_K"], rel=0.01)
    assert s["SW-OUT"].T_K == pytest.approx(DWSIM_REFERENCE["T_surf_out_K"], rel=0.01)


def test_energy_balance_and_recycle_closure() -> None:
    """Vérifie la fermeture du bilan énergétique global et du recycle R-1."""
    for backend in ("PR", "HEOS"):
        res = simulate_cycle(CycleInputs(backend=backend))
        eq = res.equipment

        # Q_evap - Q_cond - W_net ≈ 0
        assert abs(eq.energy_balance_residual_kW) < 1e-6
        assert eq.W_net_kW == pytest.approx(eq.W_turb_kW - eq.W_pump_kW, rel=1e-9)

        # Courant 1A identique au courant 1
        assert eq.recycle_dT_K < 1e-4
        assert eq.recycle_dP_Pa == 0.0
        assert eq.recycle_dh_kJ_kg < 1e-4
        assert eq.recycle_ds_kJ_kgK < 1e-5

        # Rendement de Carnot (5 °C et 25 °C)
        expected_carnot = 1.0 - 278.15 / 298.15
        assert eq.eta_carnot == pytest.approx(expected_carnot, rel=1e-9)
        assert 0.0 < eq.eta_therm < eq.eta_carnot


def test_depth_water_minimum_flow_and_dwsim_mode() -> None:
    """Vérifie le calcul du débit minimal d'eau profonde et le mode DWSIM."""
    res_pure = simulate_cycle(default_inputs())
    eq = res_pure.equipment

    # Avec de l'eau pure et pincement 1 K, il faut environ 73 kg/s
    assert eq.m_depth_min_kg_s is not None
    assert 70.0 <= eq.m_depth_min_kg_s <= 78.0
    # Le débit par défaut (35,36 kg/s) doit générer une erreur sur HX-3
    assert eq.pinch_cond_K < 0.0
    assert any(
        d.niveau == "error" and "HX-3" in d.equipement for d in res_pure.diagnostics
    )

    # Avec un débit suffisant (ex: 80 kg/s), le pincement redevient > 1 K
    res_ok = simulate_cycle(CycleInputs(m_depth_kg_s=80.0))
    assert res_ok.equipment.pinch_cond_K > 1.0
    assert not any(d.niveau == "error" for d in res_ok.diagnostics)

    # Mode reproduction DWSIM (50/50 NH3-H2O calculé par PR + kij calibré)
    res_dwsim = simulate_cycle(CycleInputs(reproduce_dwsim_depth=True))
    assert res_dwsim.streams["DW-IN"].vapor_fraction == pytest.approx(0.1724, abs=0.001)
    assert res_dwsim.streams["DW-OUT"].T_K == pytest.approx(
        DWSIM_REFERENCE["T_depth_out_K"], abs=0.5
    )


def test_validation_errors_on_invalid_inputs() -> None:
    """Vérifie que les cas non physiques lèvent une SimulationError explicite."""
    # P2 >= P1 (P1 ≈ 8,55 bar)
    with pytest.raises(SimulationError):
        simulate_cycle(CycleInputs(P2_Pa=900_000.0))

    # Débit nul
    with pytest.raises(SimulationError):
        simulate_cycle(CycleInputs(m_nh3_kg_s=0.0))

    # Rendement hors ]0, 1]
    with pytest.raises(SimulationError):
        simulate_cycle(CycleInputs(eta_turbine=0.0))
    with pytest.raises(SimulationError):
        simulate_cycle(CycleInputs(eta_pompe=1.2))

    # Source chaude plus froide que la source froide
    with pytest.raises(SimulationError):
        simulate_cycle(CycleInputs(T_surf_in_C=10.0, T_depth_in_C=15.0))


def test_unit_conversions_and_comparison_table() -> None:
    """Vérifie les facteurs de conversion et la génération du tableau DWSIM."""
    assert ATM_TO_PA == 101_325.0
    assert KCAL_H_TO_KW == pytest.approx(4.184 / 3600.0, rel=1e-12)
    assert KW_TO_KCAL_H * KCAL_H_TO_KW == pytest.approx(1.0, rel=1e-12)

    res = simulate_cycle(default_inputs())
    rows = build_dwsim_comparison(res)
    assert len(rows) == 12
    # Tous les écarts sauf pompe et eau profonde pure doivent être < 1 %
    for row in rows:
        if "pompe" not in row.grandeur.lower() and "profonde" not in row.grandeur.lower():
            assert row.ecart_pct < 1.0, f"Écart trop élevé sur {row.grandeur}: {row.ecart_pct}%"


def test_raw_modes_unchanged_without_corrections() -> None:
    """Vérifie que les modes PR brut et HEOS sans correction gardent exactement les valeurs attendues."""
    res_pr = simulate_cycle(CycleInputs(backend="PR"))
    assert res_pr.equipment.W_turb_kW == pytest.approx(32.2519, abs=1e-3)
    assert res_pr.equipment.W_pump_kW == pytest.approx(0.5766, abs=1e-3)
    assert res_pr.streams["SW-OUT"].T_K == pytest.approx(296.4627, abs=1e-3)
    assert res_pr.streams["DW-OUT"].T_K == pytest.approx(286.5154, abs=1e-3)
    assert res_pr.equipment.volume_translation_c_m3_mol is None
    assert res_pr.equipment.nh3_water_kij is None

    res_heos = simulate_cycle(CycleInputs(backend="HEOS"))
    assert res_heos.equipment.W_turb_kW == pytest.approx(31.4981, abs=1e-3)
    assert res_heos.equipment.W_pump_kW == pytest.approx(0.5203, abs=1e-3)
    assert res_heos.equipment.Q_evap_kW == pytest.approx(1233.2906, abs=1e-2)
    assert res_heos.equipment.Q_cond_kW == pytest.approx(1202.3128, abs=1e-2)


def test_all_dwsim_corrections_enabled() -> None:
    """Valide toutes les tolérances DWSIM avec les corrections A, B et C activées."""
    c_val = calibrate_volume_translation_c(613_144.93)
    kij_val = calibrate_nh3_water_kij()
    assert 2.5e-6 <= c_val <= 4.0e-6
    assert -0.35 <= kij_val <= -0.15

    res = simulate_cycle(
        CycleInputs(
            backend="PR",
            use_volume_translation=True,
            water_model="PR",
            reproduce_dwsim_depth=True,
        )
    )
    eq = res.equipment
    s = res.streams

    # Pompe : écart < 1 % par rapport à 0,51675 kW
    assert eq.W_pump_kW == pytest.approx(0.51675, rel=0.01)
    # Turbine : écart < 0,3 % par rapport à 32,2096 kW
    assert eq.W_turb_kW == pytest.approx(32.2096, rel=0.003)
    # Eau de surface sortie : écart < 0,05 K par rapport à 296,584 K
    assert s["SW-OUT"].T_K == pytest.approx(296.584, abs=0.05)
    # Fraction vapeur d'entrée du mélange : 0,1724 ± 0,001
    assert s["DW-IN"].vapor_fraction == pytest.approx(0.1724, abs=0.001)
    # Eau profonde sortie : écart < 0,5 K par rapport à 280,193 K
    assert s["DW-OUT"].T_K == pytest.approx(280.193, abs=0.5)
    # Bilan énergétique fermé même avec les corrections
    assert abs(eq.energy_balance_residual_kW) < 1e-6

    # Vérifie le tableau comparatif complet (DWSIM | PR brut | PR corrigé | HEOS)
    multi = build_full_dwsim_comparison(default_inputs())
    assert len(multi) >= 12
