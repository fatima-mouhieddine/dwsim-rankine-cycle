"""Application web Streamlit — Simulation du cycle de Rankine OTEC à l'ammoniac."""

from __future__ import annotations

import base64
import os
import sys
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit import runtime as st_runtime
from streamlit.web import cli as st_cli

from pfd import generate_pfd_svg
from thermo import (
    ATM_TO_PA,
    KW_TO_KCAL_H,
    CycleInputs,
    CycleResult,
    SimulationError,
    StreamState,
    build_full_dwsim_comparison,
    simulate_cycle,
)

# Valeurs par défaut des widgets de la barre latérale
_DEFAULTS: dict[str, Any] = {
    "backend_label": "Peng-Robinson (comme DWSIM)",
    "use_volume_translation": False,
    "water_model_pr": False,
    "T1_C": 20.0,
    "m_nh3_g_s": 1000.0,
    "P2_Pa": 613_144.93,
    "eta_turbine_pct": 75.0,
    "eta_pompe_pct": 75.0,
    "T_surf_in_C": 25.0,
    "P_surf_atm": 1.0,
    "m_surf_kg_s": 180.7714591,
    "T_depth_in_C": 5.0,
    "P_depth_atm": 1.0,
    "m_depth_kg_s": 35.3563789,
    "pinch_min_K": 1.0,
    "reproduce_dwsim_depth": False,
}


def _init_session_state() -> None:
    """Initialise les clés de session Streamlit avec les valeurs par défaut."""
    for key, val in _DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _reset_defaults() -> None:
    """Callback réinitialisant tous les champs aux valeurs du professeur."""
    for key, val in _DEFAULTS.items():
        st.session_state[key] = val


def _render_sidebar() -> CycleInputs:
    """Affiche la barre latérale de configuration et retourne les entrées du cycle."""
    st.sidebar.header("Paramètres de simulation")

    st.sidebar.button(
        "Réinitialiser aux valeurs du professeur",
        on_click=_reset_defaults,
        width="stretch",
        type="secondary",
    )

    backend_choice = st.sidebar.radio(
        "Modèle thermodynamique (NH₃)",
        options=("Peng-Robinson (comme DWSIM)", "Référence (HEOS)"),
        key="backend_label",
        help="PR reproduit la méthode Peng-Robinson de DWSIM ; HEOS est l'équation d'état de référence.",
    )
    backend = "PR" if backend_choice.startswith("Peng-Robinson") else "HEOS"

    with st.sidebar.expander("Corrections optionnelles (DWSIM)", expanded=True):
        use_volume_translation = st.checkbox(
            "Correction A : translation de volume NH₃ (pompe)",
            key="use_volume_translation",
            disabled=(backend != "PR"),
            help=(
                "Applique la translation de volume c = M_NH3 × (1/ρ_PR − 1/ρ_HEOS) ≈ 3,20×10⁻⁶ m³/mol "
                "sur NH₃ en mode PR (calibrée via HEOS à P2, sans utiliser DWSIM). Sans effet en mode HEOS."
            ),
        )
        water_model_pr = st.checkbox(
            "Correction B : eau en Peng-Robinson (comme DWSIM)",
            key="water_model_pr",
            help=(
                "Propriétés de l'eau : IAPWS par défaut (décoché, cp ≈ 4 182 J/(kg·K)) ou "
                "Peng-Robinson (coché, via AbstractState('PR', 'Water'), cp ≈ 4 506 J/(kg·K) comme DWSIM)."
            ),
        )
        reproduce_dwsim_depth = st.checkbox(
            "Correction C : eau profonde 50/50 NH₃-H₂O (cas DWSIM)",
            key="reproduce_dwsim_depth",
            help=(
                "Modélise l'eau profonde comme un mélange 50 % mol NH₃ / 50 % mol H₂O sous PR avec "
                "kij ≈ −0,2514 calibré sur x_entrée = 0,1724 (5 °C, 1 atm), puis flash (h, P). "
                "Ce mélange n'a pas de sens physique pour de l'eau pure et sert uniquement à reproduire DWSIM."
            ),
        )

    with st.sidebar.expander("Courant 1 — Entrée turbine (NH₃)", expanded=True):
        T1_C = st.number_input(
            "Température T1 (°C)",
            min_value=-40.0,
            max_value=120.0,
            step=0.5,
            format="%.2f",
            key="T1_C",
        )
        m_nh3_g_s = st.number_input(
            "Débit massique NH₃ (g/s)",
            min_value=1.0,
            max_value=500_000.0,
            step=50.0,
            format="%.2f",
            key="m_nh3_g_s",
        )
        st.caption(
            f"État fixé : vapeur saturée (x = 1). P1 calculée automatiquement. "
            f"Débit = {m_nh3_g_s / 1000.0:.3f} kg/s."
        )

    with st.sidebar.expander("Turbine X-1", expanded=True):
        P2_Pa = st.number_input(
            "Pression de sortie P2 (Pa)",
            min_value=10_000.0,
            max_value=10_000_000.0,
            step=1_000.0,
            format="%.2f",
            key="P2_Pa",
        )
        st.caption(f"Équivalent : {P2_Pa / ATM_TO_PA:.4f} atm (1 atm = 101 325 Pa)")
        eta_turbine_pct = st.number_input(
            "Rendement adiabatique / isentropique (%)",
            min_value=1.0,
            max_value=100.0,
            step=1.0,
            format="%.1f",
            key="eta_turbine_pct",
        )

    with st.sidebar.expander("Condenseur HX-3 & Eau profonde", expanded=True):
        st.caption("Spécification NH₃ : x sortie = 0 (liquide saturé), ΔP = 0, contre-courant.")
        T_depth_in_C = st.number_input(
            "Température eau profonde entrée (°C)",
            min_value=0.1,
            max_value=40.0,
            step=0.5,
            format="%.2f",
            key="T_depth_in_C",
        )
        P_depth_atm = st.number_input(
            "Pression eau profonde (atm)",
            min_value=0.5,
            max_value=50.0,
            step=0.1,
            format="%.2f",
            key="P_depth_atm",
        )
        m_depth_kg_s = st.number_input(
            "Débit massique eau profonde (kg/s)",
            min_value=0.1,
            max_value=5_000.0,
            step=1.0,
            format="%.4f",
            key="m_depth_kg_s",
        )
        pinch_min_K = st.number_input(
            "Pincement minimal cible (K)",
            min_value=0.1,
            max_value=20.0,
            step=0.5,
            format="%.2f",
            key="pinch_min_K",
            help="Sert à calculer le débit minimal d'eau profonde pure nécessaire.",
        )

    with st.sidebar.expander("Pompe PUMP-1", expanded=False):
        st.caption("Spécification : pression de sortie imposée = P1 (sans perte de charge).")
        eta_pompe_pct = st.number_input(
            "Rendement de la pompe (%)",
            min_value=1.0,
            max_value=100.0,
            step=1.0,
            format="%.1f",
            key="eta_pompe_pct",
        )

    with st.sidebar.expander("Évaporateur HX-2 & Eau de surface", expanded=False):
        st.caption("Spécification NH₃ : x sortie = 1 (vapeur saturée), ΔP = 0, contre-courant.")
        T_surf_in_C = st.number_input(
            "Température eau de surface entrée (°C)",
            min_value=1.0,
            max_value=95.0,
            step=0.5,
            format="%.2f",
            key="T_surf_in_C",
        )
        P_surf_atm = st.number_input(
            "Pression eau de surface (atm)",
            min_value=0.5,
            max_value=50.0,
            step=0.1,
            format="%.2f",
            key="P_surf_atm",
        )
        m_surf_kg_s = st.number_input(
            "Débit massique eau de surface (kg/s)",
            min_value=0.1,
            max_value=5_000.0,
            step=5.0,
            format="%.4f",
            key="m_surf_kg_s",
        )

    return CycleInputs(
        backend=backend,
        T1_C=float(T1_C),
        m_nh3_kg_s=float(m_nh3_g_s) / 1000.0,
        P2_Pa=float(P2_Pa),
        eta_turbine=float(eta_turbine_pct) / 100.0,
        eta_pompe=float(eta_pompe_pct) / 100.0,
        T_surf_in_C=float(T_surf_in_C),
        P_surf_Pa=float(P_surf_atm) * ATM_TO_PA,
        m_surf_kg_s=float(m_surf_kg_s),
        T_depth_in_C=float(T_depth_in_C),
        P_depth_Pa=float(P_depth_atm) * ATM_TO_PA,
        m_depth_kg_s=float(m_depth_kg_s),
        pinch_min_K=float(pinch_min_K),
        use_volume_translation=bool(use_volume_translation and backend == "PR"),
        water_model="PR" if water_model_pr else "IAPWS",
        reproduce_dwsim_depth=bool(reproduce_dwsim_depth),
    )


def _render_diagnostics(result: CycleResult) -> None:
    """Affiche les alertes thermodynamiques et le débit minimal d'eau profonde."""
    eq = result.equipment
    inp = result.inputs

    # Légère réduction de la police des métriques pour éviter toute troncature
    st.markdown(
        "<style>[data-testid='stMetricValue'] { font-size: 1.45rem; }</style>",
        unsafe_allow_html=True,
    )

    # Indicateurs de synthèse en haut de page
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Pression haute P1", f"{result.streams['1'].P_atm:.4f} atm", f"{result.streams['1'].P_Pa:,.0f} Pa")
    c2.metric("Puissance turbine E1", f"{eq.W_turb_kW:.2f} kW", f"{eq.W_turb_kW * KW_TO_KCAL_H:,.0f} kcal/h")
    c3.metric("Puissance nette", f"{eq.W_net_kW:.2f} kW", f"η = {eq.eta_therm * 100:.2f} %")
    c4.metric("Q évap. / cond.", f"{eq.Q_evap_kW:.1f} kW", f"Q_cond = {eq.Q_cond_kW:.1f} kW")
    if eq.m_depth_min_kg_s is not None:
        delta_flow = inp.m_depth_kg_s - eq.m_depth_min_kg_s
        c5.metric(
            f"Débit min. (ΔT≥{inp.pinch_min_K:.1f} K)",
            f"{eq.m_depth_min_kg_s:.2f} kg/s",
            f"{delta_flow:+.2f} kg/s vs saisi",
            delta_color="normal" if delta_flow >= 0 else "inverse",
        )
    else:
        c5.metric(f"Débit min. (ΔT≥{inp.pinch_min_K:.1f} K)", "Non réalisable")

    for diag in result.diagnostics:
        text = f"**{diag.equipement}** — {diag.message}"
        if diag.niveau == "error":
            st.error(text, icon="🚨")
        elif diag.niveau == "warning":
            st.warning(text, icon="⚠️")
        else:
            st.info(text, icon="ℹ️")


def _render_tab_pfd(result: CycleResult) -> None:
    """Onglet 1 : affiche le schéma de procédé (PFD) SVG."""
    svg = generate_pfd_svg(result)
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    st.markdown(
        f'<div style="display:flex; justify-content:center;">'
        f'<img src="data:image/svg+xml;base64,{b64}" '
        f'alt="Schéma de procédé OTEC" style="width:100%; max-width:1180px;" />'
        f"</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Toutes les grandeurs affichées sur le schéma (T, P, fraction vapeur, puissances et chaleurs échangées) "
        "se mettent à jour automatiquement lorsque vous modifiez les paramètres dans la barre latérale."
    )


def _stream_summary_line(stream: StreamState) -> str:
    """Formate une ligne concise décrivant un courant."""
    return (
        f"**Courant {stream.code}** ({stream.nom}) : "
        f"`T = {stream.T_C:.3f} °C` (`{stream.T_K:.3f} K`) | "
        f"`P = {stream.P_atm:.4f} atm` (`{stream.P_Pa:,.1f} Pa`) | "
        f"`h = {stream.h_kJ_kg:.2f} kJ/kg` | "
        f"`s = {stream.s_kJ_kgK:.4f} kJ/(kg·K)` | "
        f"`x = {stream.vapor_fraction:.5f}` (*{stream.phase}*)"
    )


def _render_tab_equipment(result: CycleResult) -> None:
    """Onglet 2 : encadrés détaillés par équipement."""
    s = result.streams
    eq = result.equipment
    inp = result.inputs

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.subheader("1. Turbine X-1 (Détendeur)")
            st.markdown(
                f"**Entrées** : Pression de sortie `P2 = {inp.P2_Pa:,.2f} Pa` (`{inp.P2_Pa / ATM_TO_PA:.4f} atm`), "
                f"rendement isentropique `η_t = {inp.eta_turbine * 100:.1f} %`, détente adiabatique."
            )
            st.markdown(_stream_summary_line(s["1"]))
            st.markdown(_stream_summary_line(s["2"]))
            st.markdown(
                f"**Résultats** : Travail produit `E1 = {eq.W_turb_kW:.3f} kW` "
                f"(`{eq.W_turb_kW * KW_TO_KCAL_H:,.1f} kcal/h`), travail isentropique = `{eq.W_turb_isentropic_kW:.3f} kW`."
            )
            st.caption(
                "Commentaire : la détente se termine dans la zone diphasique avec un titre vapeur élevé "
                f"(x2 = {s['2'].vapor_fraction:.4f}), limitant l'érosion des aubages tout en extrayant l'énergie de détente."
            )

        with st.container(border=True):
            st.subheader("3. Pompe PUMP-1")
            st.markdown(
                f"**Entrées** : Pression de refoulement imposée `P1 = {s['1'].P_Pa:,.1f} Pa` "
                f"(`{s['1'].P_atm:.4f} atm`), rendement `η_p = {inp.eta_pompe * 100:.1f} %`."
            )
            st.markdown(_stream_summary_line(s["3"]))
            st.markdown(_stream_summary_line(s["4"]))
            st.markdown(
                f"**Résultats** : Travail consommé `E4 = {eq.W_pump_kW:.4f} kW` "
                f"(`{eq.W_pump_kW * KW_TO_KCAL_H:.2f} kcal/h`), échauffement liquide `ΔT = {s['4'].T_C - s['3'].T_C:+.3f} K`."
            )
            st.caption(
                "Commentaire : le travail de pompage d'un liquide est très faible devant le travail de la turbine "
                f"({eq.W_pump_kW / eq.W_turb_kW * 100:.2f} % de W_turb)."
            )

    with col2:
        with st.container(border=True):
            st.subheader("2. Condenseur HX-3 (Source froide)")
            st.markdown(
                "**Entrées** : Condensation isobare jusqu'à `x3 = 0` (liquide saturé), "
                f"eau profonde `ṁ = {inp.m_depth_kg_s:.4f} kg/s` à `{inp.T_depth_in_C:.2f} °C`, contre-courant."
            )
            st.markdown(_stream_summary_line(s["2"]))
            st.markdown(_stream_summary_line(s["3"]))
            st.markdown(_stream_summary_line(s["DW-IN"]))
            st.markdown(_stream_summary_line(s["DW-OUT"]))
            st.markdown(
                f"**Résultats** : Chaleur cédée `Q_cond = {eq.Q_cond_kW:.2f} kW` "
                f"(`{eq.Q_cond_kW * KW_TO_KCAL_H:,.0f} kcal/h`), pincement = `{eq.pinch_cond_K:.2f} K`."
            )
            min_txt = (
                f"{eq.m_depth_min_kg_s:.2f} kg/s"
                if eq.m_depth_min_kg_s is not None
                else "non réalisable"
            )
            st.caption(
                f"Commentaire : avec de l'eau pure et un pincement de {inp.pinch_min_K:.1f} K, le débit minimal "
                f"requis est {min_txt}. Dans le fichier DWSIM, l'eau profonde était erronément définie en 50/50 NH3-H2O."
            )

        with st.container(border=True):
            st.subheader("4. Évaporateur HX-2 (Source chaude)")
            st.markdown(
                "**Entrées** : Vaporisation isobare jusqu'à `x1A = 1` (vapeur saturée), "
                f"eau de surface `ṁ = {inp.m_surf_kg_s:.4f} kg/s` à `{inp.T_surf_in_C:.2f} °C`, contre-courant."
            )
            st.markdown(_stream_summary_line(s["4"]))
            st.markdown(_stream_summary_line(s["1A"]))
            st.markdown(_stream_summary_line(s["SW-IN"]))
            st.markdown(_stream_summary_line(s["SW-OUT"]))
            st.markdown(
                f"**Résultats** : Chaleur absorbée `Q_evap = {eq.Q_evap_kW:.2f} kW` "
                f"(`{eq.Q_evap_kW * KW_TO_KCAL_H:,.0f} kcal/h`), pincement = `{eq.pinch_evap_K:.2f} K`."
            )
            st.caption(
                "Commentaire : le fort débit d'eau de surface limite son refroidissement à "
                f"{s['SW-IN'].T_C - s['SW-OUT'].T_C:.2f} K et garantit un pincement positif."
            )

    with st.container(border=True):
        st.subheader("5. Recycle R-1 (Fermeture de la boucle)")
        st.markdown(
            "Vérification de l'identité entre la sortie de l'évaporateur (**1A**) et l'entrée de la turbine (**1**) :"
        )
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Écart |T1A − T1|", f"{eq.recycle_dT_K:.2e} K")
        r2.metric("Écart |P1A − P1|", f"{eq.recycle_dP_Pa:.2e} Pa")
        r3.metric("Écart |h1A − h1|", f"{eq.recycle_dh_kJ_kg:.2e} kJ/kg")
        r4.metric("Écart |s1A − s1|", f"{eq.recycle_ds_kJ_kgK:.2e} kJ/(kg·K)")
        st.caption(
            "Commentaire : la boucle est parfaitement fermée (écarts numériquement nuls), "
            "confirmant la cohérence des états 1 et 1A."
        )


def _render_tab_streams(result: CycleResult) -> None:
    """Onglet 3 : tableau complet des courants et export CSV."""
    order = ["1", "2", "3", "4", "1A", "SW-IN", "SW-OUT", "DW-IN", "DW-OUT"]
    rows = []
    for code in order:
        st_obj = result.streams[code]
        rows.append(
            {
                "Courant": st_obj.code,
                "Description": st_obj.nom,
                "Fluide": st_obj.fluide,
                "Phase": st_obj.phase,
                "T (°C)": round(st_obj.T_C, 3),
                "T (K)": round(st_obj.T_K, 3),
                "P (atm)": round(st_obj.P_atm, 4),
                "P (Pa)": round(st_obj.P_Pa, 2),
                "Débit (g/s)": round(st_obj.m_g_s, 2),
                "Débit (kg/s)": round(st_obj.m_kg_s, 6),
                "h (kJ/kg)": round(st_obj.h_kJ_kg, 3),
                "s (kJ/(kg·K))": round(st_obj.s_kJ_kgK, 4),
                "Fraction vapeur": round(st_obj.vapor_fraction, 5),
            }
        )

    df = pd.DataFrame(rows)
    st.dataframe(df, width="stretch", hide_index=True)

    csv_bytes = df.to_csv(index=False, sep=";").encode("utf-8-sig")
    st.download_button(
        label="Télécharger le tableau des courants (CSV)",
        data=csv_bytes,
        file_name=f"courants_otec_{result.inputs.backend}.csv",
        mime="text/csv",
    )


def _render_tab_ts_diagram(result: CycleResult) -> None:
    """Onglet 4 : diagramme T-s interactif avec cloche de saturation."""
    dome = result.saturation_dome
    s = result.streams
    eq = result.equipment

    fig = go.Figure()

    # Cloche de saturation
    fig.add_trace(
        go.Scatter(
            x=dome["s_kJ_kgK"],
            y=dome["T_C"],
            mode="lines",
            name="Cloche de saturation NH₃",
            line=dict(color="#64748b", width=2),
            fill="toself",
            fillcolor="rgba(148, 163, 184, 0.12)",
        )
    )

    # Détente isentropique théorique 1 -> 2s
    fig.add_trace(
        go.Scatter(
            x=[s["1"].s_kJ_kgK, s["1"].s_kJ_kgK],
            y=[s["1"].T_C, eq.T2s_C],
            mode="lines",
            name="Détente isentropique (1 → 2s)",
            line=dict(color="#94a3b8", width=2, dash="dash"),
        )
    )

    # Cycle réel 1 -> 2 -> 3 -> 4 -> bulle(P1) -> 1A
    cycle_s = [
        s["1"].s_kJ_kgK,
        s["2"].s_kJ_kgK,
        s["3"].s_kJ_kgK,
        s["4"].s_kJ_kgK,
        eq.s_bubble_P1_kJ_kgK,
        s["1A"].s_kJ_kgK,
    ]
    cycle_T = [
        s["1"].T_C,
        s["2"].T_C,
        s["3"].T_C,
        s["4"].T_C,
        eq.T_bubble_P1_C,
        s["1A"].T_C,
    ]
    fig.add_trace(
        go.Scatter(
            x=cycle_s,
            y=cycle_T,
            mode="lines",
            name="Cycle de Rankine (1-2-3-4-1A)",
            line=dict(color="#0f766e", width=3),
        )
    )

    # Points d'état annotés
    pts = [s["1"], s["2"], s["3"], s["4"]]
    labels = [
        f"1 / 1A<br>({s['1'].T_C:.2f} °C, x=1)",
        f"2<br>({s['2'].T_C:.2f} °C, x={s['2'].vapor_fraction:.3f})",
        f"3<br>({s['3'].T_C:.2f} °C, x=0)",
        f"4<br>({s['4'].T_C:.2f} °C, liq.)",
    ]
    positions = ["top right", "bottom left", "bottom left", "top left"]

    fig.add_trace(
        go.Scatter(
            x=[p.s_kJ_kgK for p in pts],
            y=[p.T_C for p in pts],
            mode="markers+text",
            text=labels,
            textposition=positions,
            name="États du cycle",
            marker=dict(size=10, color="#dc2626", line=dict(width=1.5, color="#ffffff")),
            hovertemplate="Courant %{text}<br>s = %{x:.4f} kJ/(kg·K)<br>T = %{y:.2f} °C<extra></extra>",
        )
    )

    # Zoom centré autour du cycle avec marge confortable
    s_min = min(cycle_s) - 0.9
    s_max = max(cycle_s) + 1.5
    t_min = min(cycle_T) - 15.0
    t_max = max(cycle_T) + 25.0

    fig.update_layout(
        title=dict(
            text=f"Diagramme Température-Entropie (T-s) de l'ammoniac — Backend {result.inputs.backend}",
            y=0.96,
        ),
        xaxis_title="Entropie massique s [kJ/(kg·K)]",
        yaxis_title="Température T [°C]",
        xaxis=dict(range=[s_min, s_max]),
        yaxis=dict(range=[t_min, t_max]),
        height=580,
        margin=dict(t=85, b=85),
        legend=dict(orientation="h", yanchor="top", y=-0.14, xanchor="center", x=0.5),
        template="plotly_white",
    )
    st.plotly_chart(fig, width="stretch")


def _render_tab_balances(result: CycleResult) -> None:
    """Onglet 5 : bilans énergétiques, rendements et eau profonde."""
    eq = result.equipment
    inp = result.inputs

    m1, m2, m3 = st.columns(3)
    m1.metric("Rendement thermique η", f"{eq.eta_therm * 100:.3f} %")
    m2.metric("Rendement de Carnot", f"{eq.eta_carnot * 100:.3f} %")
    m3.metric("Rapport η / η_Carnot", f"{eq.carnot_ratio * 100:.2f} %")

    col_left, col_right = st.columns([1.2, 1.0])

    with col_left:
        st.subheader("Puissances et chaleurs échangées")
        bal_df = pd.DataFrame(
            [
                {
                    "Grandeur": "Travail turbine (W_turbine, E1)",
                    "kW": eq.W_turb_kW,
                    "kcal/h": eq.W_turb_kW * KW_TO_KCAL_H,
                },
                {
                    "Grandeur": "Travail pompe (W_pompe, E4)",
                    "kW": eq.W_pump_kW,
                    "kcal/h": eq.W_pump_kW * KW_TO_KCAL_H,
                },
                {
                    "Grandeur": "Travail net (W_net = W_turb − W_pompe)",
                    "kW": eq.W_net_kW,
                    "kcal/h": eq.W_net_kW * KW_TO_KCAL_H,
                },
                {
                    "Grandeur": "Chaleur évaporateur (Q_évap, HX-2)",
                    "kW": eq.Q_evap_kW,
                    "kcal/h": eq.Q_evap_kW * KW_TO_KCAL_H,
                },
                {
                    "Grandeur": "Chaleur condenseur (Q_cond, HX-3)",
                    "kW": eq.Q_cond_kW,
                    "kcal/h": eq.Q_cond_kW * KW_TO_KCAL_H,
                },
                {
                    "Grandeur": "Résidu bilan (Q_évap − Q_cond − W_net)",
                    "kW": eq.energy_balance_residual_kW,
                    "kcal/h": eq.energy_balance_residual_kW * KW_TO_KCAL_H,
                },
            ]
        )
        st.dataframe(
            bal_df.style.format({"kW": "{:,.4f}", "kcal/h": "{:,.2f}"}),
            width="stretch",
            hide_index=True,
        )

    with col_right:
        st.subheader("Vérifications et deuxième principe")
        st.markdown(
            f"- **Températures des sources** : `T_chaud = {inp.T_surf_in_C:.2f} °C` "
            f"(`{inp.T_surf_in_C + 273.15:.2f} K`) ; `T_froid = {inp.T_depth_in_C:.2f} °C` "
            f"(`{inp.T_depth_in_C + 273.15:.2f} K`)\n"
            f"- **Fermeture du premier principe** : `Q_évap − Q_cond − W_net = {eq.energy_balance_residual_kW:.2e} kW`\n"
            f"- **Pincement évaporateur HX-2** : `{eq.pinch_evap_K:.2f} K`\n"
            f"- **Pincement condenseur HX-3** : `{eq.pinch_cond_K:.2f} K`"
        )
        if eq.m_depth_min_kg_s is not None:
            st.markdown(
                f"- **Débit minimal d'eau profonde pure** (pour `ΔT_pincement ≥ {inp.pinch_min_K:.1f} K`) : "
                f"**`{eq.m_depth_min_kg_s:.2f} kg/s`** (débit saisi : `{inp.m_depth_kg_s:.2f} kg/s`)"
            )


def _style_deviation_cell(val: float, is_temp: bool) -> str:
    """Retourne le style CSS selon l'écart (en K pour T, en % sinon)."""
    aval = abs(val)
    if is_temp:
        if aval < 0.5:
            return "background-color: #dcfce7; color: #14532d; font-weight: 600;"
        if aval <= 2.0:
            return "background-color: #ffedd5; color: #7c2d12; font-weight: 600;"
        return "background-color: #fee2e2; color: #7f1d1d; font-weight: 600;"
    if aval < 1.0:
        return "background-color: #dcfce7; color: #14532d; font-weight: 600;"
    if aval <= 5.0:
        return "background-color: #ffedd5; color: #7c2d12; font-weight: 600;"
    return "background-color: #fee2e2; color: #7f1d1d; font-weight: 600;"


def _render_tab_dwsim_comparison(result: CycleResult) -> None:
    """Onglet 6 : tableau comparatif DWSIM | PR brut | PR corrigé | HEOS et graphiques."""
    rows = build_full_dwsim_comparison(result.inputs)

    def _fmt_dev(val: float, is_temp: bool) -> str:
        return f"{val:+.3f} K" if is_temp else f"{val:+.3f} %"

    df = pd.DataFrame(
        [
            {
                "Grandeur": r.grandeur,
                "Unité": r.unite,
                "DWSIM": r.dwsim,
                "PR brut": r.pr_brut,
                "Écart PR brut": _fmt_dev(r.ecart_pr_brut, r.is_temperature),
                "PR corrigé": r.pr_corrige,
                "Écart PR corrigé": _fmt_dev(r.ecart_pr_corrige, r.is_temperature),
                "HEOS": r.heos,
                "Écart HEOS": _fmt_dev(r.ecart_heos, r.is_temperature),
                "Remarque": r.remarque,
            }
            for r in rows
        ]
    )

    def _style_table(data: pd.DataFrame) -> pd.DataFrame:
        styles = pd.DataFrame("", index=data.index, columns=data.columns)
        for idx, r in enumerate(rows):
            styles.loc[idx, "Écart PR brut"] = _style_deviation_cell(r.ecart_pr_brut, r.is_temperature)
            styles.loc[idx, "Écart PR corrigé"] = _style_deviation_cell(r.ecart_pr_corrige, r.is_temperature)
            styles.loc[idx, "Écart HEOS"] = _style_deviation_cell(r.ecart_heos, r.is_temperature)
        return styles

    styled = df.style.format(
        {
            "DWSIM": "{:,.4f}",
            "PR brut": "{:,.4f}",
            "PR corrigé": "{:,.4f}",
            "HEOS": "{:,.4f}",
        }
    ).apply(_style_table, axis=None)

    st.dataframe(styled, width="stretch", hide_index=True)
    st.caption(
        "**PR corrigé** active simultanément les 3 corrections (A : translation de volume NH₃, "
        "B : eau en Peng-Robinson, C : eau profonde 50/50 NH₃-H₂O avec kij calibré). "
        "Code couleur : vert (< 1 % ou < 0,5 K), orange (1–5 % ou 0,5–2 K), rouge (> 5 % ou > 2 K). "
        "Pour les températures, l'écart est affiché directement en K."
    )

    # Graphiques séparés : grandeurs (%) et températures (K)
    non_temp_rows = [r for r in rows if not r.is_temperature and r.dwsim != 0]
    temp_rows = [r for r in rows if r.is_temperature]

    col_pct, col_k = st.columns(2)

    with col_pct:
        fig_pct = go.Figure()
        for label, attr, color in (
            ("PR brut", "ecart_pr_brut", "#ef4444"),
            ("PR corrigé", "ecart_pr_corrige", "#16a34a"),
            ("HEOS", "ecart_heos", "#2563eb"),
        ):
            fig_pct.add_trace(
                go.Bar(
                    name=label,
                    x=[r.grandeur for r in non_temp_rows],
                    y=[abs(getattr(r, attr)) for r in non_temp_rows],
                    marker_color=color,
                    text=[f"{abs(getattr(r, attr)):.2f} %" for r in non_temp_rows],
                    textposition="outside",
                )
            )
        fig_pct.add_hline(y=1.0, line_dash="dot", line_color="#16a34a", annotation_text="Seuil 1 %")
        fig_pct.update_layout(
            title="Écarts relatifs hors températures (%)",
            yaxis_title="|Python − DWSIM| / |DWSIM| (%)",
            barmode="group",
            xaxis_tickangle=-25,
            height=460,
            template="plotly_white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_pct, width="stretch")

    with col_k:
        fig_k = go.Figure()
        for label, attr, color in (
            ("PR brut", "ecart_pr_brut", "#ef4444"),
            ("PR corrigé", "ecart_pr_corrige", "#16a34a"),
            ("HEOS", "ecart_heos", "#2563eb"),
        ):
            fig_k.add_trace(
                go.Bar(
                    name=label,
                    x=[r.grandeur for r in temp_rows],
                    y=[abs(getattr(r, attr)) for r in temp_rows],
                    marker_color=color,
                    text=[f"{abs(getattr(r, attr)):.3f} K" for r in temp_rows],
                    textposition="outside",
                )
            )
        fig_k.add_hline(y=0.5, line_dash="dot", line_color="#16a34a", annotation_text="Seuil 0,5 K")
        fig_k.update_layout(
            title="Écarts sur les températures (K)",
            yaxis_title="|T_Python − T_DWSIM| (K)",
            barmode="group",
            xaxis_tickangle=-25,
            height=460,
            template="plotly_white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_k, width="stretch")


def main() -> None:
    """Point d'entrée de l'application Streamlit."""
    st.set_page_config(
        page_title="Cycle de Rankine OTEC — Ammoniac (NH₃)",
        page_icon="🌊",
        layout="wide",
    )
    _init_session_state()

    st.title("Simulation d'un cycle de Rankine OTEC à l'ammoniac (NH₃)")
    st.markdown(
        "Reproduction et comparaison sous **Python / CoolProp** (`PR` Peng-Robinson et `HEOS`) "
        "d'une simulation **DWSIM** d'énergie thermique des mers (OTEC 25 °C / 5 °C)."
    )

    inputs = _render_sidebar()

    try:
        result = simulate_cycle(inputs)
    except SimulationError as exc:
        st.error(f"Paramètres invalides : {exc}", icon="⛔")
        st.info(
            "Corrigez les paramètres dans la barre latérale ou cliquez sur "
            "« Réinitialiser aux valeurs du professeur »."
        )
        return
    except Exception as exc:  # filet de sécurité pour ne jamais planter l'UI
        st.error(f"Erreur inattendue lors du calcul thermodynamique : {exc}", icon="⛔")
        return

    _render_diagnostics(result)

    tabs = st.tabs(
        [
            "1. Schéma de procédé",
            "2. Résultats par étape",
            "3. Tableau des courants",
            "4. Diagramme T-s",
            "5. Bilans et rendement",
            "6. Comparaison avec DWSIM",
        ]
    )

    with tabs[0]:
        _render_tab_pfd(result)
    with tabs[1]:
        _render_tab_equipment(result)
    with tabs[2]:
        _render_tab_streams(result)
    with tabs[3]:
        _render_tab_ts_diagram(result)
    with tabs[4]:
        _render_tab_balances(result)
    with tabs[5]:
        _render_tab_dwsim_comparison(result)


if __name__ == "__main__":
    if st_runtime.exists():
        main()
    else:
        # Permet de lancer l'application directement via `python app.py` (ex. bouton Run VS Code)
        # et d'afficher l'URL locale (http://localhost:8501) dans le terminal.
        sys.argv = [
            "streamlit",
            "run",
            os.path.abspath(__file__),
            "--server.headless=true",
            "--browser.gatherUsageStats=false",
        ]
        sys.exit(st_cli.main())
