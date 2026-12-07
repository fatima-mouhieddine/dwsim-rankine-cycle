"""Générateur du schéma de procédé (PFD) en SVG pour le cycle OTEC à l'ammoniac."""

from __future__ import annotations

import html

from thermo import CycleResult, KW_TO_KCAL_H, StreamState


def _stream_box(
    x: float,
    y: float,
    stream: StreamState,
    border_color: str = "#0f766e",
    badge_bg: str = "#0f766e",
) -> str:
    """Construit un encadré compact SVG affichant T, P et x d'un courant NH3."""
    code = html.escape(stream.code)
    t_txt = f"T = {stream.T_C:.2f} °C"
    p_txt = f"P = {stream.P_atm:.4f} atm"
    x_txt = f"x = {stream.vapor_fraction:.4f}"
    w, h = 132, 62
    rx = x - w / 2
    return f"""
    <g>
      <rect x="{rx:.1f}" y="{y:.1f}" width="{w}" height="{h}" rx="7"
            fill="#ffffff" stroke="{border_color}" stroke-width="1.5" />
      <rect x="{rx + 4:.1f}" y="{y - 10:.1f}" width="38" height="18" rx="9"
            fill="{badge_bg}" />
      <text x="{rx + 23:.1f}" y="{y + 3:.1f}" text-anchor="middle"
            font-size="11" font-weight="700" fill="#ffffff">{code}</text>
      <text x="{x:.1f}" y="{y + 22:.1f}" text-anchor="middle"
            font-size="11" font-weight="600" fill="#0f172a">{t_txt}</text>
      <text x="{x:.1f}" y="{y + 37:.1f}" text-anchor="middle"
            font-size="11" fill="#334155">{p_txt}</text>
      <text x="{x:.1f}" y="{y + 52:.1f}" text-anchor="middle"
            font-size="11" fill="#334155">{x_txt}</text>
    </g>
    """


def _water_box(
    x: float,
    y: float,
    title: str,
    stream: StreamState,
    accent: str,
) -> str:
    """Construit un encadré SVG pour un courant d'eau (chaude ou froide)."""
    w, h = 166, 56
    rx = x - w / 2
    t_txt = f"T = {stream.T_C:.2f} °C"
    p_m_txt = f"P = {stream.P_atm:.2f} atm | {stream.m_kg_s:.2f} kg/s"
    return f"""
    <g>
      <rect x="{rx:.1f}" y="{y:.1f}" width="{w}" height="{h}" rx="7"
            fill="#ffffff" stroke="{accent}" stroke-width="1.5" />
      <text x="{x:.1f}" y="{y + 17:.1f}" text-anchor="middle"
            font-size="10.5" font-weight="700" fill="{accent}">{html.escape(title)}</text>
      <text x="{x:.1f}" y="{y + 33:.1f}" text-anchor="middle"
            font-size="11" font-weight="600" fill="#0f172a">{t_txt}</text>
      <text x="{x:.1f}" y="{y + 48:.1f}" text-anchor="middle"
            font-size="10" fill="#475569">{p_m_txt}</text>
    </g>
    """


def generate_pfd_svg(result: CycleResult) -> str:
    """Génère le schéma de procédé (PFD) complet en SVG à partir des résultats."""
    s = result.streams
    eq = result.equipment
    inp = result.inputs

    cond_alert = eq.pinch_cond_K <= 0.0 and not inp.reproduce_dwsim_depth
    cond_stroke = "#dc2626" if cond_alert else "#0284c7"
    cond_fill = "#fef2f2" if cond_alert else "#e0f2fe"

    evap_alert = eq.pinch_evap_K <= 0.0
    evap_stroke = "#dc2626" if evap_alert else "#ea580c"
    evap_fill = "#fef2f2" if evap_alert else "#ffedd5"

    turb_alert = not (0.0 < s["2"].vapor_fraction < 1.0)
    s2_color = "#dc2626" if turb_alert else "#0f766e"

    backend_label = (
        "Peng-Robinson (PR)" if inp.backend == "PR" else "Référence Helmholtz (HEOS)"
    )

    svg = f"""
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1180 710" width="100%"
     style="max-width: 1180px; background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 12px; font-family: 'Segoe UI', Arial, sans-serif;">
  <defs>
    <marker id="arrow-nh3" markerWidth="9" markerHeight="9" refX="7" refY="3.5" orient="auto">
      <polygon points="0 0, 8 3.5, 0 7" fill="#0f766e" />
    </marker>
    <marker id="arrow-hot" markerWidth="9" markerHeight="9" refX="7" refY="3.5" orient="auto">
      <polygon points="0 0, 8 3.5, 0 7" fill="#dc2626" />
    </marker>
    <marker id="arrow-cold" markerWidth="9" markerHeight="9" refX="7" refY="3.5" orient="auto">
      <polygon points="0 0, 8 3.5, 0 7" fill="#0284c7" />
    </marker>
    <marker id="arrow-energy" markerWidth="9" markerHeight="9" refX="7" refY="3.5" orient="auto">
      <polygon points="0 0, 8 3.5, 0 7" fill="#d97706" />
    </marker>
  </defs>

  <!-- En-tête du PFD -->
  <text x="24" y="30" font-size="16" font-weight="700" fill="#0f172a">
    Schéma de procédé (PFD) — Cycle de Rankine OTEC à l'ammoniac (NH₃)
  </text>
  <text x="24" y="49" font-size="12" fill="#475569">
    Modèle : {html.escape(backend_label)} | Débit NH₃ : {inp.m_nh3_kg_s * 1000:.1f} g/s ({inp.m_nh3_kg_s:.3f} kg/s) | Puissance nette : {eq.W_net_kW:.2f} kW (η = {eq.eta_therm * 100:.2f} %)
  </text>

  <!-- Légende -->
  <g transform="translate(830, 18)">
    <rect x="0" y="0" width="328" height="36" rx="8" fill="#ffffff" stroke="#e2e8f0" />
    <line x1="12" y1="18" x2="36" y2="18" stroke="#0f766e" stroke-width="3" />
    <text x="42" y="22" font-size="11" fill="#0f172a">NH₃</text>
    <line x1="80" y1="18" x2="104" y2="18" stroke="#dc2626" stroke-width="2.5" />
    <text x="110" y="22" font-size="11" fill="#0f172a">Eau chaude</text>
    <line x1="184" y1="18" x2="208" y2="18" stroke="#0284c7" stroke-width="2.5" />
    <text x="214" y="22" font-size="11" fill="#0f172a">Eau froide</text>
    <line x1="276" y1="18" x2="298" y2="18" stroke="#d97706" stroke-width="2.5" stroke-dasharray="5,3" />
    <text x="303" y="22" font-size="11" fill="#0f172a">Én.</text>
  </g>

  <!-- ==================== CONDUITES AMMONIAC ==================== -->
  <!-- Courant 1A : HX-2 -> R-1 -->
  <line x1="306" y1="210" x2="476" y2="210" stroke="#0f766e" stroke-width="3" marker-end="url(#arrow-nh3)" />
  <!-- Courant 1 : R-1 -> X-1 -->
  <line x1="538" y1="210" x2="762" y2="210" stroke="#0f766e" stroke-width="3" marker-end="url(#arrow-nh3)" />
  <!-- Courant 2 : X-1 -> HX-3 -->
  <polyline points="860,210 1015,210 1015,520 792,520" fill="none" stroke="{s2_color}" stroke-width="3" marker-end="url(#arrow-nh3)" />
  <!-- Courant 3 : HX-3 -> PUMP-1 -->
  <line x1="694" y1="520" x2="450" y2="520" stroke="#0f766e" stroke-width="3" marker-end="url(#arrow-nh3)" />
  <!-- Courant 4 : PUMP-1 -> HX-2 -->
  <polyline points="378,520 118,520 118,210 208,210" fill="none" stroke="#0f766e" stroke-width="3" marker-end="url(#arrow-nh3)" />

  <!-- ==================== CONDUITES EAU ==================== -->
  <!-- Eau de surface (source chaude) : entrée haut -> HX-2 -> sortie bas -->
  <line x1="260" y1="130" x2="260" y2="158" stroke="#dc2626" stroke-width="2.8" marker-end="url(#arrow-hot)" />
  <line x1="260" y1="256" x2="260" y2="306" stroke="#dc2626" stroke-width="2.8" marker-end="url(#arrow-hot)" />

  <!-- Eau profonde (source froide) : entrée bas -> HX-3 -> sortie haut -->
  <line x1="740" y1="622" x2="740" y2="572" stroke="#0284c7" stroke-width="2.8" marker-end="url(#arrow-cold)" />
  <line x1="740" y1="474" x2="740" y2="424" stroke="#0284c7" stroke-width="2.8" marker-end="url(#arrow-cold)" />

  <!-- ==================== COURANTS D'ÉNERGIE ==================== -->
  <!-- E1 : travail produit par la turbine X-1 -->
  <line x1="815" y1="168" x2="815" y2="124" stroke="#d97706" stroke-width="2.8" stroke-dasharray="6,4" marker-end="url(#arrow-energy)" />
  <rect x="733" y="80" width="164" height="38" rx="8" fill="#fffbeb" stroke="#d97706" stroke-width="1.6" />
  <text x="815" y="96" text-anchor="middle" font-size="11" font-weight="700" fill="#b45309">
    E1 — Travail turbine
  </text>
  <text x="815" y="111" text-anchor="middle" font-size="11" font-weight="600" fill="#78350f">
    {eq.W_turb_kW:.2f} kW ({eq.W_turb_kW * KW_TO_KCAL_H:,.0f} kcal/h)
  </text>

  <!-- E4 : travail consommé par la pompe PUMP-1 -->
  <line x1="410" y1="428" x2="410" y2="478" stroke="#d97706" stroke-width="2.8" stroke-dasharray="6,4" marker-end="url(#arrow-energy)" />
  <rect x="328" y="384" width="164" height="38" rx="8" fill="#fffbeb" stroke="#d97706" stroke-width="1.6" />
  <text x="410" y="400" text-anchor="middle" font-size="11" font-weight="700" fill="#b45309">
    E4 — Travail pompe
  </text>
  <text x="410" y="415" text-anchor="middle" font-size="11" font-weight="600" fill="#78350f">
    {eq.W_pump_kW:.3f} kW ({eq.W_pump_kW * KW_TO_KCAL_H:.1f} kcal/h)
  </text>

  <!-- ==================== ÉQUIPEMENTS ==================== -->
  <!-- Évaporateur HX-2 -->
  <g>
    <circle cx="260" cy="210" r="46" fill="{evap_fill}" stroke="{evap_stroke}" stroke-width="2.5" />
    <polyline points="234,225 247,195 260,225 273,195 286,225" fill="none" stroke="{evap_stroke}" stroke-width="2.2" />
    <text x="260" y="182" text-anchor="middle" font-size="12" font-weight="700" fill="#7c2d12">HX-2</text>
    <rect x="40" y="138" width="136" height="38" rx="6" fill="#ffffff" stroke="{evap_stroke}" stroke-width="1.4" />
    <text x="108" y="154" text-anchor="middle" font-size="10.5" font-weight="700" fill="#9a3412">
      Évaporateur : {eq.Q_evap_kW:.1f} kW
    </text>
    <text x="108" y="169" text-anchor="middle" font-size="9.5" fill="#475569">
      Pincement : {eq.pinch_evap_K:.2f} K
    </text>
  </g>

  <!-- Recycle R-1 -->
  <g>
    <circle cx="510" cy="210" r="28" fill="#ecfdf5" stroke="#059669" stroke-width="2.3" />
    <path d="M 498 205 A 13 13 0 1 1 498 217" fill="none" stroke="#059669" stroke-width="2" />
    <polygon points="494,217 503,214 500,223" fill="#059669" />
    <text x="510" y="214" text-anchor="middle" font-size="11.5" font-weight="700" fill="#065f46">R-1</text>
    <rect x="457" y="140" width="106" height="34" rx="6" fill="#ffffff" stroke="#059669" stroke-width="1.2" />
    <text x="510" y="155" text-anchor="middle" font-size="10.5" font-weight="700" fill="#065f46">Recycle R-1</text>
    <text x="510" y="168" text-anchor="middle" font-size="9.5" fill="#475569">
      ΔT = {eq.recycle_dT_K:.1e} K
    </text>
  </g>

  <!-- Turbine X-1 -->
  <g>
    <polygon points="770,178 860,156 860,264 770,242" fill="#eef2ff" stroke="#4338ca" stroke-width="2.5" />
    <text x="815" y="207" text-anchor="middle" font-size="13" font-weight="700" fill="#312e81">X-1</text>
    <text x="815" y="223" text-anchor="middle" font-size="10.5" fill="#4338ca">Turbine</text>
    <rect x="751" y="274" width="128" height="36" rx="6" fill="#ffffff" stroke="#4338ca" stroke-width="1.2" />
    <text x="815" y="290" text-anchor="middle" font-size="10.5" font-weight="700" fill="#312e81">
      W = {eq.W_turb_kW:.2f} kW
    </text>
    <text x="815" y="304" text-anchor="middle" font-size="9.5" fill="#475569">
      η_is = {inp.eta_turbine * 100:.0f} %
    </text>
  </g>

  <!-- Condenseur HX-3 -->
  <g>
    <circle cx="740" cy="520" r="46" fill="{cond_fill}" stroke="{cond_stroke}" stroke-width="2.5" />
    <polyline points="714,535 727,505 740,535 753,505 766,535" fill="none" stroke="{cond_stroke}" stroke-width="2.2" />
    <text x="740" y="492" text-anchor="middle" font-size="12" font-weight="700" fill="#075985">HX-3</text>
    <rect x="798" y="446" width="138" height="38" rx="6" fill="#ffffff" stroke="{cond_stroke}" stroke-width="1.4" />
    <text x="867" y="462" text-anchor="middle" font-size="10.5" font-weight="700" fill="{cond_stroke}">
      Condenseur : {eq.Q_cond_kW:.1f} kW
    </text>
    <text x="867" y="477" text-anchor="middle" font-size="9.5" fill="#475569">
      Pincement : {eq.pinch_cond_K:.2f} K
    </text>
  </g>

  <!-- Pompe PUMP-1 -->
  <g>
    <circle cx="410" cy="520" r="32" fill="#f0fdf4" stroke="#15803d" stroke-width="2.5" />
    <polygon points="392,552 428,552 410,532" fill="#dcfce7" stroke="#15803d" stroke-width="1.8" />
    <text x="410" y="524" text-anchor="middle" font-size="11.5" font-weight="700" fill="#14532d">PUMP-1</text>
    <rect x="346" y="564" width="128" height="36" rx="6" fill="#ffffff" stroke="#15803d" stroke-width="1.2" />
    <text x="410" y="580" text-anchor="middle" font-size="10.5" font-weight="700" fill="#14532d">
      W = {eq.W_pump_kW:.3f} kW
    </text>
    <text x="410" y="594" text-anchor="middle" font-size="9.5" fill="#475569">
      η = {inp.eta_pompe * 100:.0f} %
    </text>
  </g>

  <!-- ==================== ÉTIQUETTES DES COURANTS ==================== -->
  {_stream_box(394, 228, s["1A"])}
  {_stream_box(650, 228, s["1"])}
  {_stream_box(1015, 336, s["2"], border_color=s2_color, badge_bg=s2_color)}
  {_stream_box(572, 542, s["3"])}
  {_stream_box(118, 336, s["4"])}

  <!-- Eaux de surface et profonde -->
  {_water_box(260, 74, "SURFACE WATER IN", s["SW-IN"], "#dc2626")}
  {_water_box(260, 312, "SURFACE WATER OUT", s["SW-OUT"], "#dc2626")}
  {_water_box(740, 362, "DEPTH WATER OUT", s["DW-OUT"], "#0284c7")}
  {_water_box(740, 622, "DEPTH WATER IN", s["DW-IN"], "#0284c7")}
</svg>
"""
    return svg.strip()
