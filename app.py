"""
Resistive Heating Simulator
Coil-heated pipe flow — full transient physics simulation
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Resistive Heating Simulator",
    layout="wide",
    page_icon="⚡",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Barlow+Condensed:wght@400;600;700&family=Barlow:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Barlow', sans-serif; }
.stApp { background: #04080f; }
.main .block-container { padding-top: 0.5rem; max-width: 100%; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #06111f 0%, #030b16 100%) !important;
    border-right: 1px solid #0d2a40;
}
[data-testid="stSidebar"] .stMarkdown h3 {
    color: #00c2ff !important;
    font-family: 'Barlow Condensed', sans-serif !important;
    font-size: 0.85rem !important;
    letter-spacing: 3px !important;
    text-transform: uppercase;
    border-bottom: 1px solid #0d2a40;
    padding-bottom: 0.4rem;
    margin-top: 1rem !important;
}

/* Typography */
h1, h2, h3, h4 { font-family: 'Barlow Condensed', sans-serif !important; }

/* Metric cards */
.m-card {
    background: linear-gradient(135deg, #06111f, #081828);
    border: 1px solid #0d2a40;
    border-left: 3px solid #00c2ff;
    padding: 0.6rem 0.9rem;
    border-radius: 3px;
    margin: 3px 0;
}
.m-val {
    font-family: 'Share Tech Mono', monospace;
    font-size: 1.3rem;
    color: #00c2ff;
    line-height: 1.2;
}
.m-unit { font-size: 0.7rem; color: #3a6880; }
.m-lbl { font-size: 0.68rem; color: #3a6880; text-transform: uppercase; letter-spacing: 1px; }

/* Warning card */
.warn-card {
    background: #1a0f00;
    border: 1px solid #ff6b00;
    border-left: 3px solid #ff6b00;
    padding: 0.5rem 0.8rem;
    border-radius: 3px;
    color: #ffaa44;
    font-size: 0.8rem;
    font-family: 'Share Tech Mono', monospace;
}

/* Run button */
.stButton > button {
    background: linear-gradient(135deg, #003050, #001830);
    border: 1px solid #00c2ff;
    color: #00c2ff !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.9rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    padding: 0.6rem 1rem;
    border-radius: 2px;
    width: 100%;
    transition: all 0.25s;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #00406a, #002040) !important;
    box-shadow: 0 0 18px #00c2ff44;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: #06111f;
    border-bottom: 1px solid #0d2a40;
    gap: 2px;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'Barlow Condensed', sans-serif !important;
    font-size: 0.95rem !important;
    letter-spacing: 2px !important;
    text-transform: uppercase;
    color: #3a6880 !important;
    padding: 0.6rem 1.5rem;
}
.stTabs [aria-selected="true"] {
    color: #00c2ff !important;
    border-bottom: 2px solid #00c2ff !important;
}

/* Input labels */
label { color: #3a6880 !important; font-size: 0.75rem !important;
        text-transform: uppercase; letter-spacing: 1px !important; }
.stSelectbox [data-baseweb="select"] { background: #06111f; border-color: #0d2a40; }
[data-testid="stNumberInputContainer"] { background: #06111f; border-color: #0d2a40; }
hr { border-color: #0d2a40 !important; }

/* Title banner */
.title-bar {
    background: linear-gradient(90deg, #04080f, #061220, #04080f);
    border-top: 2px solid #00c2ff;
    border-bottom: 1px solid #00c2ff22;
    padding: 1.2rem 2rem 1rem;
    margin-bottom: 1rem;
}
/* physics badge */
.pbadge {
    display:inline-block; background:#040e1c; border:1px solid #0d2a40;
    color:#00c2ff; font-family:'Share Tech Mono',monospace;
    font-size:0.65rem; padding:2px 7px; border-radius:2px; margin:2px;
}
/* equation block */
.eq-block {
    background:#040e1c; border-left:3px solid #00c2ff33;
    padding:0.7rem 1rem; margin:0.5rem 0;
    font-family:'Share Tech Mono',monospace; font-size:0.8rem; color:#7ab8d0;
    border-radius:2px;
}

/* ── Physics Equations Tab ─────────────────── */
.ph-section {
    border:1px solid #0d2a40;
    border-top: 3px solid #00c2ff;
    border-radius:4px;
    background: linear-gradient(160deg,#05101e,#030c18);
    padding: 1.4rem 1.6rem 1.2rem;
    margin-bottom: 1.4rem;
}
.ph-section-title {
    font-family:'Barlow Condensed',sans-serif;
    font-size:1.1rem; letter-spacing:3px; text-transform:uppercase;
    color:#00c2ff; margin:0 0 0.9rem; padding-bottom:0.5rem;
    border-bottom:1px solid #0d2a40;
}
.ph-eq {
    background:#020912;
    border:1px solid #0d2a40;
    border-left:4px solid #00c2ff;
    border-radius:3px;
    padding:0.9rem 1.2rem;
    margin:0.7rem 0;
    font-family:'Share Tech Mono',monospace;
}
.ph-eq-main {
    font-size:1.05rem; color:#e0f4ff; letter-spacing:0.5px;
    white-space:pre; line-height:1.7;
}
.ph-eq-name {
    font-size:0.65rem; color:#00c2ff; letter-spacing:3px;
    text-transform:uppercase; margin-bottom:0.4rem;
}
.ph-desc {
    font-size:0.78rem; color:#4a8a9a; font-family:'Barlow',sans-serif;
    margin-top:0.5rem; line-height:1.65;
}
.ph-var-table {
    width:100%; border-collapse:collapse; margin-top:0.8rem;
    font-family:'Share Tech Mono',monospace; font-size:0.72rem;
}
.ph-var-table th {
    color:#00c2ff; font-size:0.62rem; letter-spacing:2px;
    text-transform:uppercase; padding:0.3rem 0.6rem;
    border-bottom:1px solid #0d2a40; text-align:left;
}
.ph-var-table td {
    padding:0.28rem 0.6rem; color:#5a9aac; border-bottom:1px solid #081624;
    vertical-align:top;
}
.ph-var-table td:first-child { color:#e0f4ff; width:18%; }
.ph-var-table tr:last-child td { border-bottom:none; }
.ph-assume {
    background:#04121e; border:1px solid #1a3a50;
    border-left:3px solid #ffa040; border-radius:3px;
    padding:0.55rem 0.9rem; margin-top:0.7rem;
    font-size:0.74rem; color:#a07040; font-family:'Barlow',sans-serif;
    line-height:1.6;
}
.ph-assume b { color:#ffb060; }
.ph-regime-bar {
    display:flex; gap:4px; margin:0.6rem 0;
}
.ph-regime-lam  { flex:1; background:#00332a; border:1px solid #00ff6640; border-radius:3px;
                  padding:0.5rem; text-align:center; font-family:'Share Tech Mono',monospace; }
.ph-regime-trans{ flex:1; background:#2a1e00; border:1px solid #ffaa0040; border-radius:3px;
                  padding:0.5rem; text-align:center; font-family:'Share Tech Mono',monospace; }
.ph-regime-turb { flex:1; background:#2a0008; border:1px solid #ff444440; border-radius:3px;
                  padding:0.5rem; text-align:center; font-family:'Share Tech Mono',monospace; }
.ph-regime-lam  .rl { color:#00ff88; font-size:0.7rem; letter-spacing:2px; }
.ph-regime-trans .rl { color:#ffaa44; font-size:0.7rem; letter-spacing:2px; }
.ph-regime-turb  .rl { color:#ff6666; font-size:0.7rem; letter-spacing:2px; }
.ph-regime-lam  .rv { color:#a0ffcc; font-size:0.82rem; margin-top:0.25rem; }
.ph-regime-trans .rv { color:#ffd080; font-size:0.82rem; margin-top:0.25rem; }
.ph-regime-turb  .rv { color:#ffaaaa; font-size:0.82rem; margin-top:0.25rem; }
.ph-note {
    background:#030d1a; border:1px solid #0d2a40; border-radius:3px;
    padding:0.5rem 0.9rem; font-size:0.74rem; color:#3a6880;
    font-family:'Share Tech Mono',monospace; margin-top:0.7rem; line-height:1.6;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  MATERIAL DATABASE
# ─────────────────────────────────────────────

WIRE_MATERIALS = {
    "Nichrome 80/20  (Ni₈₀Cr₂₀)": {
        "resistivity": 1.10e-6, "density": 8_400,
        "melting_pt": 1_400, "tc_coeff": 0.00017,
        "note": "Standard heating element; excellent oxidation resistance",
    },
    "Kanthal A1  (FeCrAl)": {
        "resistivity": 1.39e-6, "density": 7_100,
        "melting_pt": 1_500, "tc_coeff": 0.00010,
        "note": "High-temp furnace wire; superior creep resistance",
    },
    "Copper  (Annealed)": {
        "resistivity": 1.72e-8, "density": 8_960,
        "melting_pt": 1_085, "tc_coeff": 0.00393,
        "note": "Very high conductivity; low heat output at low V",
    },
    "Stainless Steel 316": {
        "resistivity": 7.40e-7, "density": 8_000,
        "melting_pt": 1_400, "tc_coeff": 0.00094,
        "note": "Corrosion resistant; moderate resistivity",
    },
    "Tungsten Wire": {
        "resistivity": 5.60e-8, "density": 19_300,
        "melting_pt": 3_422, "tc_coeff": 0.00450,
        "note": "Ultra-high temperature; brittle at room temp",
    },
}

PIPE_MATERIALS = {
    "Stainless Steel 304": {"k": 16.2,  "density": 8_000, "cp": 500,  "color": "#8a9aaa"},
    "Copper":              {"k": 385.0, "density": 8_960, "cp": 385,  "color": "#b87333"},
    "Aluminum 6061":       {"k": 167.0, "density": 2_700, "cp": 896,  "color": "#aaa9ad"},
    "Titanium Grade 2":    {"k": 16.4,  "density": 4_510, "cp": 520,  "color": "#9ca3af"},
    "Inconel 625":         {"k": 9.8,   "density": 8_440, "cp": 410,  "color": "#7c8a96"},
}

GAS_PROPERTIES = {
    "Air": {
        "M": 0.02897, "cp": 1_005, "mu": 1.81e-5,
        "k_g": 0.0262, "Pr": 0.713, "desc": "Diatomic mix, γ=1.4",
    },
    "Nitrogen  (N₂)": {
        "M": 0.02801, "cp": 1_040, "mu": 1.76e-5,
        "k_g": 0.0260, "Pr": 0.713, "desc": "Inert, similar to air",
    },
    "Argon  (Ar)": {
        "M": 0.03995, "cp": 520,   "mu": 2.27e-5,
        "k_g": 0.0177, "Pr": 0.669, "desc": "Monatomic noble gas, γ=1.67",
    },
    "Carbon Dioxide  (CO₂)": {
        "M": 0.04401, "cp": 846,   "mu": 1.49e-5,
        "k_g": 0.0166, "Pr": 0.760, "desc": "Triatomic, higher density",
    },
    "Hydrogen  (H₂)": {
        "M": 0.00202, "cp": 14_300, "mu": 8.90e-6,
        "k_g": 0.1805, "Pr": 0.706, "desc": "Lightest gas; excellent heat transfer",
    },
}

R_UNIV  = 8.314
P_ATM   = 101_325.0

# ─────────────────────────────────────────────
#  PHYSICS ENGINE
# ─────────────────────────────────────────────

def gas_density(gas_name: str, T_K: float) -> float:
    """Ideal gas: ρ(T) = P·M / (R·T)  — temperature-dependent."""
    M = GAS_PROPERTIES[gas_name]["M"]
    return P_ATM * M / (R_UNIV * T_K)


def coil_geometry(d_wire_cm, pitch_cm, pipe_od_cm, pipe_L_cm, wire_name):
    """
    Coil resistance via Pouillet's law: R = ρ_e · L_wire / A_wire
    Helical wire length accounts for pitch angle.
    """
    rho_e = WIRE_MATERIALS[wire_name]["resistivity"]
    d_w   = d_wire_cm / 100
    p     = max(pitch_cm, d_wire_cm + 0.005) / 100   # pitch ≥ wire diam
    D_p   = pipe_od_cm / 100
    L     = pipe_L_cm / 100

    N_turns    = L / p
    D_coil     = D_p + d_w                            # centre-to-centre diameter
    L_helix    = N_turns * np.pi * D_coil * np.sqrt(1 + (p / (np.pi * D_coil))**2)
    A_wire     = np.pi * (d_w / 2)**2
    R_coil     = rho_e * L_helix / A_wire

    return {
        "R": R_coil,
        "N_turns": N_turns,
        "L_wire_m": L_helix,
        "A_wire_m2": A_wire,
        "D_coil_m": D_coil,
    }


def nusselt_number(Re: float, Pr: float) -> tuple:
    """
    Nusselt correlations:
      Laminar  (Re < 2300) : Nu = 3.66  (fully-developed, const wall temp)
      Transition (2300–4000): Gnielinski with friction factor
      Turbulent (Re > 4000) : Dittus-Boelter  Nu = 0.023·Re⁰·⁸·Pr⁰·⁴
    """
    if Re < 2_300:
        return 3.66, "Laminar"
    if Re < 4_000:
        f  = (0.790 * np.log(Re) - 1.64)**(-2)
        Nu = (f / 8) * (Re - 1_000) * Pr / (1 + 12.7 * (f / 8)**0.5 * (Pr**(2/3) - 1))
        return max(Nu, 3.66), "Transition"
    # Dittus-Boelter (heating side)
    return 0.023 * Re**0.8 * Pr**0.4, "Turbulent"


def run_simulation(params: dict) -> dict:
    """
    Transient 1-D lumped thermal model.

    Physics:
    ┌─ Electrical  : P = V²/R  (const-V)  or  P = P_set  (const-P)
    ├─ Coil R      : Pouillet's law
    ├─ Gas density : Ideal gas ρ(T) = PM/RT
    ├─ Convection  : NTU-effectiveness  ε = 1 − exp(−NTU)
    ├─ Nusselt     : 3.66 / Gnielinski / Dittus-Boelter
    ├─ Reynolds    : Re = ρ v D / μ
    └─ Pipe temp   : m·cp·dT/dt = P_in − Q_conv  (lumped mass)
    """
    mode      = params["mode"]
    V         = float(params["voltage"])
    P_set     = float(params["power"])
    wire_name = params["wire_mat"]
    pipe_name = params["pipe_mat"]
    gas_name  = params["gas_mat"]

    pipe_od   = params["pipe_od_cm"] / 100
    pipe_t    = params["pipe_t_cm"]  / 100
    pipe_id   = max(pipe_od - 2 * pipe_t, 0.002)
    pipe_L    = params["pipe_L_cm"]  / 100

    A_gas     = np.pi * (pipe_id / 2)**2
    A_wall_xs = np.pi * ((pipe_od / 2)**2 - (pipe_id / 2)**2)
    A_surf    = np.pi * pipe_id * pipe_L          # inner convective area

    pm        = PIPE_MATERIALS[pipe_name]
    m_pipe    = pm["density"] * A_wall_xs * pipe_L
    cp_pipe   = pm["cp"]

    gp        = GAS_PROPERTIES[gas_name]
    cp_gas    = gp["cp"]
    mu_gas    = gp["mu"]
    k_g       = gp["k_g"]
    Pr        = gp["Pr"]

    coil      = coil_geometry(
        params["d_wire_cm"], params["pitch_cm"],
        params["pipe_od_cm"], params["pipe_L_cm"], wire_name
    )
    R_coil    = coil["R"]

    T_in      = params["T_in"]
    v0        = params["v_gas"]
    t_end     = params["t_end"]
    dt        = 0.5

    times     = np.arange(0, t_end + dt, dt)
    N         = len(times)

    # Pre-allocate output
    keys      = ["T_pipe","T_out","sccm","Re","Q_conv","P_elec",
                 "dT_gas","rho_gas","v_actual","h_conv","Nu"]
    arr       = {k: np.zeros(N) for k in keys}
    arr["time"]   = times
    arr["regime"] = ["Laminar"] * N

    T_pipe  = T_in
    T_out   = T_in
    rho_in  = gas_density(gas_name, T_in)
    mdot    = rho_in * A_gas * v0          # conserved mass flow [kg/s]
    sccm    = (mdot*60)/rho_in

    for i in range(N):
        # ── Electrical power ──────────────────────────────────────────
        P_elec = V**2 / R_coil if (mode == "Constant Voltage" and R_coil > 1e-12) else P_set

        # ── Gas state at mean temperature ─────────────────────────────
        T_mean  = (T_in + T_out) / 2.0
        rho_m   = gas_density(gas_name, T_mean)
        v_loc   = mdot / (rho_m * A_gas)          # local velocity (continuity)

        # ── Reynolds & Nusselt ────────────────────────────────────────
        Re  = rho_m * v_loc * pipe_id / mu_gas
        Nu, regime = nusselt_number(Re, Pr)
        h   = Nu * k_g / pipe_id

        # ── NTU-effectiveness convection ──────────────────────────────
        C   = mdot * cp_gas
        NTU = h * A_surf / C if C > 1e-12 else 0.0
        eps = 1.0 - np.exp(-NTU)
        T_out_new = T_in + eps * max(T_pipe - T_in, 0.0)
        Q_conv    = C * (T_out_new - T_in)

        # ── Pipe thermal inertia: m·cp·dT/dt = P − Q ─────────────────
        if m_pipe * cp_pipe > 0:
            T_pipe += (P_elec - Q_conv) / (m_pipe * cp_pipe) * dt
            T_pipe  = max(T_pipe, T_in)

        arr["T_pipe"][i]   = T_pipe
        arr["T_out"][i]    = T_out_new
        arr["sccm"][i]     = (mdot*60)/rho_m
        arr["Re"][i]       = Re
        arr["Q_conv"][i]   = Q_conv
        arr["P_elec"][i]   = P_elec
        arr["dT_gas"][i]   = T_out_new - T_in
        arr["rho_gas"][i]  = rho_m
        arr["v_actual"][i] = v_loc
        arr["h_conv"][i]   = h
        arr["Nu"][i]       = Nu
        arr["regime"][i]   = regime
        T_out = T_out_new

    arr["R_coil"]      = R_coil
    arr["coil"]        = coil
    arr["pipe_id_cm"]  = pipe_id * 100
    arr["pipe_od_cm"]  = params["pipe_od_cm"]
    arr["pipe_L_cm"]   = params["pipe_L_cm"]
    arr["d_wire_cm"]   = params["d_wire_cm"]
    arr["T_in"]        = T_in
    return arr


# ─────────────────────────────────────────────
#  COLOUR SCALES
# ─────────────────────────────────────────────

INFERNO = [
    [0.00, "#000004"], [0.13, "#1b0c41"], [0.25, "#4a0c4e"],
    [0.38, "#781c6d"], [0.50, "#a52c60"], [0.63, "#cf4446"],
    [0.75, "#ed6925"], [0.88, "#fb9b06"], [1.00, "#fcffa4"],
]

PLASMA = [
    [0.00, "#0d0887"], [0.16, "#46039f"], [0.32, "#7201a8"],
    [0.48, "#9c179e"], [0.64, "#bd3786"], [0.80, "#d8576b"],
    [0.88, "#ed7953"], [0.94, "#fb9f3a"], [1.00, "#f0f921"],
]


# ─────────────────────────────────────────────
#  CROSS-SECTION GRIDS
# ─────────────────────────────────────────────

def cs_grid(T_pipe, T_gas_bulk, T_in, r_inner, r_outer, regime, n=90):
    """Radial temperature field for cross-section view (cm coords)."""
    r_max = r_outer * 2.1
    x = np.linspace(-r_max, r_max, n)
    y = np.linspace(-r_max, r_max, n)
    X, Y = np.meshgrid(x, y)
    R = np.sqrt(X**2 + Y**2)

    T = np.full((n, n), T_in - 3.0)

    if r_inner > 0:
        gas_m = R < r_inner
        r_n   = np.clip(R / r_inner, 0, 1)
        if regime == "Turbulent":
            profile = 1.0 - 0.12 * (1 - r_n**0.07)
        else:
            profile = 1.0 - 0.38 * (1 - r_n**2)
        T_field = T_in + (T_gas_bulk - T_in) + (T_pipe - T_gas_bulk) * profile * 0.35
        T[gas_m] = T_field[gas_m]

    wall_m = (R >= r_inner) & (R <= r_outer)
    T[wall_m] = T_pipe
    return T, x, y


def long_grid(T_pipe, T_out, T_in, r_inner, r_outer, pipe_L_cm, regime, nx=140, ny=70):
    """Axial temperature field for longitudinal section view (cm coords)."""
    x  = np.linspace(0, pipe_L_cm, nx)
    y  = np.linspace(-r_outer * 1.7, r_outer * 1.7, ny)
    X, Y = np.meshgrid(x, y)

    T_axial = T_in + (T_out - T_in) * X / pipe_L_cm  # linear axial profile
    T = np.full((ny, nx), T_in - 3.0)

    if r_inner > 0:
        gas_m = np.abs(Y) < r_inner
        y_n   = np.clip(np.abs(Y) / r_inner, 0, 1)
        if regime == "Turbulent":
            rp = 1.0 - 0.12 * (1 - y_n**0.07)
        else:
            rp = 1.0 - 0.35 * (1 - y_n**2)
        T_g = T_axial * rp
        T[gas_m] = T_g[gas_m]

    wall_m = (np.abs(Y) >= r_inner) & (np.abs(Y) <= r_outer)
    T[wall_m] = T_pipe
    return T, x, y


# ─────────────────────────────────────────────
#  GRAPH — 4 subplots
# ─────────────────────────────────────────────

BG    = "#04080f"
PANEL = "#06111f"
GRID  = "#0d2040"

def make_graphs(res):
    t      = res["time"]
    T_pipe = res["T_pipe"]
    T_out  = res["T_out"]
    T_in   = res["T_in"]
    Re_arr = res["Re"]
    reg    = np.array(res["regime"])

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            "Pipe & Gas Temperature  (°C)",
            "Gas Temperature Differential  ΔT (K)",
            "Gas Mass Flow Rate  (sccm)",
            "Reynolds Number  —  Flow Regime",
        ],
        vertical_spacing=0.17,
        horizontal_spacing=0.09,
    )

    # ── 1: Temperature ─────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=t, y=T_pipe - 273.15, name="Pipe wall",
        line=dict(color="#ff6930", width=2.5),
        hovertemplate="<b>%{y:.1f} °C</b><br>t=%{x:.1f} s<extra>Pipe wall</extra>",
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=t, y=T_out - 273.15, name="Gas outlet",
        line=dict(color="#00d4ff", width=2),
        hovertemplate="<b>%{y:.1f} °C</b><br>t=%{x:.1f} s<extra>Gas outlet</extra>",
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=t, y=np.full_like(t, T_in - 273.15), name="Gas inlet",
        line=dict(color="#50e07a", width=1.5, dash="dash"),
        hovertemplate="Inlet: <b>%{y:.1f} °C</b><extra>Gas inlet</extra>",
    ), row=1, col=1)

    # ── 2: ΔT ───────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=t, y=res["dT_gas"], name="ΔT gas",
        line=dict(color="#ffd700", width=2.5),
        fill="tozeroy", fillcolor="rgba(255,215,0,0.07)",
        hovertemplate="<b>ΔT = %{y:.2f} K</b><br>t=%{x:.1f} s<extra>ΔT</extra>",
    ), row=1, col=2)
    #mdot_gs
    # ── 3: Mass flow ─────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=t, y=res["sccm"], name="SCCM",
        line=dict(color="#c084fc", width=2.5),
        fill="tozeroy", fillcolor="rgba(192,132,252,0.07)",
        hovertemplate="<b>mass flow = %{y:.5f} mass flow</b><br>t=%{x:.1f} s<extra>Mass flow</extra>",
    ), row=2, col=1)

    # ── 4: Reynolds ──────────────────────────────────────────────────
    Re_max = max(Re_arr) * 1.15 + 200

    fig.add_hrect(y0=0,     y1=2300,    fillcolor="rgb(0,255,102)", opacity=0.2,
                  line_width=0, row=2, col=2)
    fig.add_hrect(y0=2300,  y1=4000,    fillcolor="rgb(255,170,0)", opacity=0.2,
                  line_width=0, row=2, col=2)
    fig.add_hrect(y0=4000,  y1=Re_max,  fillcolor="rgb(255,68,68)", opacity=0.2,
                  line_width=0, row=2, col=2)

    fig.add_hline(y=2300, line_dash="dot", line_color="#00ff66", opacity=0.5, row=2, col=2,
                  annotation_text="Re=2300", annotation_font_color="#00ff66",
                  annotation_font_size=9)
    fig.add_hline(y=4000, line_dash="dot", line_color="#ff4444", opacity=0.5, row=2, col=2,
                  annotation_text="Re=4000", annotation_font_color="#ff4444",
                  annotation_font_size=9)

    fig.add_trace(go.Scatter(
        x=t, y=Re_arr, name="Reynolds No.",
        line=dict(color="#38bdf8", width=2.5),
        hovertemplate="<b>Re = %{y:.0f}</b><br>%{text}<br>t=%{x:.1f} s<extra>Re</extra>",
        text=reg,
    ), row=2, col=2)

    # ── Layout ───────────────────────────────────────────────────────
    fig.update_layout(
        height=700,
        paper_bgcolor=BG,
        plot_bgcolor=PANEL,
        font=dict(color="#6a9ab0", family="Share Tech Mono"),
        legend=dict(
            bgcolor="#06111f", bordercolor="#0d2a40", borderwidth=1,
            font=dict(color="#a0bfd0", size=11),
            x=0.01, y=0.98,
        ),
        hovermode="x unified",
        margin=dict(t=60, b=40, l=50, r=20),
    )

    axis_kw = dict(gridcolor=GRID, zeroline=False, color="#6a9ab0",
                   showline=True, linecolor="#0d2a40")
    for r in [1, 2]:
        for c in [1, 2]:
            fig.update_xaxes(title_text="Time (s)", **axis_kw, row=r, col=c)

    fig.update_yaxes(title_text="Temperature (°C)", **axis_kw, row=1, col=1)
    fig.update_yaxes(title_text="ΔT (K)",           **axis_kw, row=1, col=2)
    fig.update_yaxes(title_text="Mass Flow (sccm)",          **axis_kw, row=2, col=1)
    fig.update_yaxes(title_text="Reynolds No.",      **axis_kw, row=2, col=2,
                     range=[0, Re_max])

    for ann in fig.layout.annotations:
        ann.font.color  = "#00c2ff"
        ann.font.family = "Barlow Condensed"
        ann.font.size   = 13

    return fig


# ─────────────────────────────────────────────
#  ANIMATED CROSS-SECTION
# ─────────────────────────────────────────────

def _anim_buttons():
    return [dict(
        type="buttons", direction="left",
        showactive=False, y=1.04, x=0.50, xanchor="center",
        buttons=[
            dict(label="▶  Play",  method="animate",
                 args=[None, dict(frame=dict(duration=130, redraw=True),
                                  fromcurrent=True, loop=True,
                                  transition=dict(duration=0))]),
            dict(label="⏸ Pause", method="animate",
                 args=[[None], dict(frame=dict(duration=0, redraw=False),
                                    mode="immediate")]),
        ],
        font=dict(color="#00c2ff"), bgcolor="#06111f", bordercolor="#00c2ff",
    )]


def _slider(frame_indices, times):
    steps = [dict(
        args=[[str(fi)],
              dict(frame=dict(duration=0, redraw=True),
                   mode="immediate", transition=dict(duration=0))],
        label=f"{times[idx]:.0f}s",
        method="animate",
    ) for fi, idx in enumerate(frame_indices)]

    return [dict(
        active=0, steps=steps,
        transition=dict(duration=0),
        x=0, y=-0.03, len=1.0,
        currentvalue=dict(prefix="t = ", suffix=" s", visible=True,
                          xanchor="center",
                          font=dict(color="#00c2ff", family="Share Tech Mono")),
        bgcolor="#06111f", bordercolor="#0d2a40",
        font=dict(color="#3a6880"),
    )]


def make_cs_animation(res, n_frames=50):
    """Cross-section (perpendicular slice) animated heatmap."""
    times  = res["time"]
    N      = len(times)
    fidx   = np.linspace(0, N - 1, min(n_frames, N), dtype=int)

    r_inner = res["pipe_id_cm"] / 2
    r_outer = res["pipe_od_cm"] / 2
    d_wire  = res["d_wire_cm"]
    T_in    = res["T_in"]
    T_max   = float(np.max(res["T_pipe"])) + 20
    T_min   = T_in - 5

    Z0, xg, yg = cs_grid(res["T_pipe"][fidx[0]],
                          (T_in + res["T_out"][fidx[0]]) / 2,
                          T_in, r_inner, r_outer, res["regime"][fidx[0]])

    fig = go.Figure()

    # ── Heatmap (animated trace 0) ────────────────────────────────────
    fig.add_trace(go.Heatmap(
        z=Z0, x=xg, y=yg,
        colorscale=INFERNO,
        zmin=T_min, zmax=T_max,
        colorbar=dict(
            title=dict(text="T (K)", font=dict(color="white", size=11)),
            tickfont=dict(color="white"), bgcolor="#06111f", bordercolor="#0d2a40",
        ),
        hovertemplate="x:%{x:.2f} cm  y:%{y:.2f} cm<br>T = %{z:.1f} K<extra></extra>",
    ))

    # ── Pipe boundary circles ──────────────────────────────────────────
    th = np.linspace(0, 2 * np.pi, 200)
    fig.add_trace(go.Scatter(
        x=r_inner * np.cos(th), y=r_inner * np.sin(th), mode="lines",
        line=dict(color="rgba(255,255,255,0.35)", width=1.2, dash="dot"),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=r_outer * np.cos(th), y=r_outer * np.sin(th), mode="lines",
        line=dict(color="rgba(180,190,200,0.75)", width=2),
        showlegend=False, hoverinfo="skip",
    ))

    # ── Coil wire cross-sections ───────────────────────────────────────
    N_vis  = min(int(res["coil"]["N_turns"]), 18)
    r_wire = d_wire / 2
    r_coil = r_outer + r_wire
    tw     = np.linspace(0, 2 * np.pi, 30)
    for ang in np.linspace(0, 2 * np.pi, N_vis, endpoint=False):
        cx, cy = r_coil * np.cos(ang), r_coil * np.sin(ang)
        fig.add_trace(go.Scatter(
            x=cx + r_wire * np.cos(tw),
            y=cy + r_wire * np.sin(tw),
            mode="lines", line=dict(width=0),
            fill="toself", fillcolor="rgba(255,145,0,0.75)",
            showlegend=False, hoverinfo="skip",
        ))

    # ── Flow arrows ────────────────────────────────────────────────────
    for ay in np.linspace(-r_inner * 0.65, r_inner * 0.65, 5):
        fig.add_annotation(
            x=r_inner * 0.45, y=ay, ax=-r_inner * 0.35, ay=ay,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=2, arrowsize=1.1,
            arrowwidth=1.5, arrowcolor="rgba(80,200,255,0.55)",
        )

    # ── Animation frames (heatmap only) ───────────────────────────────
    frames = []
    for fi, idx in enumerate(fidx):
        Zf, _, _ = cs_grid(res["T_pipe"][idx],
                            (T_in + res["T_out"][idx]) / 2,
                            T_in, r_inner, r_outer, res["regime"][idx])
        frames.append(go.Frame(
            data=[go.Heatmap(z=Zf, x=xg, y=yg,
                             colorscale=INFERNO, zmin=T_min, zmax=T_max)],
            name=str(fi), traces=[0],
        ))
    fig.frames = frames

    span = r_outer * 1.45
    fig.update_layout(
        title=dict(text="Cross-Section  ⊥  to Flow Axis",
                   font=dict(color="#00c2ff", family="Barlow Condensed", size=15)),
        height=520,
        paper_bgcolor=BG, plot_bgcolor=BG,
        font=dict(color="white"),
        xaxis=dict(title="x (cm)", showgrid=False, zeroline=False,
                   scaleanchor="y", scaleratio=1, color="white",
                   range=[-span, span]),
        yaxis=dict(title="y (cm)", showgrid=False, zeroline=False,
                   color="white", range=[-span, span]),
        updatemenus=_anim_buttons(),
        sliders=_slider(fidx, times),
        margin=dict(t=70, b=60, l=10, r=10),
    )
    return fig


def make_long_animation(res, n_frames=50):
    """Longitudinal (axial) cross-section animated heatmap."""
    times  = res["time"]
    N      = len(times)
    fidx   = np.linspace(0, N - 1, min(n_frames, N), dtype=int)

    r_inner  = res["pipe_id_cm"] / 2
    r_outer  = res["pipe_od_cm"] / 2
    pipe_L   = res["pipe_L_cm"]
    d_wire   = res["d_wire_cm"]
    T_in     = res["T_in"]
    T_max    = float(np.max(res["T_pipe"])) + 20
    T_min    = T_in - 5

    Z0, xg, yg = long_grid(res["T_pipe"][fidx[0]], res["T_out"][fidx[0]],
                            T_in, r_inner, r_outer, pipe_L, res["regime"][fidx[0]])

    fig = go.Figure()

    fig.add_trace(go.Heatmap(
        z=Z0, x=xg, y=yg,
        colorscale=PLASMA,
        zmin=T_min, zmax=T_max,
        colorbar=dict(
            title=dict(text="T (K)", font=dict(color="white", size=11)),
            tickfont=dict(color="white"), bgcolor="#06111f", bordercolor="#0d2a40",
        ),
        hovertemplate="x:%{x:.1f} cm  y:%{y:.2f} cm<br>T = %{z:.1f} K<extra></extra>",
    ))

    # ── Static pipe boundaries ─────────────────────────────────────────
    for sign, label in [(1, "top"), (-1, "bot")]:
        fig.add_trace(go.Scatter(
            x=[0, pipe_L], y=[sign * r_inner, sign * r_inner],
            mode="lines", line=dict(color="rgba(255,255,255,0.3)", dash="dot", width=1.2),
            showlegend=False, hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=[0, pipe_L], y=[sign * r_outer, sign * r_outer],
            mode="lines", line=dict(color="rgba(180,190,200,0.7)", width=1.8),
            showlegend=False, hoverinfo="skip",
        ))

    # ── Coil turn markers ──────────────────────────────────────────────
    coil   = res["coil"]
    N_show = min(int(coil["N_turns"]), 30)
    r_wire = d_wire / 2
    if N_show > 0:
        xs = np.linspace(r_wire, pipe_L - r_wire, N_show)
        for cx in xs:
            for sign in [1, -1]:
                cy = sign * (r_outer + r_wire)
                tw = np.linspace(0, 2 * np.pi, 20)
                fig.add_trace(go.Scatter(
                    x=cx + r_wire * np.cos(tw),
                    y=cy + r_wire * np.sin(tw),
                    mode="lines", line=dict(width=0),
                    fill="toself", fillcolor="rgba(255,145,0,0.70)",
                    showlegend=False, hoverinfo="skip",
                ))

    # ── Flow arrows ────────────────────────────────────────────────────
    for ax in np.linspace(pipe_L * 0.08, pipe_L * 0.88, 9):
        fig.add_annotation(
            x=ax + pipe_L * 0.04, y=0,
            ax=ax - pipe_L * 0.01, ay=0,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=2, arrowsize=1,
            arrowwidth=1.4, arrowcolor="rgba(80,200,255,0.45)",
        )

    # ── Labels ────────────────────────────────────────────────────────
    fig.add_annotation(x=0,       y=0, text="IN",  showarrow=False,
                        font=dict(color="#50e07a", size=11, family="Share Tech Mono"),
                        xanchor="left")
    fig.add_annotation(x=pipe_L,  y=0, text="OUT", showarrow=False,
                        font=dict(color="#ff6930", size=11, family="Share Tech Mono"),
                        xanchor="right")

    # ── Animation frames ──────────────────────────────────────────────
    frames = []
    for fi, idx in enumerate(fidx):
        Zf, _, _ = long_grid(res["T_pipe"][idx], res["T_out"][idx],
                              T_in, r_inner, r_outer, pipe_L, res["regime"][idx])
        frames.append(go.Frame(
            data=[go.Heatmap(z=Zf, x=xg, y=yg,
                             colorscale=PLASMA, zmin=T_min, zmax=T_max)],
            name=str(fi), traces=[0],
        ))
    fig.frames = frames

    y_span = r_outer * 2.2
    fig.update_layout(
        title=dict(text="Longitudinal Cross-Section  ∥  to Flow",
                   font=dict(color="#00c2ff", family="Barlow Condensed", size=15)),
        height=430,
        paper_bgcolor=BG, plot_bgcolor=BG,
        font=dict(color="white"),
        xaxis=dict(title="Axial Position (cm)", showgrid=False, zeroline=False,
                   color="white", range=[-pipe_L * 0.03, pipe_L * 1.03]),
        yaxis=dict(title="Radial (cm)", showgrid=False, zeroline=False,
                   color="white", range=[-y_span, y_span]),
        updatemenus=_anim_buttons(),
        sliders=_slider(fidx, times),
        margin=dict(t=70, b=60, l=50, r=10),
    )
    return fig


# ─────────────────────────────────────────────
#  HELPER WIDGETS
# ─────────────────────────────────────────────

def mcard(label, value, unit=""):
    return (
        f'<div class="m-card">'
        f'<div class="m-lbl">{label}</div>'
        f'<div class="m-val">{value} '
        f'<span class="m-unit">{unit}</span></div>'
        f'</div>'
    )



# ─────────────────────────────────────────────
#  PHYSICS EQUATIONS TAB RENDERER
# ─────────────────────────────────────────────

def _ph(title, eq_name, eq_body, desc, variables, assumptions=None, note=None):
    """Render one equation card as an HTML block."""
    var_rows = "".join(
        f"<tr><td>{sym}</td><td>{meaning}</td><td>{unit}</td></tr>"
        for sym, meaning, unit in variables
    )
    assume_html = (
        f'<div class="ph-assume"><b>Assumptions / Limits:</b> {assumptions}</div>'
        if assumptions else ""
    )
    note_html = (
        f'<div class="ph-note">ℹ  {note}</div>' if note else ""
    )
    return f"""
<div class="ph-eq">
  <div class="ph-eq-name">{eq_name}</div>
  <div class="ph-eq-main">{eq_body}</div>
  <div class="ph-desc">{desc}</div>
  <table class="ph-var-table">
    <thead><tr><th>Symbol</th><th>Meaning</th><th>Unit</th></tr></thead>
    <tbody>{var_rows}</tbody>
  </table>
  {assume_html}
  {note_html}
</div>
"""


def render_physics_equations_tab():
    st.markdown("""
    <p style="font-family:'Share Tech Mono',monospace;font-size:0.78rem;color:#2a5a70;
              text-transform:uppercase;letter-spacing:1px;margin-bottom:1.2rem;">
    Every equation used in the simulation engine — with symbols, units, derivation context,
    and model assumptions.
    </p>
    """, unsafe_allow_html=True)

    # ══════════════════════════════════════════
    #  SECTION 1 — ELECTRICAL
    # ══════════════════════════════════════════
    st.markdown('<div class="ph-section">', unsafe_allow_html=True)
    st.markdown('<div class="ph-section-title">① Electrical — Resistive Coil</div>',
                unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(_ph(
            "Pouillet's Law — Wire Resistance",
            "Pouillet's Law  (Resistivity → Resistance)",
            "R = ρ_e · L_wire\n    ─────────────\n       A_wire",
            "The total DC resistance of the coil wire is found by Pouillet's Law. "
            "A longer wire, thinner cross-section, or higher-resistivity material all "
            "increase resistance — and therefore reduce current and power at a fixed voltage. "
            "This is the foundational link between the wire geometry you set and the heat produced.",
            [
                ("R",      "Total coil resistance",        "Ω"),
                ("ρ_e",    "Electrical resistivity of wire material", "Ω·m"),
                ("L_wire", "Total helical wire length",    "m"),
                ("A_wire", "Cross-sectional area of wire   = π(d_w/2)²", "m²"),
                ("d_w",    "Wire diameter",                "m"),
            ],
            assumptions="Uniform resistivity along the full wire length; DC steady-state (no skin effect). "
                        "Resistivity is evaluated at the reference temperature; temperature coefficient "
                        "of resistance (TCR) is listed in the material database but not applied in the "
                        "transient loop to keep the model 1st-order tractable.",
            note="For Nichrome 80/20 at ρ_e = 1.10×10⁻⁶ Ω·m, a 2 m wire of 0.8 mm diameter "
                 "gives R ≈ 4.4 Ω — yielding ~33 W at 12 V.",
        ), unsafe_allow_html=True)

        st.markdown(_ph(
            "Helical Wire Length",
            "Helix Geometry  (pitch-angle corrected arc length)",
            "L_wire = N · π · D_coil\n         · √(1 + (p / πD_coil)²)",
            "A coil wound around the pipe follows a helical path. The length is longer than "
            "a flat circle because of the axial pitch advance per turn. The Pythagorean "
            "term √(1+(p/πD)²) corrects for the helix angle — essential for tight pitches "
            "where turns are closely spaced.",
            [
                ("N",       "Number of turns  = L_pipe / pitch",  "—"),
                ("D_coil",  "Coil mean diameter = D_pipe + d_wire", "m"),
                ("p",       "Coil pitch (centre-to-centre of adjacent turns)", "m"),
                ("L_pipe",  "Pipe length",                         "m"),
            ],
            assumptions="Circular cross-section pipe; wire centre follows a perfect helix. "
                        "If pitch < wire diameter, the pitch is clipped to d_wire to prevent overlapping turns.",
        ), unsafe_allow_html=True)

    with col2:
        st.markdown(_ph(
            "Electrical Power — Constant Voltage",
            "Joule Heating  (Constant-Voltage Mode)",
            "P = V²\n    ──\n    R",
            "When a fixed voltage V is applied across the coil, all electrical power is "
            "dissipated as heat (Joule / Ohmic heating). Power depends inversely on resistance, "
            "so a thicker or shorter wire produces more heat at the same voltage. "
            "This is the primary energy source in the simulation.",
            [
                ("P", "Electrical power dissipated in coil", "W"),
                ("V", "Voltage across coil terminals (0–24 V)", "V"),
                ("R", "Coil resistance (from Pouillet's Law)", "Ω"),
            ],
            assumptions="All electrical energy converts to heat in the wire (100% efficiency). "
                        "No eddy currents, no radiation losses from the wire itself.",
        ), unsafe_allow_html=True)

        st.markdown(_ph(
            "Current",
            "Ohm's Law  (Current)",
            "I = V / R     or     I = √(P / R)",
            "Current follows directly from Ohm's Law. In constant-power mode the voltage "
            "is back-calculated from P and R to report the implied current. Knowing I helps "
            "verify that the wire current density stays within safe limits for the chosen material.",
            [
                ("I", "Current through coil wire", "A"),
                ("V", "Applied voltage",           "V"),
                ("R", "Coil resistance",           "Ω"),
                ("P", "Power (constant-P mode)",   "W"),
            ],
        ), unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # ══════════════════════════════════════════
    #  SECTION 2 — GAS PROPERTIES
    # ══════════════════════════════════════════
    st.markdown('<div class="ph-section">', unsafe_allow_html=True)
    st.markdown('<div class="ph-section-title">② Gas Properties — Temperature-Dependent Density</div>',
                unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(_ph(
            "Ideal Gas Law — Density",
            "Ideal Gas Law  (Temperature-Dependent Density)",
            "       P · M\nρ(T) = ─────\n       R_u · T",
            "As the gas heats up, it expands: density drops inversely with absolute temperature. "
            "This is the key coupling between thermal and flow physics — a hotter gas is less "
            "dense, so at constant mass-flow-rate, the local velocity increases downstream. "
            "The model re-evaluates ρ at every time step using the mean bulk temperature.",
            [
                ("ρ(T)", "Gas density at temperature T",           "kg/m³"),
                ("P",    "Absolute gas pressure (assumed 1 atm = 101 325 Pa)", "Pa"),
                ("M",    "Molar mass of gas species",              "kg/mol"),
                ("R_u",  "Universal gas constant  = 8.314",        "J/(mol·K)"),
                ("T",    "Absolute gas temperature",               "K"),
            ],
            assumptions="Gas behaves ideally (low pressure, moderate temperature). "
                        "Pressure is constant at 1 atm — no pressure-drop model along the pipe. "
                        "cp, μ, k, Pr are held at reference values (temperature dependence of "
                        "transport properties is not included in this version).",
            note="For air at 20 °C: ρ = 101325 × 0.02897 / (8.314 × 293.15) ≈ 1.204 kg/m³. "
                 "At 200 °C: ρ ≈ 0.746 kg/m³ — a 38% reduction.",
        ), unsafe_allow_html=True)

    with col2:
        st.markdown(_ph(
            "Mass Flow Rate & Continuity",
            "Continuity Equation  (Mass Flow Rate)",
            "ṁ = ρ(T_in) · A_gas · v_inlet\n\nv_local = ṁ / (ρ(T_mean) · A_gas)",
            "Mass flow rate ṁ is calculated once at the inlet using the inlet density and the "
            "user-set velocity. It is then conserved throughout the pipe (no leaks, steady flow). "
            "Because density decreases with temperature, the local velocity v_local increases "
            "along the pipe to maintain ṁ = const — captured in the second equation above.",
            [
                ("ṁ",       "Mass flow rate",                   "kg/s"),
                ("ρ(T_in)", "Density at inlet temperature",     "kg/m³"),
                ("A_gas",   "Pipe inner cross-section area  = π(D_i/2)²", "m²"),
                ("v_inlet", "User-set inlet gas velocity",     "m/s"),
                ("v_local", "Local velocity at mean temperature", "m/s"),
                ("T_mean",  "Bulk mean temperature  = (T_in+T_out)/2", "K"),
            ],
            assumptions="Incompressible-like continuity (low Mach number). Uniform velocity profile "
                        "across the cross-section (plug flow) for mass-flow calculation; a parabolic "
                        "or turbulent profile is used only in the visualiser heatmaps.",
        ), unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # ══════════════════════════════════════════
    #  SECTION 3 — REYNOLDS & FLOW REGIME
    # ══════════════════════════════════════════
    st.markdown('<div class="ph-section">', unsafe_allow_html=True)
    st.markdown('<div class="ph-section-title">③ Flow Regime — Reynolds Number</div>',
                unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(_ph(
            "Reynolds Number",
            "Reynolds Number  (Inertia / Viscosity Ratio)",
            "Re = ρ · v_local · D_i\n     ────────────────\n           μ",
            "The Reynolds number is the ratio of inertial to viscous forces in the flow. "
            "It determines whether the gas flows in smooth parallel layers (laminar) "
            "or in chaotic mixing eddies (turbulent). Because ρ and v_local both "
            "change with temperature, Re is re-evaluated at every time step — it is "
            "not constant during the transient.",
            [
                ("Re",      "Reynolds number (dimensionless)",    "—"),
                ("ρ",       "Local gas density  ρ(T_mean)",       "kg/m³"),
                ("v_local", "Local mean velocity",                "m/s"),
                ("D_i",     "Pipe inner diameter",                "m"),
                ("μ",       "Dynamic viscosity of gas (const.)",  "Pa·s"),
            ],
            assumptions="μ is treated as constant (evaluated at inlet T). In reality μ for gases "
                        "increases with T (Sutherland's law), which would slightly decrease Re at "
                        "higher temperatures — a minor secondary effect.",
        ), unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="ph-eq">
          <div class="ph-eq-name">Flow Regime Classification</div>
          <div class="ph-regime-bar">
            <div class="ph-regime-lam">
              <div class="rl">LAMINAR</div>
              <div class="rv">Re &lt; 2 300</div>
            </div>
            <div class="ph-regime-trans">
              <div class="rl">TRANSITION</div>
              <div class="rv">2 300 – 4 000</div>
            </div>
            <div class="ph-regime-turb">
              <div class="rl">TURBULENT</div>
              <div class="rv">Re &gt; 4 000</div>
            </div>
          </div>
          <div class="ph-desc">
            The critical Reynolds number for pipe flow is universally established at <b>Re ≈ 2300</b>
            (Osborne Reynolds, 1883). Below this, viscous forces damp perturbations and the flow
            remains laminar. Above 4000 turbulent eddies dominate. In between, intermittent turbulent
            bursts coexist with laminar regions — the <em>transition</em> or <em>buffer</em> zone.
            The flow regime directly selects which Nusselt correlation is applied (see Section ④),
            so small changes in velocity or temperature can trigger a step-change in heat transfer
            coefficient.
          </div>
          <div class="ph-note">
            The simulator tracks regime changes in real time and colours the Reynolds graph
            accordingly: green band = laminar, amber = transition, red = turbulent.
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # ══════════════════════════════════════════
    #  SECTION 4 — NUSSELT / CONVECTION
    # ══════════════════════════════════════════
    st.markdown('<div class="ph-section">', unsafe_allow_html=True)
    st.markdown('<div class="ph-section-title">④ Forced Convection — Nusselt Number Correlations</div>',
                unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(_ph(
            "Laminar Nusselt — Fully Developed",
            "Laminar Flow  (Re < 2300)  —  Constant Wall Temperature",
            "Nu = 3.66",
            "The Nusselt number (Nu) is a dimensionless parameter in heat transfer analysis representing the ratio of convective to conductive heat transfer across a fluid boundary "
            "For fully developed laminar pipe flow with a constant wall temperature boundary "
            "condition, the Nusselt number converges analytically to the exact value 3.66. "
            "This is an eigenvalue solution to the energy equation in cylindrical coordinates. "
            "It is independent of Re, Pr, and pipe length once hydrodynamically and thermally "
            "developed — implying a low but steady heat transfer coefficient.",
            [
                ("Nu", "Nusselt number (dimensionless)", "—"),
            ],
            assumptions="Fully thermally developed flow — the temperature profile has reached its "
                        "self-similar shape. Entry-length effects (Graetz problem) are ignored; "
                        "in short pipes or at low Re the actual Nu can be 20–50% higher near the inlet.",
            note="Nu=3.66 corresponds to constant wall temperature. The companion value for "
                 "constant heat flux (our case at constant power) is Nu=4.36. We use 3.66 as "
                 "a conservative estimate since the real BC is between the two.",
        ), unsafe_allow_html=True)

        st.markdown(_ph(
            "Dittus-Boelter — Turbulent",
            "Dittus-Boelter  (Re > 4000)  —  Turbulent Forced Convection",
            "Nu = 0.023 · Re⁰·⁸ · Prⁿ\n\n  n = 0.4  (wall hotter than gas)\n  n = 0.3  (gas hotter than wall)",
            "The Dittus-Boelter equation (1930) is the workhorse of turbulent pipe-flow heat "
            "transfer. The strong Re⁰·⁸ dependence means turbulence dramatically boosts the "
            "convective coefficient h — often 10–50× higher than laminar Nu. "
            "We use n=0.4 throughout because the pipe wall is always hotter than the gas "
            "(heating mode).",
            [
                ("Nu", "Nusselt number",               "—"),
                ("Re", "Reynolds number at local T",   "—"),
                ("Pr", "Prandtl number  = μ·cp / k_g", "—"),
                ("n",  "Exponent: 0.4 heating, 0.3 cooling", "—"),
            ],
            assumptions="Valid for: Re > 10 000, 0.6 < Pr < 160, L/D > 10. "
                        "Applied here starting at Re=4000 — slightly outside the strict validity range. "
                        "For the transition zone, Gnielinski (below) is more accurate.",
        ), unsafe_allow_html=True)

    with col2:
        st.markdown(_ph(
            "Gnielinski — Transition Zone",
            "Gnielinski Correlation  (2300 < Re < 10⁶)",
            "         (f/8)(Re − 1000)·Pr\nNu = ───────────────────────────────\n      1 + 12.7√(f/8) · (Pr²/³ − 1)\n\nf = (0.790·ln Re − 1.64)⁻²\n    (Petukhov friction factor)",
            "The Gnielinski correlation is an accurate, widely used empirical formula for calculating the Nusselt number (Nu) during forced convection in circular pipes, particularly in the transition and turbulent flow regimes Re = (2300-10^6) "
            "both transition and turbulent regimes (Re from 2300 to 10⁶). It is significantly "
            "more accurate than Dittus-Boelter in the 2300–10000 Re range because it explicitly "
            "accounts for the friction factor f, which captures the momentum exchange that drives "
            "heat transfer. The friction factor comes from the Petukhov formula.",
            [
                ("Nu", "Nusselt number",                        "—"),
                ("f",  "Darcy–Weisbach friction factor (Petukhov)", "—"),
                ("Re", "Reynolds number",                       "—"),
                ("Pr", "Prandtl number",                        "—"),
            ],
            assumptions="Properties at bulk mean temperature. Valid 2300 < Re < 5×10⁶, 0.5 < Pr < 2000. "
                        "Result is floored at Nu=3.66 to prevent unphysical values near Re=2300.",
            note="The (Re−1000) term is Gnielinski's correction to avoid discontinuity at the "
                 "laminar-transition boundary. Without it, the original Petukhov formula gives Nu=0 at Re=2300.",
        ), unsafe_allow_html=True)

        st.markdown(_ph(
            "Convective Heat Transfer Coefficient",
            "Newton's Law of Cooling  (h from Nu)",
            "h = Nu · k_gas\n    ──────────\n       D_i",
            "Newton's Law of Cooling states that the rate of heat loss of a body is directly proportional to the temperature difference between the body (T) and its surroundings (Ts)" \
            "expressed as dQ/dt = -hA(T-Ts)"
            "where 'h' is the convection heat transfer coefficient, determined from the dimensionless Nusselt number (Nu)"
            "It is obtained by scaling Nu by the gas thermal conductivity and the pipe diameter. "
            "h (W/m²·K) is the proportionality between wall temperature difference and heat flux: "
            "q'' = h·(T_wall − T_bulk).",
            [
                ("h",     "Convective heat transfer coefficient", "W/(m²·K)"),
                ("Nu",    "Nusselt number (from regime correlation)", "—"),
                ("k_gas", "Thermal conductivity of gas",          "W/(m·K)"),
                ("D_i",   "Pipe inner diameter",                  "m"),
            ],
        ), unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # ══════════════════════════════════════════
    #  SECTION 5 — NTU HEAT EXCHANGER
    # ══════════════════════════════════════════
    st.markdown('<div class="ph-section">', unsafe_allow_html=True)
    st.markdown('<div class="ph-section-title">⑤ NTU-Effectiveness — Gas Outlet Temperature</div>',
                unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(_ph(
            "Number of Transfer Units",
            "NTU Definition",
            "NTU = h · A_surface\n      ─────────────\n         ṁ · cp_gas",
            "NTU (Number of Transfer Units) is a dimensionless capacity ratio that measures "
            "how effective a heat exchanger section is. High NTU = large surface area, high h, "
            "or slow mass flow — all of which allow the gas to approach the wall temperature. "
            "NTU = 0 means no heat transfer; NTU → ∞ means the gas exits at the wall temperature.",
            [
                ("NTU",       "Number of Transfer Units",           "—"),
                ("h",         "Convective coefficient",             "W/(m²·K)"),
                ("A_surface", "Pipe inner surface area  = π·D_i·L_pipe", "m²"),
                ("ṁ",         "Mass flow rate",                    "kg/s"),
                ("cp_gas",    "Specific heat of gas at const. pressure", "J/(kg·K)"),
            ],
            note="NTU is large when flow is slow, the pipe is long, or h is high (turbulent). "
                 "For a 40 cm pipe, air at 0.5 m/s, h≈20 W/m²K → NTU ≈ 0.55.",
        ), unsafe_allow_html=True)

    with col2:
        st.markdown(_ph(
            "Effectiveness & Outlet Temperature",
            "NTU-Effectiveness Method  (Single-Fluid HX)",
            "ε = 1 − exp(−NTU)\n\nT_out = T_in + ε · (T_pipe − T_in)\n\nQ_conv = ṁ · cp · (T_out − T_in)",
            "The effectiveness ε (0 to 1) tells us what fraction of the maximum possible heat "
            "transfer is actually achieved. For a pipe with hot walls and a single gas stream "
            "(no second fluid), the NTU-effectiveness formula reduces to this elegant single "
            "exponential. T_out then gives the gas exit temperature, and Q_conv is the power "
            "removed from the wall — the sink term in the pipe's energy balance.",
            [
                ("ε",       "Heat exchanger effectiveness  ∈ [0,1]", "—"),
                ("T_out",   "Gas outlet temperature",               "K"),
                ("T_in",    "Gas inlet temperature (const.)",       "K"),
                ("T_pipe",  "Pipe wall temperature (current step)", "K"),
                ("Q_conv",  "Heat convected into gas per second",   "W"),
                ("ṁ·cp",    "Fluid heat capacity rate",             "W/K"),
            ],
            assumptions="Pipe wall temperature is spatially uniform (lumped) at any given time step. "
                        "ε > 0 only when T_pipe > T_in. The model does not handle gas-cooling the pipe "
                        "(T_pipe < T_in) since there is no external cooling.",
        ), unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # ══════════════════════════════════════════
    #  SECTION 6 — PIPE THERMAL INERTIA
    # ══════════════════════════════════════════
    st.markdown('<div class="ph-section">', unsafe_allow_html=True)
    st.markdown('<div class="ph-section-title">⑥ Pipe Thermal Inertia — Transient Energy Balance</div>',
                unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(_ph(
            "Lumped-Mass Energy Balance",
            "1st Law of Thermodynamics  (Pipe Control Volume)",
            "     dT_pipe\nm·cp·──────── = P_elec − Q_conv\n       dt\n\nDiscretised (Forward Euler):\nT_pipe[n+1] = T_pipe[n]\n  + (P_elec − Q_conv) · Δt / (m·cp)",
            "The pipe is modelled as a single lumped thermal mass. All electrical power P_elec "
            "goes in; convective heat Q_conv goes out into the gas. The net surplus heats the "
            "pipe. At steady state dT/dt → 0, so P_elec = Q_conv — the pipe temperature "
            "stabilises at whatever value makes the gas carry away exactly the supplied power. "
            "The time constant τ = m·cp / (h·A) governs how quickly this equilibrium is reached.",
            [
                ("m",       "Pipe wall mass  = ρ_pipe · A_wall · L_pipe", "kg"),
                ("cp",      "Specific heat of pipe material",   "J/(kg·K)"),
                ("dT/dt",   "Rate of pipe temperature change",  "K/s"),
                ("P_elec",  "Electrical power in",              "W"),
                ("Q_conv",  "Convective heat out to gas",       "W"),
                ("Δt",      "Time step (0.5 s in simulation)",  "s"),
            ],
            assumptions="Lumped capacitance: Biot number Bi = h·(t_wall/2)/k_pipe ≪ 1 assumed — valid "
                        "for thin metal walls with high k. Radiation from pipe outer surface and "
                        "conduction along the pipe axis are neglected.",
            note="Time constant τ = m·cp / (h·A_surf). Copper pipe: small τ (heats fast). "
                 "Inconel pipe: large τ (heats slowly due to low k and high cp·ρ).",
        ), unsafe_allow_html=True)

    with col2:
        st.markdown(_ph(
            "Pipe Wall Geometry & Thermal Mass",
            "Pipe Wall Cross-Section",
            "A_wall = π/4 · (D_o² − D_i²)\nm_pipe = ρ_pipe · A_wall · L\nA_surf  = π · D_i · L",
            "The pipe wall cross-sectional area A_wall determines the thermal mass m·cp "
            "(how much energy is needed to raise the pipe by 1 K). "
            "A thicker wall stores more energy and slows the transient. "
            "A_surf is the inner surface area — the interface where convection from pipe "
            "to gas actually occurs.",
            [
                ("A_wall",  "Pipe wall cross-sectional area",   "m²"),
                ("D_o",     "Pipe outer diameter",              "m"),
                ("D_i",     "Pipe inner diameter  = D_o − 2·t", "m"),
                ("t",       "Wall thickness",                   "m"),
                ("ρ_pipe",  "Pipe material density",            "kg/m³"),
                ("L",       "Pipe length",                      "m"),
                ("A_surf",  "Inner convective surface area",    "m²"),
            ],
        ), unsafe_allow_html=True)

        st.markdown(_ph(
            "Prandtl Number",
            "Prandtl Number  (Momentum / Thermal Diffusivity Ratio)",
            "Pr = μ · cp_gas\n     ──────────\n        k_gas",
            "The Prandtl number compares the thickness of the velocity boundary layer to the "
            "thermal boundary layer. Pr < 1 (liquid metals) → thermal BL grows faster; "
            "Pr > 1 (oils) → velocity BL thicker. For gases, Pr ≈ 0.7 — velocity and thermal "
            "BLs are comparable. Pr appears in every Nusselt correlation.",
            [
                ("Pr",     "Prandtl number (dimensionless)", "—"),
                ("μ",      "Dynamic viscosity",              "Pa·s"),
                ("cp_gas", "Specific heat at const. pressure", "J/(kg·K)"),
                ("k_gas",  "Thermal conductivity of gas",    "W/(m·K)"),
            ],
            note="Air: Pr≈0.713. H₂: Pr≈0.706. CO₂: Pr≈0.760. Argon: Pr≈0.669. "
                 "All gases in this simulator have Pr within 0.67–0.76.",
        ), unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # ══════════════════════════════════════════
    #  SECTION 7 — MODEL FLOWCHART
    # ══════════════════════════════════════════
    st.markdown('<div class="ph-section">', unsafe_allow_html=True)
    st.markdown('<div class="ph-section-title">⑦ Simulation Loop — Equation Coupling & Order of Operations</div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div class="ph-eq">
      <div class="ph-eq-name">Per-Timestep Computation Order  (Forward Euler, Δt = 0.5 s)</div>
      <div class="ph-eq-main" style="font-size:0.82rem;line-height:2.1;">
  ① GEOMETRY (once)
      R_coil  ←  Pouillet  [ρ_e, L_wire(N,D,p), A_wire]
      m_pipe  ←  ρ_pipe · A_wall · L

  ② ELECTRICAL POWER (per step)
      Const-V mode :  P_elec = V² / R_coil
      Const-P mode :  P_elec = P_set  (user-defined)

  ③ DENSITY & VELOCITY (per step, mean temperature)
      ρ_m    = P_atm · M / (R_u · T_mean)        ← Ideal Gas
      v_loc  = ṁ / (ρ_m · A_gas)                 ← Continuity

  ④ FLOW REGIME (per step)
      Re = ρ_m · v_loc · D_i / μ
      if Re < 2300  →  Nu = 3.66               (Laminar, analytical)
      if 2300–4000  →  Nu = Gnielinski(Re, Pr)  (Transition)
      if Re > 4000  →  Nu = 0.023·Re⁰·⁸·Pr⁰·⁴  (Dittus-Boelter)
      h = Nu · k_gas / D_i

  ⑤ GAS OUTLET TEMPERATURE (per step)
      NTU   = h · A_surf / (ṁ · cp_gas)
      ε     = 1 − exp(−NTU)
      T_out = T_in + ε · (T_pipe − T_in)
      Q_conv = ṁ · cp_gas · (T_out − T_in)

  ⑥ PIPE TEMPERATURE UPDATE (per step)
      T_pipe ← T_pipe + (P_elec − Q_conv) · Δt / (m_pipe · cp_pipe)

  ⑦ RECORD & ADVANCE  →  repeat from ③ for next Δt
      </div>
      <div class="ph-assume" style="margin-top:0.9rem;">
        <b>Coupling summary:</b>
        Electrical power heats the pipe (⑥). The pipe heats the gas via NTU-ε (⑤).
        Gas temperature feeds back into density (③), velocity (③), and Re (④),
        which changes the Nusselt number (④) and h (④), which changes NTU (⑤)
        and Q_conv (⑤), closing the loop. The only external input is P_elec.
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # ══════════════════════════════════════════
    #  SECTION 8 — SYMBOL GLOSSARY
    # ══════════════════════════════════════════
    st.markdown('<div class="ph-section">', unsafe_allow_html=True)
    st.markdown('<div class="ph-section-title">⑧ Complete Symbol Glossary</div>',
                unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    gloss = [
        # (symbol, description, unit)
        ("R",       "Coil electrical resistance",        "Ω"),
        ("ρ_e",     "Electrical resistivity",            "Ω·m"),
        ("L_wire",  "Total helical coil wire length",    "m"),
        ("A_wire",  "Wire cross-section area",           "m²"),
        ("d_w",     "Wire diameter",                     "m"),
        ("N",       "Number of coil turns",              "—"),
        ("D_coil",  "Coil mean diameter",                "m"),
        ("p",       "Coil pitch",                        "m"),
        ("V",       "Applied voltage",                   "V"),
        ("P",       "Electrical power",                  "W"),
        ("I",       "Current",                           "A"),
        ("ρ(T)",    "Gas density (temp-dependent)",      "kg/m³"),
        ("M",       "Molar mass of gas",                 "kg/mol"),
        ("R_u",     "Universal gas constant  8.314",     "J/(mol·K)"),
        ("T",       "Absolute temperature",              "K"),
        ("P_atm",   "Atmospheric pressure  101325",      "Pa"),
        ("ṁ",       "Mass flow rate",                   "kg/s"),
        ("A_gas",   "Pipe inner cross-section area",    "m²"),
        ("v",       "Gas velocity",                      "m/s"),
        ("Re",      "Reynolds number",                   "—"),
        ("μ",       "Dynamic viscosity",                 "Pa·s"),
        ("D_i",     "Pipe inner diameter",               "m"),
        ("D_o",     "Pipe outer diameter",               "m"),
        ("Nu",      "Nusselt number",                    "—"),
        ("Pr",      "Prandtl number",                    "—"),
        ("k_gas",   "Gas thermal conductivity",          "W/(m·K)"),
        ("cp_gas",  "Gas specific heat (const. P)",      "J/(kg·K)"),
        ("h",       "Convective heat transfer coeff.",   "W/(m²·K)"),
        ("f",       "Darcy-Weisbach friction factor",   "—"),
        ("NTU",     "Number of Transfer Units",          "—"),
        ("ε",       "Heat exchanger effectiveness",      "—"),
        ("T_in",    "Gas inlet temperature",             "K"),
        ("T_out",   "Gas outlet temperature",            "K"),
        ("T_pipe",  "Pipe wall temperature (lumped)",    "K"),
        ("Q_conv",  "Convective heat transfer rate",     "W"),
        ("A_surf",  "Pipe inner surface area",           "m²"),
        ("m_pipe",  "Pipe wall mass",                    "kg"),
        ("cp_pipe", "Pipe material specific heat",       "J/(kg·K)"),
        ("ρ_pipe",  "Pipe material density",             "kg/m³"),
        ("t",       "Pipe wall thickness",               "m"),
        ("L_pipe",  "Pipe length",                       "m"),
        ("Δt",      "Simulation time step  (0.5 s)",     "s"),
        ("ΔT_gas",  "Gas temperature rise  T_out−T_in",  "K"),
        ("k_pipe",  "Pipe thermal conductivity",         "W/(m·K)"),
    ]
    n = len(gloss)
    per = (n + 2) // 3
    for i, col in enumerate([c1, c2, c3]):
        rows = gloss[i*per:(i+1)*per]
        rows_html = "".join(
            f"<tr><td>{sym}</td><td>{desc}</td><td>{unit}</td></tr>"
            for sym, desc, unit in rows
        )
        col.markdown(f"""
        <table class="ph-var-table" style="margin-top:0">
          <thead><tr><th>Symbol</th><th>Description</th><th>Unit</th></tr></thead>
          <tbody>{rows_html}</tbody>
        </table>
        """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  MAIN APP
# ─────────────────────────────────────────────

def main():
    # ── Title ──────────────────────────────────────────────────────────
    st.markdown("""
    <div class="title-bar">
      <h1 style="color:#00c2ff;margin:0;font-size:1.9rem;letter-spacing:3px;">
        ⚡ RESISTIVE HEATING SIMULATOR
      </h1>
      <p style="color:#2a5a70;margin:0.25rem 0 0;font-family:'Share Tech Mono',monospace;font-size:0.78rem;">
        Coil-Heated Pipe Flow &nbsp;|&nbsp; NTU-Effectiveness &nbsp;|&nbsp;
        Dittus-Boelter equation &nbsp;|&nbsp; Gnielinski Correlation &nbsp;|&nbsp; Ideal Gas equation ρ(T)
      </p>
    </div>
    """, unsafe_allow_html=True)

    # ── SIDEBAR ────────────────────────────────────────────────────────
    with st.sidebar:
        run_btn = st.button("▶  RUN  SIMULATION")
        st.markdown("---")

        st.markdown("### ⚡ Heating Mode")
        mode = st.radio("", ["Constant Voltage", "Constant Power"], horizontal=True,
                        label_visibility="collapsed")

        if mode == "Constant Voltage":
            voltage   = st.slider("Voltage  (V)", 0.0, 24.0, 12.0, 0.5,
                                   format="%.1f V")
            power_set = 0.0
        else:
            power_set = st.slider("Power  (W)", 0.0, 100.0, 30.0, 1.0,
                                   format="%.0f W")
            voltage   = 0.0

        st.markdown("### 🧲 Materials")
        wire_mat = st.selectbox("Coil Wire Material", list(WIRE_MATERIALS.keys()))
        pipe_mat = st.selectbox("Pipe Material",      list(PIPE_MATERIALS.keys()))
        gas_mat  = st.selectbox("Gas Inside Pipe",    list(GAS_PROPERTIES.keys()))

        st.markdown("### 📐 Geometry  (cm)")
        c1, c2 = st.columns(2)
        with c1:
            pipe_od_cm = st.number_input("Pipe OD",      0.5, 20.0, 2.5, 0.1,
                                          format="%.2f")
            pipe_t_cm  = st.number_input("Wall Thickness", 0.03, 2.0, 0.15, 0.01,
                                          format="%.2f",
                                          help="Pipe wall thickness in cm")
        with c2:
            pipe_L_cm  = st.number_input("Pipe Length",   2.0, 200.0, 40.0, 1.0,
                                          format="%.1f")
            d_wire_cm  = st.number_input("Wire Diameter", 0.01, 1.0, 0.08, 0.01,
                                          format="%.3f",
                                          help="Coil wire diameter in cm")

        pitch_cm = st.number_input("Coil Pitch (cm)", 0.04, 5.0, 0.22, 0.02,
                                    format="%.2f",
                                    help="Centre-to-centre spacing of coil turns")

        # Geometry warnings
        pipe_id_cm = pipe_od_cm - 2 * pipe_t_cm
        if pipe_id_cm <= 0.1:
            st.markdown('<div class="warn-card">⚠ Wall too thick — inner diameter very small</div>',
                        unsafe_allow_html=True)
        if pitch_cm < d_wire_cm:
            st.markdown('<div class="warn-card">⚠ Pitch < wire diam — will be auto-corrected</div>',
                        unsafe_allow_html=True)

        st.markdown("### 💨 Gas Flow")
        v_gas       = st.slider("Inlet Velocity  (m/s)", 0.01, 15.0, 0.80, 0.01, format="%.2f m/s")
        T_inlet_C   = st.number_input("Inlet Temperature  (°C)", -40.0, 300.0, 20.0, 1.0)

        st.markdown("### ⏱ Simulation")
        t_end = st.slider("Duration  (s)", 30, 600, 200, 10)

        st.markdown("---")
        st.markdown("Credits: Suryansh Singh")
        st.markdown("Mail: f20230196@goa.bits-pilani.ac.in")

        

    # ── RUN / LOAD ──────────────────────────────────────────────────────
    if run_btn:
        params = dict(
            mode=mode, voltage=voltage, power=power_set,
            wire_mat=wire_mat, pipe_mat=pipe_mat, gas_mat=gas_mat,
            pipe_od_cm=pipe_od_cm, pipe_t_cm=pipe_t_cm,
            pipe_L_cm=pipe_L_cm, d_wire_cm=d_wire_cm,
            pitch_cm=pitch_cm, v_gas=v_gas,
            T_in=T_inlet_C + 273.15, t_end=t_end,
        )
        with st.spinner("⚙  Running transient simulation…"):
            res = run_simulation(params)
        st.session_state["res"]    = res
        st.session_state["params"] = params

    # ── DISPLAY ─────────────────────────────────────────────────────────
    if "res" not in st.session_state:
        st.markdown("""
        <div style="text-align:center;padding:5rem 1rem;color:#1a4060">
          <div style="font-size:4rem;margin-bottom:1rem">⚡</div>
          <h2 style="color:#00c2ff;font-family:'Barlow Condensed',sans-serif;
                     letter-spacing:3px;font-size:1.6rem;">
            CONFIGURE &amp; RUN SIMULATION
          </h2>
          <p style="font-family:'Share Tech Mono',monospace;font-size:0.82rem;
                    max-width:480px;margin:auto;line-height:1.8">
            Select materials, geometry, and operating conditions in the<br>
            sidebar, then press <b style="color:#00c2ff">RUN SIMULATION</b>.
          </p>
          <br>
          <div>
            <span class="pbadge">Pouillet's Law</span>
            <span class="pbadge">Ideal Gas ρ(T)</span>
            <span class="pbadge">NTU-Effectiveness</span>
            <span class="pbadge">Dittus-Boelter</span>
            <span class="pbadge">Gnielinski</span>
            <span class="pbadge">Reynolds Criterion</span>
            <span class="pbadge">Lumped Thermal Mass</span>
          </div>
        </div>
        """, unsafe_allow_html=True)
        return

    res    = st.session_state["res"]
    params = st.session_state["params"]

    # ── SUMMARY METRICS ─────────────────────────────────────────────────
    R_c = res["R_coil"]
    coil = res["coil"]

    if params["mode"] == "Constant Voltage":
        P_act = params["voltage"]**2 / R_c if R_c > 1e-12 else 0.0
        I_act = params["voltage"] / R_c if R_c > 1e-12 else 0.0
    else:
        P_act = params["power"]
        I_act = np.sqrt(P_act / R_c) if R_c > 1e-12 else 0.0

    T_final    = res["T_pipe"][-1] - 273.15
    dT_final   = res["dT_gas"][-1]
    Re_final   = res["Re"][-1]
    reg_final  = res["regime"][-1]

    cols = st.columns(7)
    vals = [
        ("Coil Resistance",   f"{R_c:.4f}",          "Ω"),
        ("Coil Turns",        f"{coil['N_turns']:.1f}", "turns"),
        ("Wire Length",       f"{coil['L_wire_m']*100:.1f}", "cm"),
        ("Actual Power",      f"{P_act:.2f}",         "W"),
        ("Pipe Temp (final)", f"{T_final:.1f}",       "°C"),
        ("Gas ΔT (final)",    f"{dT_final:.2f}",      "K"),
        (f"Reynolds ({reg_final})", f"{Re_final:.0f}", ""),
    ]
    for col, (lbl, val, unit) in zip(cols, vals):
        with col:
            st.markdown(mcard(lbl, val, unit), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── TABS ────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs(
        ["📊   GRAPHS", "🔬   CROSS-SECTION VIEWER",
         "📋   PHYSICS  &  PARAMETERS", "📐   PHYSICS  EQUATIONS"]
    )

    # ── TAB 1: Graphs ───────────────────────────────────────────────────
    with tab1:
        st.plotly_chart(make_graphs(res), use_container_width=True)

    # ── TAB 2: Visualizers ──────────────────────────────────────────────
    with tab2:
        st.markdown(
            "<p style='color:#3a6880;font-size:0.78rem;font-family:Share Tech Mono;"
            "text-transform:uppercase;letter-spacing:1px'>"
            "Press ▶ Play to animate heating over time. "
            "Click/drag the slider to jump to any time step. "
            "Hover over the heatmap to read exact temperatures.</p>",
            unsafe_allow_html=True,
        )
        c_cs, c_lg = st.columns([5, 7])
        with c_cs:
            st.plotly_chart(make_cs_animation(res), use_container_width=True)
        with c_lg:
            st.plotly_chart(make_long_animation(res), use_container_width=True)

    # ── TAB 4: Physics Equations ─────────────────────────────────────────
    with tab4:
        render_physics_equations_tab()

    # ── TAB 3: Physics info ─────────────────────────────────────────────
    with tab3:
        c_left, c_right = st.columns(2)

        with c_left:
            st.markdown("#### ⚡ Electrical / Coil")
            st.markdown(f"""
            <div class="eq-block">
Coil resistance  R = ρ_e · L_wire / A_wire
Helical length   L = N·π·D·√(1 + (p/πD)²)
Turns            N = L_pipe / pitch = {coil['N_turns']:.2f}
L_wire           = {coil['L_wire_m']*100:.2f} cm
A_wire           = {coil['A_wire_m2']*1e6:.4f} mm²
R_coil           = {R_c:.5f} Ω
Power            = {P_act:.4f} W
Current          = {I_act:.4f} A
            </div>
            """, unsafe_allow_html=True)

            st.markdown("#### 💨 Gas (inlet conditions)")
            rho0 = gas_density(params["gas_mat"], params["T_in"])
            A_gas = np.pi * (res["pipe_id_cm"] / 200)**2
            mdot  = rho0 * A_gas * params["v_gas"]
            gp    = GAS_PROPERTIES[params["gas_mat"]]
            st.markdown(f"""
            <div class="eq-block">
Ideal gas  ρ(T) = P·M / (R·T)
ρ_inlet          = {rho0:.4f} kg/m³  @ {params['T_in']-273.15:.1f} °C
Pipe ID          = {res['pipe_id_cm']:.3f} cm
v_inlet          = {params['v_gas']:.3f} m/s
ṁ = ρ·A·v        = {mdot*1000:.5f} g/s
Mass flow             = {mdot*60/rho0} sccm
M (mol mass)     = {gp['M']*1000:.3f} g/mol
cp               = {gp['cp']:.0f} J/(kg·K)
μ (viscosity)    = {gp['mu']:.2e} Pa·s
Pr               = {gp['Pr']:.3f}
            </div>
            """, unsafe_allow_html=True)

        with c_right:
            st.markdown("#### 🔥 Heat Transfer")
            h_final = res["h_conv"][-1]
            Nu_final = res["Nu"][-1]
            st.markdown(f"""
            <div class="eq-block">
NTU-Effectiveness:   ε = 1 − exp(−NTU)
NTU              = h·A_surf / (ṁ·cp)
T_out = T_in + ε·(T_pipe − T_in)
Q_conv = ṁ·cp·(T_out − T_in)

Final state:
  Nu             = {Nu_final:.2f}
  h              = {h_final:.2f} W/(m²·K)
  Re             = {Re_final:.1f}   [{reg_final}]
  T_pipe         = {res['T_pipe'][-1]-273.15:.2f} °C
  T_out          = {res['T_out'][-1]-273.15:.2f} °C
  ΔT_gas         = {dT_final:.3f} K
            </div>
            """, unsafe_allow_html=True)

            st.markdown("#### 🏗 Pipe Geometry & Material")
            pm = PIPE_MATERIALS[params["pipe_mat"]]
            A_wall = np.pi * ((params["pipe_od_cm"]/200)**2 - (res["pipe_id_cm"]/200)**2)
            m_pipe = pm["density"] * A_wall * params["pipe_L_cm"] / 100
            st.markdown(f"""
            <div class="eq-block">
Material:  {params['pipe_mat']}
OD / ID / t      = {params['pipe_od_cm']:.2f} / {res['pipe_id_cm']:.2f} / {params['pipe_t_cm']:.2f} cm
Length           = {params['pipe_L_cm']:.1f} cm
k_pipe           = {pm['k']:.1f} W/(m·K)
cp_pipe          = {pm['cp']:.0f} J/(kg·K)
m_pipe           = {m_pipe*1000:.2f} g
Thermal mass     = {m_pipe*pm['cp']:.2f} J/K
Inner surface    = {np.pi * res['pipe_id_cm']/100 * params['pipe_L_cm']/100 * 1e4:.2f} cm²
            </div>
            """, unsafe_allow_html=True)

            st.markdown("#### 📚 Flow Regime Thresholds")
            st.markdown("""
            <div class="eq-block">
Re = ρ·v·D / μ   (Reynolds Number)

  Re < 2300   →  Laminar     Nu = 3.66
  2300–4000   →  Transition  Gnielinski correlation
  Re > 4000   →  Turbulent   Nu = 0.023·Re⁰·⁸·Pr⁰·⁴
                              (Dittus-Boelter, heating)

Pipe thermal inertia:
  m·cp·dT_pipe/dt = P_elec − Q_conv
            </div>
            """, unsafe_allow_html=True)


main()
