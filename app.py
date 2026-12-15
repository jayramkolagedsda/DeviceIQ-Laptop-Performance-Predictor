"""
DeviceIQ - Laptop & Desktop Performance Intelligence
======================================================
A Streamlit dashboard built on top of the Laptop/Desktop Performance
Prediction Model notebook. Reads the four deployment artifacts the
notebook saves (model_pipeline.pkl, model_meta.pkl, clean_catalog.csv,
ui_choices.json) when present; otherwise falls back to a small
synthetic demo catalog so the UI can still be explored end to end.

Run with:  streamlit run app.py
"""

import json
import io
import os
import subprocess
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

try:
    import joblib
    JOBLIB_AVAILABLE = True
except ImportError:
    JOBLIB_AVAILABLE = False


# ============================================================
# PAGE CONFIG is applied inside `main()` so the module can be
# imported (or inspected) without immediately invoking Streamlit's
# CLI-only entry checks. `main()` still ensures this is the
# first Streamlit call when running the app normally.
# ============================================================

ARTIFACT_DIR = Path(__file__).parent

TIER_COLORS = {
    "Entry":    "#7C8AA0",
    "Mid":      "#4FA3E3",
    "High":     "#8B7CF6",
    "Flagship": "#F2B84B",
}
TIER_ORDER = ["Entry", "Mid", "High", "Flagship"]

IMAGES = {
    "app_bg":     "https://images.unsplash.com/photo-1518770660439-4636190af475?auto=format&fit=crop&w=1920&q=60",
    "sidebar_bg": "https://images.unsplash.com/photo-1550751827-4bd374c3f58b?auto=format&fit=crop&w=900&q=60",
    "overview":   "https://images.unsplash.com/photo-1498049794561-7780e7231661?auto=format&fit=crop&w=1600&q=60",
    "analytics":  "https://images.unsplash.com/photo-1551288049-bebda4e38f71?auto=format&fit=crop&w=1600&q=60",
    "users":      "https://images.unsplash.com/photo-1522071820081-009f0129c71c?auto=format&fit=crop&w=1600&q=60",
    "products":   "https://images.unsplash.com/photo-1496181133206-80ce9b88a853?auto=format&fit=crop&w=1600&q=60",
    "reports":    "https://images.unsplash.com/photo-1554224155-8d04cb21cd6c?auto=format&fit=crop&w=1600&q=60",
}


# ============================================================
# STYLE - fonts, colors, hero banners, cards, tier badges
# ============================================================
def inject_css():
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
    }}
    h1, h2, h3, .hero-title {{
        font-family: 'Space Grotesk', sans-serif !important;
        letter-spacing: -0.02em;
    }}
    .mono {{ font-family: 'JetBrains Mono', monospace; }}

    /* ---------- App background ---------- */
    .stApp {{
        background:
            linear-gradient(180deg, rgba(8,12,24,0.94) 0%, rgba(8,12,24,0.97) 60%, #080C18 100%),
            url('{IMAGES["app_bg"]}');
        background-size: cover;
        background-attachment: fixed;
        background-position: center;
    }}

    /* ---------- Sidebar ---------- */
    [data-testid="stSidebar"] > div:first-child {{
        background:
            linear-gradient(180deg, rgba(10,15,28,0.92) 0%, rgba(10,15,28,0.97) 100%),
            url('{IMAGES["sidebar_bg"]}');
        background-size: cover;
        background-position: center;
        border-right: 1px solid #223047;
    }}
    [data-testid="stSidebar"] * {{ color: #E7ECF6 !important; }}

    section.main > div {{ padding-top: 1rem; }}

    /* ---------- Hero banner ---------- */
    .hero {{
        position: relative;
        border-radius: 18px;
        padding: 2.4rem 2.2rem;
        margin-bottom: 1.6rem;
        overflow: hidden;
        border: 1px solid #223047;
        background-size: cover;
        background-position: center;
    }}
    .hero::before {{
        content: "";
        position: absolute; inset: 0;
        background: linear-gradient(120deg, rgba(8,12,24,0.92) 20%, rgba(8,12,24,0.55) 100%);
    }}
    .hero-eyebrow, .hero-title, .hero-sub {{ position: relative; z-index: 1; }}
    .hero-eyebrow {{
        font-family: 'JetBrains Mono', monospace;
        color: #2DD9C6;
        font-size: 0.82rem;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        margin-bottom: 0.4rem;
    }}
    .hero-title {{
        color: #F4F7FC;
        font-size: 2.1rem;
        font-weight: 700;
        margin: 0 0 0.4rem 0;
    }}
    .hero-sub {{
        color: #B7C2DA;
        font-size: 1rem;
        max-width: 640px;
        margin: 0;
    }}

    /* ---------- Cards ---------- */
    .card {{
        background: rgba(19,27,46,0.72);
        border: 1px solid #223047;
        border-radius: 14px;
        padding: 1.2rem 1.3rem;
        backdrop-filter: blur(6px);
    }}
    .card h4 {{ margin-top: 0; color: #E7ECF6; font-family: 'Space Grotesk', sans-serif; }}
    .card p, .card li {{ color: #B7C2DA; }}

    /* ---------- Metric cards ---------- */
    div[data-testid="stMetric"] {{
        background: rgba(19,27,46,0.72);
        border: 1px solid #223047;
        border-radius: 14px;
        padding: 0.9rem 1rem 0.7rem 1rem;
        backdrop-filter: blur(6px);
    }}
    div[data-testid="stMetricLabel"] {{ color: #93A1BD !important; }}
    div[data-testid="stMetricValue"] {{ color: #F4F7FC !important; font-family: 'Space Grotesk', sans-serif; }}

    /* ---------- Tier badges ---------- */
    .tier-badge {{
        display: inline-block;
        padding: 0.15rem 0.65rem;
        border-radius: 999px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        font-weight: 600;
        color: #0A0F1E;
    }}

    /* ---------- Section divider ---------- */
    .circuit-divider {{
        height: 1px;
        margin: 1.6rem 0;
        background: repeating-linear-gradient(90deg, #223047 0 10px, transparent 10px 16px);
    }}

    /* ---------- Footer ---------- */
    .app-footer {{
        text-align: center;
        color: #6B7A99;
        font-size: 0.85rem;
        padding: 1.6rem 0 0.6rem 0;
    }}

    /* ---------- Buttons ---------- */
    .stButton > button, .stDownloadButton > button {{
        background: linear-gradient(135deg, #2DD9C6, #4FA3E3);
        color: #06111C;
        font-weight: 600;
        border: none;
        border-radius: 10px;
    }}
    .stButton > button:hover, .stDownloadButton > button:hover {{
        filter: brightness(1.08);
        color: #06111C;
    }}

    [data-testid="stAppDeployButton"] {{ display: none; }}
    </style>
    """, unsafe_allow_html=True)


def tier_badge_html(tier: str) -> str:
    color = TIER_COLORS.get(tier, "#7C8AA0")
    return f'<span class="tier-badge" style="background:{color};">{tier.upper()}</span>'


def hero(image_key, eyebrow, title, subtitle):
    st.markdown(f"""
    <div class="hero" style="background-image: url('{IMAGES[image_key]}');">
        <div class="hero-eyebrow">{eyebrow}</div>
        <div class="hero-title">{title}</div>
        <p class="hero-sub">{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# DATA / MODEL LOADING
# ============================================================
NUMERIC_FEATURES = ['Release_Year', 'CPU_Generation', 'CPU_Cores', 'CPU_Threads',
                     'Base_Clock_GHz', 'Boost_Clock_GHz', 'Cache_MB', 'GPU_VRAM_GB',
                     'RAM_GB', 'RAM_Speed_MHz', 'Storage_Size_GB', 'Display_Size_in',
                     'Refresh_Rate_Hz', 'Battery_Wh', 'Battery_Life_hrs', 'Weight_kg',
                     'Bluetooth', 'Webcam_MP', 'Price_USD', 'Resolution_MP']

CATEGORICAL_FEATURES = ['Device_Type', 'Brand', 'Processor_Brand', 'GPU_Brand',
                         'RAM_Type', 'Storage_Type', 'Panel', 'OS', 'Wi-Fi',
                         'Keyboard', 'Build_Material']

FALLBACK_CHOICES = {
    "Device_Type": ["Laptop", "Desktop"],
    "Brand": ["ASUS", "Dell", "HP", "Lenovo", "Apple", "Acer", "MSI", "Samsung"],
    "Processor_Brand": ["Intel", "AMD", "Apple"],
    "GPU_Brand": ["NVIDIA", "AMD", "Intel", "Apple"],
    "RAM_Type": ["DDR4", "DDR5", "LPDDR5"],
    "Storage_Type": ["SATA SSD", "NVMe SSD", "HDD"],
    "Panel": ["IPS", "OLED", "TN", "VA"],
    "OS": ["Windows 11", "macOS", "Linux", "ChromeOS"],
    "Wi-Fi": ["Wi-Fi 5", "Wi-Fi 6", "Wi-Fi 6E", "Wi-Fi 7"],
    "Keyboard": ["Standard", "RGB Backlit", "White Backlit"],
    "Build_Material": ["Plastic", "Aluminum", "Magnesium Alloy", "Carbon Fiber"],
}

USE_CASE_WEIGHTS = {
    'Gaming':       {'Gaming_FPS_1080p': 0.5, 'Productivity_Score': 0.2, 'AI_Score': 0.1, 'Overall_Performance': 0.2},
    'Productivity': {'Gaming_FPS_1080p': 0.1, 'Productivity_Score': 0.5, 'AI_Score': 0.2, 'Overall_Performance': 0.2},
    'AI/ML':        {'Gaming_FPS_1080p': 0.1, 'Productivity_Score': 0.2, 'AI_Score': 0.5, 'Overall_Performance': 0.2},
    'Everyday':     {'Gaming_FPS_1080p': 0.15, 'Productivity_Score': 0.35, 'AI_Score': 0.15, 'Overall_Performance': 0.35},
}


@st.cache_data(show_spinner=False)
def generate_demo_catalog(n=320, seed=42):
    """Synthetic stand-in catalog, used only when clean_catalog.csv isn't
    found next to this app, so the dashboard is fully explorable on its own."""
    rng = np.random.default_rng(seed)
    device_type = rng.choice(FALLBACK_CHOICES["Device_Type"], n, p=[0.7, 0.3])
    brand = rng.choice(FALLBACK_CHOICES["Brand"], n)
    gpu_brand = rng.choice(FALLBACK_CHOICES["GPU_Brand"], n, p=[0.45, 0.25, 0.25, 0.05])
    release_year = rng.integers(2021, 2027, n)
    cpu_cores = rng.integers(4, 24, n)
    ram_gb = rng.choice([8, 16, 32, 64], n, p=[0.25, 0.4, 0.25, 0.1])
    gpu_vram = rng.choice([0, 4, 6, 8, 12, 16], n)
    price = np.clip(rng.normal(1400, 650, n), 350, 4500).round(0)
    battery_life = np.clip(rng.normal(8, 2.5, n), 2, 16).round(1)

    overall_perf = np.clip(
        0.35 * (cpu_cores / 24) + 0.35 * (ram_gb / 64) + 0.3 * (gpu_vram / 16)
        + rng.normal(0, 0.05, n), 0, 1) * 100
    gaming_fps = np.clip(overall_perf * (0.6 + 0.4 * (gpu_vram > 0)) + rng.normal(0, 8, n), 15, 240)
    productivity = np.clip(0.5 * overall_perf + 0.5 * (ram_gb / 64) * 100 + rng.normal(0, 6, n), 10, 100)
    ai_score = np.clip(0.6 * overall_perf + 0.4 * (gpu_vram / 16) * 100 + rng.normal(0, 6, n), 5, 100)

    tier_bins = pd.qcut(overall_perf, 4, labels=TIER_ORDER)

    df = pd.DataFrame({
        "Device_Type": device_type, "Brand": brand, "GPU_Brand": gpu_brand,
        "Processor_Brand": rng.choice(FALLBACK_CHOICES["Processor_Brand"], n),
        "RAM_Type": rng.choice(FALLBACK_CHOICES["RAM_Type"], n),
        "Storage_Type": rng.choice(FALLBACK_CHOICES["Storage_Type"], n),
        "Panel": rng.choice(FALLBACK_CHOICES["Panel"], n),
        "OS": rng.choice(FALLBACK_CHOICES["OS"], n),
        "Wi-Fi": rng.choice(FALLBACK_CHOICES["Wi-Fi"], n),
        "Keyboard": rng.choice(FALLBACK_CHOICES["Keyboard"], n),
        "Build_Material": rng.choice(FALLBACK_CHOICES["Build_Material"], n),
        "Release_Year": release_year, "CPU_Cores": cpu_cores,
        "RAM_GB": ram_gb, "GPU_VRAM_GB": gpu_vram,
        "Price_USD": price, "Battery_Life_hrs": battery_life,
        "Overall_Performance": overall_perf.round(1),
        "Gaming_FPS_1080p": gaming_fps.round(0),
        "Productivity_Score": productivity.round(1),
        "AI_Score": ai_score.round(1),
        "Performance_Class": tier_bins.astype(str),
    })
    return df


@st.cache_resource(show_spinner=False)
def load_artifacts():
    """Load the notebook's saved model + metadata + catalog if they're
    sitting next to this app; otherwise run in demo mode."""
    model, meta, choices = None, None, None
    catalog_path = ARTIFACT_DIR / "clean_catalog.csv"
    model_path = ARTIFACT_DIR / "model_pipeline.pkl"
    meta_path = ARTIFACT_DIR / "model_meta.pkl"
    choices_path = ARTIFACT_DIR / "ui_choices.json"

    demo_mode = True
    catalog = None

    if catalog_path.exists():
        catalog = pd.read_csv(catalog_path)
        demo_mode = False
    else:
        catalog = generate_demo_catalog()

    if JOBLIB_AVAILABLE and model_path.exists() and meta_path.exists():
        try:
            model = joblib.load(model_path)
            meta = joblib.load(meta_path)
            demo_mode = False
        except Exception:
            model, meta = None, None

    if choices_path.exists():
        with open(choices_path) as f:
            choices = json.load(f)
    else:
        choices = FALLBACK_CHOICES

    return catalog, model, meta, choices, demo_mode


def recommend_devices(catalog, budget_usd, use_case="Everyday", device_type=None,
                       min_battery_hrs=0, top_n=5, min_ram_gb=None, min_storage_gb=None,
                       processor_brand=None, gpu_brand=None, ram_type=None, brand=None,
                       min_cpu_generation=None):
    """Rank the catalog for a shopper. Budget/use-case drive the ranking;
    RAM, storage, processor brand, GPU brand, RAM type, brand, and CPU
    generation ("series") are hard filters -- the same basic checkboxes
    most people actually shop laptops by."""
    weights = USE_CASE_WEIGHTS[use_case]
    weight_cols = list(weights.keys())
    if not set(weight_cols).issubset(catalog.columns):
        return pd.DataFrame()

    candidates = catalog[catalog["Price_USD"] <= budget_usd].copy()
    if device_type and device_type != "Any":
        candidates = candidates[candidates["Device_Type"] == device_type]
    if "Battery_Life_hrs" in candidates.columns:
        candidates = candidates[candidates["Battery_Life_hrs"] >= min_battery_hrs]
    if min_ram_gb and "RAM_GB" in candidates.columns:
        candidates = candidates[candidates["RAM_GB"] >= min_ram_gb]
    if min_storage_gb and "Storage_Size_GB" in candidates.columns:
        candidates = candidates[candidates["Storage_Size_GB"] >= min_storage_gb]
    if processor_brand and processor_brand != "Any" and "Processor_Brand" in candidates.columns:
        candidates = candidates[candidates["Processor_Brand"] == processor_brand]
    if gpu_brand and gpu_brand != "Any" and "GPU_Brand" in candidates.columns:
        candidates = candidates[candidates["GPU_Brand"] == gpu_brand]
    if ram_type and ram_type != "Any" and "RAM_Type" in candidates.columns:
        candidates = candidates[candidates["RAM_Type"] == ram_type]
    if brand and brand != "Any" and "Brand" in candidates.columns:
        candidates = candidates[candidates["Brand"] == brand]
    if min_cpu_generation and "CPU_Generation" in candidates.columns:
        candidates = candidates[candidates["CPU_Generation"] >= min_cpu_generation]
    if candidates.empty:
        return candidates

    for col in weight_cols:
        col_min, col_max = catalog[col].min(), catalog[col].max()
        span = (col_max - col_min) or 1
        candidates[col + "_norm"] = (candidates[col] - col_min) / span

    candidates["match_score"] = sum(candidates[c + "_norm"] * w for c, w in weights.items())
    candidates["value_score"] = candidates["Overall_Performance"] / candidates["Price_USD"].replace(0, np.nan)
    value_norm = (candidates["value_score"] - candidates["value_score"].min()) / (
        (candidates["value_score"].max() - candidates["value_score"].min()) or 1)
    candidates["final_score"] = 0.8 * candidates["match_score"] + 0.2 * value_norm

    return candidates.sort_values("final_score", ascending=False).head(top_n)


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
def sidebar_nav():
    st.sidebar.markdown("""
    <div style="text-align:center; padding: 0.4rem 0 1rem 0;">
        <div style="font-family:'Space Grotesk',sans-serif; font-size:1.4rem; font-weight:700; color:#F4F7FC;">
            DeviceIQ
        </div>
        <div class="mono" style="font-size:0.75rem; color:#2DD9C6; letter-spacing:0.08em;">
            PERFORMANCE INTELLIGENCE
        </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.sidebar.radio(
        "Navigate",
        ["Overview", "Analytics", "Users", "Products", "Reports"],
        label_visibility="collapsed",
    )

    st.sidebar.markdown('<div class="circuit-divider"></div>', unsafe_allow_html=True)
    st.sidebar.markdown("##### Global filters")
    return page


# ============================================================
# PAGES
# ============================================================
def page_overview(catalog, demo_mode):
    hero("overview", "SYSTEM STATUS - ONLINE", "Catalog Overview",
         "A live snapshot of every laptop and desktop tracked in the performance model - "
         "pricing, tiers, and where the strongest value sits right now.")

    if demo_mode:
        st.info("Running in **demo mode** with a synthetic catalog - drop `model_pipeline.pkl`, "
                "`model_meta.pkl`, `clean_catalog.csv`, and `ui_choices.json` next to `app.py` "
                "to connect the real trained model and dataset.")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Devices tracked", f"{len(catalog):,}")
    c2.metric("Average price", f"${catalog['Price_USD'].mean():,.0f}")
    c3.metric("Brands", f"{catalog['Brand'].nunique()}")
    if "Overall_Performance" in catalog:
        c4.metric("Average performance", f"{catalog['Overall_Performance'].mean():.1f} / 100")
    else:
        c4.metric("Average performance", "-")
    if "Performance_Class" in catalog:
        flagship_share = (catalog["Performance_Class"] == "Flagship").mean() * 100
        c5.metric("Flagship share", f"{flagship_share:.1f}%")
    else:
        c5.metric("Flagship share", "-")

    st.markdown('<div class="circuit-divider"></div>', unsafe_allow_html=True)

    col_left, col_right = st.columns([1.3, 1])
    with col_left:
        st.markdown("#### Best value picks")
        if {"Overall_Performance", "Price_USD"}.issubset(catalog.columns):
            value_df = catalog.copy()
            value_df["value_score"] = value_df["Overall_Performance"] / value_df["Price_USD"].replace(0, np.nan)
            top_value = value_df.sort_values("value_score", ascending=False).head(6)
            show_cols = [c for c in ["Brand", "Device_Type", "Price_USD", "Overall_Performance",
                                      "Performance_Class"] if c in top_value.columns]
            display_df = top_value[show_cols].rename(columns={
                "Price_USD": "Price ($)", "Overall_Performance": "Performance",
                "Performance_Class": "Tier", "Device_Type": "Type",
            })
            st.dataframe(display_df, hide_index=True)
        else:
            st.write("Performance/price columns not available in this catalog.")

    with col_right:
        st.markdown("#### Tier mix")
        if "Performance_Class" in catalog.columns:
            tier_counts = catalog["Performance_Class"].value_counts().reindex(TIER_ORDER).fillna(0)
            badges = "".join(
                f'<div style="display:flex; justify-content:space-between; align-items:center; '
                f'margin-bottom:0.5rem;">{tier_badge_html(t)}'
                f'<span class="mono" style="color:#E7ECF6;">{int(c)} devices</span></div>'
                for t, c in tier_counts.items()
            )
            st.markdown(f'<div class="card">{badges}</div>', unsafe_allow_html=True)
        else:
            st.write("No tier information available.")


def page_analytics(catalog):
    hero("analytics", "TRENDS & SIGNALS", "Analytics",
         "How pricing and performance have moved across release years, and which brands "
         "dominate each performance tier.")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Price & performance over time")
        if {"Release_Year", "Price_USD"}.issubset(catalog.columns):
            trend_cols = ["Price_USD"]
            agg_dict = {"Price_USD": "mean"}
            if "Overall_Performance" in catalog.columns:
                agg_dict["Overall_Performance"] = "mean"
                trend_cols.append("Overall_Performance")
            trend = catalog.groupby("Release_Year")[trend_cols].mean().sort_index()
            # scale performance onto a comparable axis for a shared line chart
            if "Overall_Performance" in trend.columns:
                trend["Overall_Performance"] = trend["Overall_Performance"] * (
                    trend["Price_USD"].mean() / max(trend["Overall_Performance"].mean(), 1e-6))
                trend = trend.rename(columns={"Price_USD": "Avg price ($)",
                                               "Overall_Performance": "Avg performance (scaled)"})
            st.line_chart(trend)
        else:
            st.write("Release year / price columns not available.")

    with col2:
        st.markdown("#### Devices by tier and brand")
        if {"Brand", "Performance_Class"}.issubset(catalog.columns):
            top_brands = catalog["Brand"].value_counts().head(8).index
            pivot = pd.crosstab(catalog.loc[catalog["Brand"].isin(top_brands), "Brand"],
                                 catalog.loc[catalog["Brand"].isin(top_brands), "Performance_Class"])
            pivot = pivot.reindex(columns=[t for t in TIER_ORDER if t in pivot.columns])
            st.bar_chart(pivot)
        else:
            st.write("Brand / tier columns not available.")

    st.markdown('<div class="circuit-divider"></div>', unsafe_allow_html=True)

    st.markdown("#### Price distribution by tier")
    if {"Performance_Class", "Price_USD"}.issubset(catalog.columns):
        summary = catalog.groupby("Performance_Class")["Price_USD"].agg(["mean", "min", "max", "count"])
        summary = summary.reindex(TIER_ORDER).dropna(how="all")
        summary.columns = ["Avg price ($)", "Min price ($)", "Max price ($)", "Devices"]
        st.dataframe(summary.style.format({
            "Avg price ($)": "${:,.0f}", "Min price ($)": "${:,.0f}", "Max price ($)": "${:,.0f}",
        }))
    else:
        st.write("Tier / price columns not available.")


def _catalog_options(catalog, col, fallback):
    """Unique, sorted values for a column if it exists in the loaded
    catalog, otherwise the hardcoded fallback list."""
    if col in catalog.columns:
        vals = sorted(v for v in catalog[col].dropna().unique().tolist())
        if vals:
            return vals
    return fallback


def page_users(catalog, choices):
    hero("users", "FIND YOUR MATCH", "Users",
         "Tell us what you're shopping for - the basics people actually filter by first - "
         "and the recommendation engine ranks the catalog by fit, not just by spec sheet.")

    left, right = st.columns([1, 1.6])
    with left:
        st.markdown("#### Your profile")
        use_case = st.selectbox("Primary use case", list(USE_CASE_WEIGHTS.keys()))
        budget = st.slider("Budget (USD)", 300, 5000, 1500, step=50)
        device_type = st.selectbox("Device type", ["Any"] + FALLBACK_CHOICES["Device_Type"])
        min_battery = st.slider("Minimum battery life (hrs)", 0, 16, 6)
        top_n = st.slider("How many matches?", 3, 10, 5)

        st.markdown('<div class="circuit-divider"></div>', unsafe_allow_html=True)
        st.markdown("#### The basics - what shoppers filter on first")

        ram_options = _catalog_options(catalog, "RAM_GB", [4, 8, 16, 32, 64, 128])
        min_ram = st.select_slider("Minimum RAM (GB)", options=ram_options, value=ram_options[0])

        storage_options = _catalog_options(catalog, "Storage_Size_GB", [128, 256, 512, 1024, 2048])
        min_storage = st.select_slider("Minimum storage (GB)", options=storage_options, value=storage_options[0])

        processor_brand = st.selectbox(
            "Processor brand", ["Any"] + choices.get("Processor_Brand", FALLBACK_CHOICES["Processor_Brand"]))
        ram_type = st.selectbox(
            "RAM type", ["Any"] + choices.get("RAM_Type", FALLBACK_CHOICES["RAM_Type"]))
        gpu_brand_pref = st.selectbox(
            "GPU brand", ["Any"] + choices.get("GPU_Brand", FALLBACK_CHOICES["GPU_Brand"]))
        brand_pref = st.selectbox(
            "Brand", ["Any"] + choices.get("Brand", FALLBACK_CHOICES["Brand"]))

        min_series = None
        if "CPU_Generation" in catalog.columns:
            gen_min = int(catalog["CPU_Generation"].min())
            gen_max = int(catalog["CPU_Generation"].max())
            if gen_max > gen_min:
                min_series = st.slider("Minimum processor series / generation", gen_min, gen_max, gen_min)

        run = st.button("Find matches")

        st.markdown('<div class="circuit-divider"></div>', unsafe_allow_html=True)
        st.markdown("#### Who shops for what")
        persona_text = {
            "Gaming": "Gamers weight raw FPS heavily - GPU VRAM and boost clock dominate their match score.",
            "Productivity": "Productivity shoppers prize sustained multi-core performance and RAM headroom over peak FPS.",
            "AI/ML": "AI/ML users chase VRAM and throughput - the engine leans hard on the AI score and GPU tier.",
            "Everyday": "Everyday users care most about balanced performance per dollar and all-day battery life.",
        }
        st.markdown(f'<div class="card"><p>{persona_text[use_case]}</p></div>', unsafe_allow_html=True)

    with right:
        st.markdown("#### Top matches")
        results = recommend_devices(
            catalog, budget, use_case,
            None if device_type == "Any" else device_type,
            min_battery, top_n,
            min_ram_gb=min_ram, min_storage_gb=min_storage,
            processor_brand=processor_brand, gpu_brand=gpu_brand_pref,
            ram_type=ram_type, brand=brand_pref, min_cpu_generation=min_series,
        )

        if results is None or results.empty:
            st.warning("No devices match those filters - try raising the budget, lowering the RAM/storage "
                       "minimums, or setting a preference back to \"Any\".")
        else:
            # Columns the engine computed just for ranking -- not part of
            # the original CSV, so they're kept out of the "full details" view.
            helper_cols = {c for c in results.columns if c.endswith("_norm")} | \
                {"match_score", "value_score", "final_score"}
            spec_cols = [c for c in results.columns if c not in helper_cols]

            for _, row in results.iterrows():
                tier = row.get("Performance_Class", "Mid")
                st.markdown(f"""
                <div class="card" style="margin-bottom:0.5rem;">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <h4 style="margin:0;">{row.get('Brand','-')} {row.get('Device_Type','')}</h4>
                        {tier_badge_html(tier)}
                    </div>
                    <p class="mono" style="margin:0.3rem 0 0 0;">
                        ${row.get('Price_USD', 0):,.0f} &nbsp;|&nbsp;
                        Performance {row.get('Overall_Performance', 0):.0f}/100 &nbsp;|&nbsp;
                        Match score {row.get('final_score', 0):.2f}
                    </p>
                </div>
                """, unsafe_allow_html=True)

                with st.expander(f"Full specs - {row.get('Brand','-')} "
                                  f"{row.get('Device_Type','')} (${row.get('Price_USD', 0):,.0f})"):
                    spec_table = (
                        row[spec_cols]
                        .rename(lambda c: c.replace("_", " "))
                        .astype(str)
                        .to_frame(name="Value")
                    )
                    spec_table.index.name = "Spec"
                    st.dataframe(spec_table)

            st.caption(f"{len(results)} device(s) matched out of {len(catalog):,} in the catalog "
                       f"for a **{use_case}** shopper under **${budget:,}**. "
                       "Expand \"Full specs\" on any match to see every field from the catalog CSV.")


def page_products(catalog, model, meta, choices):
    hero("products", "SPEC TO TIER", "Products",
         "Enter a spec sheet and predict which performance tier it lands in, or browse how "
         "the current catalog is distributed across brands.")

    tab_predict, tab_browse = st.tabs(["Predict a tier", "Browse catalog"])

    with tab_predict:
        if model is None or meta is None:
            st.info("No trained model found next to this app - showing a lightweight heuristic "
                     "instead of the real classifier. Add `model_pipeline.pkl` + `model_meta.pkl` "
                     "for real predictions.")

        with st.form("spec_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                device_type = st.selectbox("Device type", choices.get("Device_Type", FALLBACK_CHOICES["Device_Type"]))
                brand = st.selectbox("Brand", choices.get("Brand", FALLBACK_CHOICES["Brand"]))
                cpu_cores = st.slider("CPU cores", 2, 32, 12)
                cpu_threads = st.slider("CPU threads", 2, 64, 16)
                ram_gb = st.select_slider("RAM (GB)", [4, 8, 16, 32, 64, 128], value=32)
                storage_gb = st.select_slider("Storage (GB)", [128, 256, 512, 1024, 2048], value=1024)
            with c2:
                gpu_brand = st.selectbox("GPU brand", choices.get("GPU_Brand", FALLBACK_CHOICES["GPU_Brand"]))
                gpu_vram = st.select_slider("GPU VRAM (GB)", [0, 2, 4, 6, 8, 12, 16, 24], value=8)
                base_clock = st.slider("Base clock (GHz)", 1.0, 4.0, 2.5)
                boost_clock = st.slider("Boost clock (GHz)", 1.5, 6.0, 5.0)
                cache_mb = st.slider("Cache (MB)", 2, 64, 24)
                ram_speed = st.select_slider("RAM speed (MHz)", [2400, 3200, 4800, 5600, 6400], value=6400)
            with c3:
                price = st.number_input("Price (USD)", 200, 8000, 1999, step=50)
                display_size = st.slider("Display size (in)", 11.0, 32.0, 16.0)
                refresh_rate = st.select_slider("Refresh rate (Hz)", [60, 90, 120, 144, 165, 240], value=165)
                battery_wh = st.slider("Battery (Wh)", 20, 100, 80)
                battery_life = st.slider("Battery life (hrs)", 1.0, 20.0, 9.0)
                weight = st.slider("Weight (kg)", 0.8, 4.5, 1.9)

            submitted = st.form_submit_button("Predict performance tier")

        if submitted:
            if model is not None and meta is not None:
                spec = pd.DataFrame([{
                    "Release_Year": datetime.now().year, "CPU_Generation": 14,
                    "CPU_Cores": cpu_cores, "CPU_Threads": cpu_threads,
                    "Base_Clock_GHz": base_clock, "Boost_Clock_GHz": boost_clock,
                    "Cache_MB": cache_mb, "GPU_VRAM_GB": gpu_vram, "RAM_GB": ram_gb,
                    "RAM_Speed_MHz": ram_speed, "Storage_Size_GB": storage_gb,
                    "Display_Size_in": display_size, "Refresh_Rate_Hz": refresh_rate,
                    "Battery_Wh": battery_wh, "Battery_Life_hrs": battery_life,
                    "Weight_kg": weight, "Bluetooth": 5.3, "Webcam_MP": 1080,
                    "Price_USD": float(price), "Resolution_MP": 3.6864,
                    "Device_Type": device_type, "Brand": brand, "Processor_Brand": "Intel",
                    "GPU_Brand": gpu_brand, "RAM_Type": "DDR5", "Storage_Type": "NVMe SSD",
                    "Panel": "OLED", "OS": "Windows 11", "Wi-Fi": "Wi-Fi 6E",
                    "Keyboard": "RGB Backlit", "Build_Material": "Aluminum",
                }])[meta["feature_cols"]]
                raw_pred = model.predict(spec)[0]
                tier = meta["label_encoder"].inverse_transform([raw_pred])[0] if meta["encoded_labels"] else raw_pred
                source = f"Model: **{meta.get('model_name', 'trained classifier')}**"
            else:
                score = (0.35 * (cpu_cores / 24) + 0.35 * (ram_gb / 64) + 0.3 * (gpu_vram / 16)) * 100
                tier = pd.cut([score], bins=[-1, 30, 55, 78, 101], labels=TIER_ORDER)[0]
                source = "Heuristic estimate (demo mode - not the trained model)"

            st.markdown(f"""
            <div class="card" style="text-align:center; padding:1.6rem;">
                <p style="margin:0; color:#93A1BD;">Predicted performance tier</p>
                <div style="margin:0.5rem 0;">{tier_badge_html(str(tier))}</div>
                <p class="mono" style="margin:0; color:#6B7A99; font-size:0.8rem;">{source}</p>
            </div>
            """, unsafe_allow_html=True)

    with tab_browse:
        st.markdown("#### Devices per brand")
        brand_counts = catalog["Brand"].value_counts()
        st.bar_chart(brand_counts)

        st.markdown("#### Catalog sample")
        filt_type = st.multiselect("Filter by device type", sorted(catalog["Device_Type"].unique()),
                                    default=list(sorted(catalog["Device_Type"].unique())))
        show_df = catalog[catalog["Device_Type"].isin(filt_type)]
        st.dataframe(show_df.head(50), hide_index=True)


def page_reports(catalog):
    hero("reports", "EXPORT & SHARE", "Reports",
         "Filter the catalog down to what you need and export it - or grab a quick text "
         "summary of the whole dataset.")

    st.markdown("#### Build a filtered export")
    col1, col2, col3 = st.columns(3)
    with col1:
        brands = st.multiselect("Brand", sorted(catalog["Brand"].unique()))
    with col2:
        tiers = st.multiselect("Performance tier",
                                [t for t in TIER_ORDER if t in catalog.get("Performance_Class", pd.Series()).unique()])
    with col3:
        max_price = st.number_input("Max price (USD)", 200, 10000, int(catalog["Price_USD"].max()))

    filtered = catalog.copy()
    if brands:
        filtered = filtered[filtered["Brand"].isin(brands)]
    if tiers and "Performance_Class" in filtered.columns:
        filtered = filtered[filtered["Performance_Class"].isin(tiers)]
    filtered = filtered[filtered["Price_USD"] <= max_price]

    st.write(f"**{len(filtered):,}** devices match this export.")
    st.dataframe(filtered.head(200), hide_index=True)

    csv_buffer = io.StringIO()
    filtered.to_csv(csv_buffer, index=False)
    st.download_button(
        "Download filtered catalog (CSV)",
        data=csv_buffer.getvalue(),
        file_name=f"deviceiq_export_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
        mime="text/csv",
    )

    st.markdown('<div class="circuit-divider"></div>', unsafe_allow_html=True)

    st.markdown("#### Dataset summary report")
    summary_lines = [
        "DEVICEIQ - CATALOG SUMMARY REPORT",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "-" * 40,
        f"Total devices: {len(catalog):,}",
        f"Brands covered: {catalog['Brand'].nunique()}",
        f"Average price: ${catalog['Price_USD'].mean():,.0f}",
        f"Price range: ${catalog['Price_USD'].min():,.0f} - ${catalog['Price_USD'].max():,.0f}",
    ]
    if "Performance_Class" in catalog.columns:
        summary_lines.append("")
        summary_lines.append("Tier distribution:")
        for tier, count in catalog["Performance_Class"].value_counts().reindex(TIER_ORDER).dropna().items():
            summary_lines.append(f"  {tier:<10} {int(count):>5} devices")
    report_text = "\n".join(summary_lines)

    st.code(report_text, language=None)
    st.download_button(
        "Download summary report (TXT)",
        data=report_text,
        file_name=f"deviceiq_summary_{datetime.now().strftime('%Y%m%d')}.txt",
        mime="text/plain",
    )


def footer():
    st.markdown('<div class="circuit-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="app-footer">Designed using Streamlit</div>', unsafe_allow_html=True)


# ============================================================
# MAIN
# ============================================================
def main():
    st.set_page_config(
        page_title="DeviceIQ - Performance Intelligence",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()
    catalog, model, meta, choices, demo_mode = load_artifacts()
    page = sidebar_nav()

    if page == "Overview":
        page_overview(catalog, demo_mode)
    elif page == "Analytics":
        page_analytics(catalog)
    elif page == "Users":
        page_users(catalog, choices)
    elif page == "Products":
        page_products(catalog, model, meta, choices)
    elif page == "Reports":
        page_reports(catalog)

    footer()


if __name__ == "__main__":
    # If the user runs `python app.py`, re-launch via the Streamlit CLI
    # so session state and ScriptRunContext are created correctly.
    if os.environ.get("LAUNCHED_STREAMLIT_WRAPPER") != "1":
        import sys
        env = os.environ.copy()
        env["LAUNCHED_STREAMLIT_WRAPPER"] = "1"
        args = [sys.executable, "-m", "streamlit", "run", __file__] + sys.argv[1:]
        subprocess.Popen(args, env=env)
        sys.exit(0)
    else:
        main()