import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from shapely.geometry import Point, shape
from sklearn.cluster import DBSCAN
from sklearn.linear_model import LinearRegression

# 1. Page Setup
st.set_page_config(page_title="Migros Strategic Expansion AI", page_icon="🟠", layout="wide")

st.markdown("""
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 1.5rem; }
        div[data-testid="stMetric"] {
            background-color: rgba(249, 115, 22, 0.08);
            border-left: 4px solid #F97316;
            padding: 12px 16px;
            border-radius: 8px;
        }
    </style>
""", unsafe_allow_html=True)

st.markdown("""
    <div style="background: linear-gradient(90deg, #1E293B 0%, #334155 60%, #7C2D12 100%); border-left: 6px solid #F97316; padding: 20px 28px; border-radius: 12px; margin-bottom: 20px;">
        <h1 style="color: #F8FAFC; margin: 0; font-size: 30px;">🟠 Migros Store Expansion & What-If ROI Simulator</h1>
        <p style="color: #CBD5E1; margin: 6px 0 0 0; font-size: 15px;">Swiss Retail Domain Logic (Migros-Denner Group), Population Density, ML Scoring & Clustered White-Space Zones</p>
    </div>
""", unsafe_allow_html=True)

# 2. Load GeoJSON & Store Data with Data Cleaning
@st.cache_data
def load_all_data():
    with open("georef-switzerland-kanton.geojson", "r", encoding="utf-8") as f:
        swiss_geojson = json.load(f)

    with open("swiss_supermarkets.geojson", "r", encoding="utf-8") as f:
        osm_data = json.load(f)

    rows = []
    for feat in osm_data["features"]:
        props = feat.get("properties", {})
        text = f"{props.get('brand', '')} {props.get('name', '')}".lower()
        brand = next((b for b in ["Migros", "Coop", "Denner", "Volg"] if b.lower() in text), None)
        if not brand:
            continue

        geom = feat.get("geometry", {})
        coords = geom.get("coordinates", [])
        if geom.get("type") == "Point" and len(coords) >= 2:
            lon, lat = coords[0], coords[1]
        elif geom.get("type") in ["Polygon", "MultiPolygon"]:
            pt_c = shape(geom).centroid
            lon, lat = pt_c.x, pt_c.y
        else:
            continue

        raw_city = props.get("addr:city")
        postcode = props.get("addr:postcode")
        if raw_city and str(raw_city).strip() not in ["", "None", "nan"]:
            clean_city = str(raw_city).strip()
        elif postcode and str(postcode).strip() not in ["", "None", "nan"]:
            clean_city = f"PLZ {str(postcode).strip()}"
        else:
            clean_city = "Rural / Unspecified"

        rows.append({
            "brand": brand,
            "name": props.get("name") or brand,
            "lat": lat,
            "lon": lon,
            "city": clean_city
        })

    df = pd.DataFrame(rows)

    canton_polygons = [
        (feature["properties"]["kan_name"], shape(feature["geometry"]))
        for feature in swiss_geojson["features"]
    ]

    def find_canton(row):
        pt = Point(row["lon"], row["lat"])
        for c_name, poly in canton_polygons:
            if poly.contains(pt):
                return c_name
        return None

    df["canton_name"] = df.apply(find_canton, axis=1)
    return df, swiss_geojson

df_stores, swiss_geojson = load_all_data()

# Official Swiss Canton Population & Area (km2)
canton_meta = pd.DataFrame([
    ("Zürich", 1605000, 1729), ("Bern", 1063000, 5959), ("Vaud", 845000, 3212),
    ("Aargau", 726000, 1404), ("St. Gallen", 535000, 2026), ("Genève", 524000, 282),
    ("Luzern", 432000, 1493), ("Ticino", 357000, 2812), ("Valais", 365000, 5224),
    ("Fribourg", 341000, 1671), ("Basel-Landschaft", 298000, 518), ("Solothurn", 286000, 790),
    ("Thurgau", 295000, 991), ("Graubünden", 204000, 7105), ("Basel-Stadt", 200000, 37),
    ("Neuchâtel", 178000, 803), ("Schwyz", 167000, 908), ("Zug", 132000, 239),
    ("Schaffhausen", 86000, 298), ("Jura", 74000, 839), ("Appenzell Ausserrhoden", 56000, 243),
    ("Nidwalden", 45000, 276), ("Glarus", 42000, 685), ("Obwalden", 39000, 491),
    ("Uri", 37000, 1077), ("Appenzell Innerrhoden", 16500, 173)
], columns=["canton_name", "population", "area_km2"])

canton_meta["pop_density"] = (canton_meta["population"] / canton_meta["area_km2"]).round(0)

BRAND_COLORS = {
    "Migros": "#F97316",
    "Coop": "#2563EB",
    "Denner": "#FACC15",
    "Volg": "#10B981"
}

# 3. Sidebar Controls
st.sidebar.header("🎛️ Strategy Control Panel", anchor=False)

group_mode = st.sidebar.toggle(
    "🤝 Group View: Migros + Denner",
    value=True,
    help="Denner is owned by Migros Group. Toggle ON to treat Migros+Denner as one group vs. Coop & Volg."
)

selected_canton = st.sidebar.selectbox(
    "📍 Focus Canton:",
    ["All Cantons"] + sorted(canton_meta["canton_name"].tolist())
)

buffer_km = st.sidebar.slider(
    "🚫 Cannibalization Buffer (km):",
    min_value=1.0,
    max_value=8.0,
    value=3.0,
    step=0.5,
    help="Minimum distance from an existing Migros store to avoid cannibalizing own sales."
)

st.sidebar.divider()
st.sidebar.subheader("🚀 What-If ROI Simulator", anchor=False)
new_stores_to_open = st.sidebar.slider(
    "New Migros Stores to Open:",
    min_value=1,
    max_value=10,
    value=5,
    step=1,
    help="Simulate opening new Migros stores in the top-ranked White-Space clusters."
)

show_white_space = st.sidebar.checkbox("🟣 Highlight White-Space Clusters on Map", value=True)
show_raw_data = st.sidebar.checkbox("📋 Show Target Clusters & Format Table", value=True)

df_clean = df_stores.dropna(subset=["canton_name"]).copy()
our_brands = ["Migros", "Denner"] if group_mode else ["Migros"]

# 4. Aggregate Canton Metrics & Density
our_counts = df_clean[df_clean["brand"].isin(our_brands)].groupby("canton_name").size().reset_index(name="our_stores")
comp_counts = df_clean[~df_clean["brand"].isin(our_brands)].groupby("canton_name").size().reset_index(name="comp_stores")

opp_df = canton_meta.merge(our_counts, on="canton_name", how="left").merge(comp_counts, on="canton_name", how="left")
opp_df["our_stores"] = opp_df["our_stores"].fillna(0).astype(int)
opp_df["comp_stores"] = opp_df["comp_stores"].fillna(0).astype(int)

# 5. ML Linear Regression Scoring
X = opp_df[["population", "pop_density"]]
y = opp_df["our_stores"]
reg = LinearRegression().fit(X, y)
opp_df["expected_stores"] = np.maximum(1, reg.predict(X).round(1))
opp_df["store_deficit"] = (opp_df["expected_stores"] - opp_df["our_stores"]).round(1)

deficit_norm = (opp_df["store_deficit"] - opp_df["store_deficit"].min()) / (opp_df["store_deficit"].max() - opp_df["store_deficit"].min() + 1e-5)
comp_ratio = opp_df["comp_stores"] / opp_df["our_stores"].replace(0, 1)
comp_norm = (comp_ratio - comp_ratio.min()) / (comp_ratio.max() - comp_ratio.min() + 1e-5)
opp_df["expansion_score"] = ((0.65 * deficit_norm + 0.35 * comp_norm) * 100).round(1)

# 6. Proximity & Spatial Clustering (DBSCAN 1 km) + Store Format Recommendation
migros_only = df_clean[df_clean["brand"] == "Migros"][["lat", "lon"]].to_numpy()
competitors_df = df_clean[df_clean["brand"].isin(["Coop", "Volg"])].copy()

def min_dist_to_migros(lat, lon):
    R = 6371.0
    lat1, lon1 = np.radians(lat), np.radians(lon)
    lat2, lon2 = np.radians(migros_only[:, 0]), np.radians(migros_only[:, 1])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2)**2
    return float(np.min(2 * R * np.arcsin(np.sqrt(a))))

competitors_df["dist_to_nearest_migros_km"] = competitors_df.apply(
    lambda r: round(min_dist_to_migros(r["lat"], r["lon"]), 2), axis=1
)
raw_ws = competitors_df[competitors_df["dist_to_nearest_migros_km"] >= buffer_km].copy()

if not raw_ws.empty:
    coords_rad = np.radians(raw_ws[["lat", "lon"]].to_numpy())
    db = DBSCAN(eps=1.0 / 6371.0088, min_samples=1, metric="haversine").fit(coords_rad)
    raw_ws["cluster_id"] = db.labels_

    def pick_best_city(cities):
        valid = [c for c in cities if c != "Rural / Unspecified" and not c.startswith("PLZ")]
        if valid:
            return valid[0]
        plz = [c for c in cities if c.startswith("PLZ")]
        return plz[0] if plz else "Rural / Unspecified"

    clustered_ws = raw_ws.groupby("cluster_id", as_index=False).agg(
        canton_name=("canton_name", "first"),
        target_area=("city", pick_best_city),
        competitor_count=("brand", "count"),
        competitor_brands=("brand", lambda s: ", ".join(sorted(s.unique()))),
        dist_to_nearest_migros_km=("dist_to_nearest_migros_km", "min"),
        lat=("lat", "mean"),
        lon=("lon", "mean")
    )
    clustered_ws = clustered_ws.merge(opp_df[["canton_name", "pop_density"]], on="canton_name", how="left")

    # Rule-based Store Format Recommendation
    def recommend_format(row):
        if row["pop_density"] >= 400:
            return "🏙️ Migros City / Daily"
        elif row["pop_density"] >= 150 or row["competitor_count"] >= 2:
            return "🛒 Standard Migros (M / MM)"
        else:
            return "🏔️ Migros Partner / Voi"

    clustered_ws["recommended_format"] = clustered_ws.apply(recommend_format, axis=1)
    clustered_ws = clustered_ws.sort_values(["competitor_count", "dist_to_nearest_migros_km"], ascending=[False, False])
else:
    clustered_ws = pd.DataFrame(columns=[
        "canton_name", "target_area", "competitor_count", "competitor_brands",
        "dist_to_nearest_migros_km", "recommended_format", "lat", "lon"
    ])

if selected_canton != "All Cantons":
    map_stores = df_clean[df_clean["canton_name"] == selected_canton]
    map_ws = clustered_ws[clustered_ws["canton_name"] == selected_canton]
else:
    map_stores = df_clean
    map_ws = clustered_ws
# 7. Executive KPI & What-If ROI Simulator Summary
total_our = opp_df["our_stores"].sum()
total_all = total_our + opp_df["comp_stores"].sum()
current_share = (total_our / max(total_all, 1)) * 100
new_share = ((total_our + new_stores_to_open) / max(total_all + new_stores_to_open, 1)) * 100
share_lift = new_share - current_share

# Estimate ~8,500 residents captured per new store in underserved clusters (scaled by competitor demand)
top_n_clusters = map_ws.head(new_stores_to_open)
est_customers = int(len(top_n_clusters) * 6500 + top_n_clusters["competitor_count"].sum() * 2200) if not top_n_clusters.empty else 0

col1, col2, col3, col4 = st.columns(4)
group_label = "Migros + Denner" if group_mode else "Migros Only"
col1.metric(f"🟠 {group_label}", f"{total_our:,}", f"Current Share: {current_share:.1f}%")
top_ml_canton = opp_df.sort_values("expansion_score", ascending=False).iloc[0]
col2.metric("🤖 #1 ML Score Target", top_ml_canton["canton_name"], f"Score: {top_ml_canton['expansion_score']}/100")
col3.metric(f"🚀 What-If (+{new_stores_to_open} Stores)", f"+{est_customers:,}", "Est. New Customers Reached")
col4.metric("📈 Projected Market Share", f"{new_share:.2f}%", f"+{share_lift:.2f}% Share Lift")

st.divider()
map_theme = "carto-darkmatter" if st.context.theme.type == "dark" else "carto-positron"

# --- ROW 1: ML OPPORTUNITY SCORE MAP & WHITE-SPACE CANNIBALIZATION MAP ---
st.subheader("1. ML Expansion Score & Cannibalization-Free White Space", anchor=False)
r1_left, r1_right = st.columns(2)

with r1_left:
    fig_score_map = px.choropleth_map(
        opp_df,
        geojson=swiss_geojson,
        locations="canton_name",
        featureidkey="properties.kan_name",
        color="expansion_score",
        color_continuous_scale="Oranges",
        map_style=map_theme,
        center={"lat": 46.8182, "lon": 8.2275},
        zoom=6.3,
        hover_name="canton_name",
        hover_data={
            "population": ":,",
            "pop_density": True,
            "our_stores": True,
            "expected_stores": True,
            "store_deficit": True,
            "expansion_score": True
        },
        labels={
            "expansion_score": "ML Score (0-100)",
            "pop_density": "Pop/km²",
            "our_stores": "Actual Stores",
            "expected_stores": "Expected (ML)",
            "store_deficit": "Store Deficit"
        },
        title="ML Expansion Opportunity Score (0–100) by Canton",
        height=400
    )
    fig_score_map.update_layout(margin={"r": 0, "t": 40, "l": 0, "b": 0})
    st.plotly_chart(fig_score_map, use_container_width=True)

with r1_right:
    if selected_canton != "All Cantons" and not map_stores.empty:
        map_center = {"lat": float(map_stores["lat"].mean()), "lon": float(map_stores["lon"].mean())}
        map_zoom = 8.8
    else:
        map_center = {"lat": 46.8182, "lon": 8.2275}
        map_zoom = 6.3

    fig_ws = px.scatter_map(
        map_stores,
        lat="lat",
        lon="lon",
        color="brand",
        color_discrete_map=BRAND_COLORS,
        hover_name="name",
        hover_data={"canton_name": True, "city": True, "lat": False, "lon": False},
        map_style=map_theme,
        center=map_center,
        zoom=map_zoom,
        title=f"Store Footprint & Target Clusters (>{buffer_km} km from Migros)",
        height=400
    )
    fig_ws.update_traces(marker=dict(size=6, opacity=0.7))

    if show_white_space and not map_ws.empty:
        hover_labels = (
            map_ws["target_area"] + " | " + map_ws["recommended_format"] + " (" +
            map_ws["competitor_count"].astype(str) + " Competitors, " +
            map_ws["dist_to_nearest_migros_km"].astype(str) + " km from Migros)"
        )
        fig_ws.add_trace(
            go.Scattermap(
                lat=map_ws["lat"],
                lon=map_ws["lon"],
                mode="markers",
                marker=dict(size=12, color="#C026D3", symbol="circle"),
                name=f"Target Cluster (>{buffer_km}km)",
                text=hover_labels,
                hoverinfo="text"
            )
        )
    fig_ws.update_layout(margin={"r": 0, "t": 40, "l": 0, "b": 0})
    st.plotly_chart(fig_ws, use_container_width=True)

st.divider()

# --- ROW 2: POPULATION DENSITY & ML DEFICIT ANALYSIS ---
st.subheader("2. Population Density & ML Store Deficit Analysis", anchor=False)
r2_left, r2_right = st.columns([1.3, 1])

with r2_left:
    fig_ml = px.scatter(
        opp_df,
        x="expected_stores",
        y="our_stores",
        size="pop_density",
        color="expansion_score",
        color_continuous_scale="Oranges",
        text="canton_name",
        hover_data={"population": ":,", "pop_density": True, "store_deficit": True, "expansion_score": True},
        labels={
            "expected_stores": "ML Predicted Expected Stores",
            "our_stores": "Actual Existing Stores",
            "pop_density": "Pop Density (People/km²)",
            "expansion_score": "ML Score"
        },
        title="Actual vs. ML Expected Stores (Below Diagonal Line = Underserved Deficit)",
        height=390
    )
    max_val = max(opp_df["expected_stores"].max(), opp_df["our_stores"].max())
    fig_ml.add_shape(type="line", x0=0, y0=0, x1=max_val, y1=max_val, line=dict(color="#38BDF8", dash="dash"))
    fig_ml.update_traces(textposition="top center", textfont_size=10)
    fig_ml.update_layout(margin={"r": 10, "t": 45, "l": 10, "b": 10})
    st.plotly_chart(fig_ml, use_container_width=True)

with r2_right:
    ranked_ml = opp_df.sort_values("expansion_score", ascending=False)[
        ["canton_name", "pop_density", "our_stores", "expected_stores", "store_deficit", "expansion_score"]
    ]
    st.dataframe(
        ranked_ml,
        use_container_width=True,
        hide_index=True,
        height=390,
        column_config={
            "canton_name": "Canton",
            "pop_density": st.column_config.NumberColumn("Pop/km²", format="%.0f"),
            "our_stores": st.column_config.NumberColumn("Actual", format="%d"),
            "expected_stores": st.column_config.NumberColumn("ML Expected", format="%.1f"),
            "store_deficit": st.column_config.NumberColumn("Deficit", format="%.1f"),
            "expansion_score": st.column_config.ProgressColumn(
                "ML Score (0-100)",
                format="%.1f",
                min_value=0,
                max_value=100
            ),
        }
    )

# --- ROW 3: DEDUPLICATED WHITE-SPACE TARGET CLUSTERS & FORMAT RECOMMENDATION ---
if show_raw_data:
    st.divider()
    st.subheader(f"🟣 Deduplicated White-Space Targets & Store Format Recommendations (>{buffer_km} km Buffer)", anchor=False)
    ws_table = map_ws[[
        "canton_name", "target_area", "competitor_count", "competitor_brands", "dist_to_nearest_migros_km", "recommended_format"
    ]].rename(columns={
        "canton_name": "Canton",
        "target_area": "Target Area / Town",
        "competitor_count": "Competitor Stores",
        "competitor_brands": "Competitor Brands",
        "dist_to_nearest_migros_km": "Nearest Migros (km)",
        "recommended_format": "Recommended Store Format"
    })
    st.dataframe(ws_table, use_container_width=True, hide_index=True)

# --- ROW 4: EXECUTIVE METHODOLOGY & TECHNICAL ARCHITECTURE BOX ---
st.divider()
with st.expander("🧠 How the Model Works — Technical Architecture & Data Science Methodology", expanded=True):
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(r"""
        **1. Spatial Clustering (DBSCAN)**
        * Competitor stores (`Coop`, `Volg`) outside Migros coverage are grouped using **Haversine-metric DBSCAN ($\epsilon = 1.0\text{ km}$)** to eliminate duplicate town entries and identify true retail demand hubs.
        """)
    with m2:
        st.markdown(r"""
        **2. ML Store Deficit Model (OLS Regression)**
        * Trained a **Linear Regression** model on Canton Population and Population Density ($\text{People/km}^2$) to predict expected store count vs. actual footprint, generating a **0–100 Opportunity Score**.
        """)
    with m3:
        st.markdown(r"""
        **3. Cannibalization Guardrail & ROI**
        * Enforces a dynamic **Haversine Proximity Buffer** (default $3.0\text{ km}$) around existing Migros branches so new openings capture competitor market share without cannibalizing existing sales.
        """)
        st.markdown("---")
st.caption("⚠️ **Disclaimer:** Independent academic & portfolio project built using publicly available OpenStreetMap (Overpass) and BFS data. Not officially affiliated with or endorsed by Migros-Genossenschafts-Bund.")
