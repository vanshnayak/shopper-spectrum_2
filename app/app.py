import streamlit as st
import pandas as pd
import pickle
import os

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛒",
    layout="wide"
)

# -------------------------------------------------
# LOADERS
# -------------------------------------------------
def load_pickle(path):
    return pickle.load(open(path, "rb")) if os.path.exists(path) else None

def load_csv(path):
    return pd.read_csv(path) if os.path.exists(path) else None

# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------
csv_data = load_csv("../data/online_retail.csv")
similarity_df = load_pickle("../models/similarity.pkl")
rfm_data = load_pickle("../models/rfm_data.pkl")
kmeans = load_pickle("../models/kmeans_model.pkl")
scaler = load_pickle("../models/scaler.pkl")

# -------------------------------------------------
# FIX CUSTOMER ID MISMATCH (IMPORTANT)
# -------------------------------------------------
if csv_data is not None:
    csv_data = csv_data.dropna(subset=["CustomerID"])
    csv_data["CustomerID"] = csv_data["CustomerID"].astype(int)

if rfm_data is not None:
    rfm_data.index = rfm_data.index.astype(int)

# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------
st.sidebar.title("🛒 Shopper Spectrum")
module = st.sidebar.radio(
    "Select Module",
    [
        "🏷 Product Recommendation",
        "👥 Customer Segmentation",
        "📂 View Customer Data"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Tech Stack**")
st.sidebar.markdown("- Python")
st.sidebar.markdown("- Machine Learning")
st.sidebar.markdown("- Streamlit")

# -------------------------------------------------
# MAIN HEADER
# -------------------------------------------------
st.title("🛍 Shopper Spectrum")
st.caption("Customer Segmentation & Product Recommendation System")

# =================================================
# PRODUCT RECOMMENDATION
# =================================================
if module == "🏷 Product Recommendation":
    st.header("🔍 Product Recommendation Engine")

    if similarity_df is None or csv_data is None or rfm_data is None:
        st.error("Required data not loaded")
    else:
        # -------- PRODUCT SEARCH --------
        search = st.text_input("Search Product")

        products = similarity_df.columns.tolist()
        if search:
            products = [p for p in products if search.lower() in p.lower()]

        product = st.selectbox("Select Product", products)

        # -------- BUYERS FOR PRODUCT --------
        buyers = (
            csv_data[csv_data["Description"] == product]["CustomerID"]
            .dropna()
            .unique()
        )

        # -------- SEGMENT DISTRIBUTION --------
        segment_counts = (
            rfm_data.loc[rfm_data.index.isin(buyers), "Cluster"]
            .value_counts()
            .to_dict()
        )

        segment_map = {
            0: "High-Value Customer",
            1: "Regular Customer",
            2: "Occasional Customer",
            3: "Low-Value / At-Risk Customer"
        }

        segment_desc = {
            0: "Frequent buyers with high spending.",
            1: "Consistent customers with moderate spending.",
            2: "Customers who purchase occasionally.",
            3: "Low engagement customers with churn risk."
        }

        st.subheader("📊 Customer Segment Distribution")

        cols = st.columns(4)
        for i in range(4):
            cols[i].metric(segment_map[i], segment_counts.get(i, 0))

        # -------- DOMINANT SEGMENT --------
        if segment_counts:
            dominant_cluster = max(segment_counts, key=segment_counts.get)
            st.markdown("---")
            st.subheader("⭐ Dominant Customer Segment")
            st.success(segment_map[dominant_cluster])
            st.info(segment_desc[dominant_cluster])
        else:
            st.warning("No customer data available for this product.")

        # -------- RECOMMENDATIONS --------
        st.markdown("---")
        st.subheader("🧠 Top 5 Similar Products")

        recs = similarity_df[product].sort_values(ascending=False)[1:6]
        for r in recs.index:
            st.write("•", r)

# =================================================
# CUSTOMER SEGMENTATION
# =================================================
elif module == "👥 Customer Segmentation":
    st.header("🎯 Predict Customer Segment")

    col1, col2, col3 = st.columns(3)

    with col1:
        r = st.number_input("Recency (days)", min_value=0)

    with col2:
        f = st.number_input("Frequency", min_value=0)

    with col3:
        m = st.number_input("Monetary Value", min_value=0.0)

    if st.button("Predict Segment"):
        scaled = scaler.transform([[r, f, m]])
        cluster = kmeans.predict(scaled)[0]

        cluster_info = {
            0: ("High-Value Customer", "Frequent & high spending customer"),
            1: ("Regular Customer", "Consistent buying behavior"),
            2: ("Occasional Customer", "Buys sometimes"),
            3: ("Low-Value / At-Risk Customer", "Low engagement")
        }

        label, desc = cluster_info[cluster]
        st.success(label)
        st.info(desc)

# =================================================
# VIEW CUSTOMER DATA
# =================================================
elif module == "📂 View Customer Data":
    st.header("📊 Customer Data Viewer")

    if csv_data is None:
        st.error("CSV data not loaded")
    else:
        st.subheader("📄 Complete Customer Purchase Data")
        st.dataframe(csv_data, use_container_width=True)

        with st.expander("📥 Download CSV"):
            st.download_button(
                "Download Full Data",
                csv_data.to_csv(index=False),
                "customer_data.csv",
                "text/csv"
            )
