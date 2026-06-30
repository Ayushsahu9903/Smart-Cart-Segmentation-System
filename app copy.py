import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title="Smart Cart — Customer Segmentation", page_icon="🛒", layout="wide")

# ----------------------------------------------------------------------------------
# Cluster naming (based on income / spending profile observed during model training)
# ----------------------------------------------------------------------------------
CLUSTER_INFO = {
    0: {"name": "Budget Households", "color": "#EF553B",
        "desc": "Lower income, modest spending, has children at home."},
    1: {"name": "High Spenders (Low Engagement)", "color": "#636EFA",
        "desc": "High income, high spending, but lower response to campaigns."},
    2: {"name": "Value Seekers", "color": "#FECB52",
        "desc": "Lower income, modest spending, frequent web visits, has children."},
    3: {"name": "Premium Loyalists", "color": "#00CC96",
        "desc": "High income, high spending, most responsive to marketing campaigns."},
}

EDUCATION_MAP = {
    "Basic": "Undergraduate", "2n Cycle": "Undergraduate", "Graduation": "Graduate",
    "Master": "Postgraduate", "PhD": "Postgraduate"
}
LIVING_MAP = {
    "Married": "Partner", "Together": "Partner",
    "Single": "Alone", "Divorced": "Alone", "Widow": "Alone", "Absurd": "Alone", "YOLO": "Alone"
}

ENCODED_COLUMNS = [
    'Income', 'Recency', 'NumDealsPurchases', 'NumWebPurchases', 'NumCatalogPurchases',
    'NumStorePurchases', 'NumWebVisitsMonth', 'Complain', 'Response', 'Age',
    'Customer_Tenure_Days', 'Total_Spending', 'Total_Children',
    'Education_Graduate', 'Education_Postgraduate', 'Education_Undergraduate',
    'Living_with_Alone', 'Living_with_Partner'
]


@st.cache_resource
def load_artifacts():
    scaler = joblib.load("scaler.pkl")
    pca = joblib.load("pca.pkl")
    model = joblib.load("model.pkl")
    return scaler, pca, model


@st.cache_data
def load_and_prepare_training_data():
    """Reproduces the exact preprocessing pipeline from the notebook on the
    original training data, so we can compute cluster centroids (needed because
    AgglomerativeClustering has no .predict for unseen points) and cluster stats."""
    data = pd.read_csv("smartcart_customers.csv")
    data["Income"] = data["Income"].fillna(data["Income"].median())
    data["Age"] = 2026 - data["Year_Birth"]
    data["Dt_Customer"] = pd.to_datetime(data["Dt_Customer"], dayfirst=True)
    reference_date = data["Dt_Customer"].max()
    data["Customer_Tenure_Days"] = (reference_date - data["Dt_Customer"]).dt.days
    data["Total_Spending"] = (
        data["MntWines"] + data["MntFruits"] + data["MntMeatProducts"]
        + data["MntFishProducts"] + data["MntSweetProducts"] + data["MntGoldProds"]
    )
    data["Total_Children"] = data["Kidhome"] + data["Teenhome"]
    data["Education"] = data["Education"].replace(EDUCATION_MAP)
    data["Living_with"] = data["Marital_Status"].replace(LIVING_MAP)

    drop_cols = ["ID", "Year_Birth", "Marital_Status", "Kidhome", "Teenhome", "Dt_Customer"]
    spending_cols = ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts",
                      "MntSweetProducts", "MntGoldProds"]
    data_cleaned = data.drop(columns=drop_cols + spending_cols)
    data_cleaned = data_cleaned[(data_cleaned["Age"] < 90)]
    data_cleaned = data_cleaned[(data_cleaned["Income"] < 600_000)]

    ohe = OneHotEncoder()
    cat_cols = ["Education", "Living_with"]
    enc = ohe.fit_transform(data_cleaned[cat_cols])
    enc_df = pd.DataFrame(enc.toarray(), columns=ohe.get_feature_names_out(cat_cols),
                           index=data_cleaned.index)
    data_encoded = pd.concat([data_cleaned.drop(columns=cat_cols), enc_df], axis=1)
    data_encoded = data_encoded[ENCODED_COLUMNS]  # enforce exact column order used at fit time

    return data_cleaned, data_encoded, ohe


@st.cache_data
def compute_cluster_centroids(_scaler, _pca, _model, data_cleaned, data_encoded):
    X_scaled = _scaler.transform(data_encoded)
    X_pca = _pca.transform(X_scaled)
    labels = _model.labels_  # labels assigned during original training fit
    pca_df = pd.DataFrame(X_pca, index=data_encoded.index, columns=["PC1", "PC2", "PC3"])
    pca_df["labels"] = labels
    centroids = pca_df.groupby("labels")[["PC1", "PC2", "PC3"]].mean()

    profile = data_cleaned.copy()
    profile["labels"] = labels
    cluster_summary = profile.groupby("labels").mean(numeric_only=True)
    cluster_counts = profile["labels"].value_counts().sort_index()
    return centroids, cluster_summary, cluster_counts, pca_df


def assign_cluster(new_point_pca, centroids):
    """Nearest-centroid assignment in PCA space (Agglomerative Clustering has
    no native predict method for points outside the training set)."""
    dists = np.linalg.norm(centroids[["PC1", "PC2", "PC3"]].values - new_point_pca, axis=1)
    return int(centroids.index[np.argmin(dists)])


def build_feature_row(inputs: dict) -> pd.DataFrame:
    row = {
        "Income": inputs["income"],
        "Recency": inputs["recency"],
        "NumDealsPurchases": inputs["deals"],
        "NumWebPurchases": inputs["web"],
        "NumCatalogPurchases": inputs["catalog"],
        "NumStorePurchases": inputs["store"],
        "NumWebVisitsMonth": inputs["web_visits"],
        "Complain": inputs["complain"],
        "Response": inputs["response"],
        "Age": inputs["age"],
        "Customer_Tenure_Days": inputs["tenure"],
        "Total_Spending": inputs["total_spending"],
        "Total_Children": inputs["children"],
        "Education_Graduate": 1 if inputs["education"] == "Graduate" else 0,
        "Education_Postgraduate": 1 if inputs["education"] == "Postgraduate" else 0,
        "Education_Undergraduate": 1 if inputs["education"] == "Undergraduate" else 0,
        "Living_with_Alone": 1 if inputs["living_with"] == "Alone" else 0,
        "Living_with_Partner": 1 if inputs["living_with"] == "Partner" else 0,
    }
    return pd.DataFrame([row])[ENCODED_COLUMNS]


# ----------------------------------------------------------------------------------
# Load everything
# ----------------------------------------------------------------------------------
scaler, pca, model = load_artifacts()
data_cleaned, data_encoded, ohe = load_and_prepare_training_data()
centroids, cluster_summary, cluster_counts, pca_df = compute_cluster_centroids(
    scaler, pca, model, data_cleaned, data_encoded
)

# ----------------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------------
st.title("🛒 Smart Cart — Customer Segmentation")
st.caption(
    "Predict which customer segment a shopper belongs to, based on a model trained with "
    "StandardScaler → PCA (3 components) → Agglomerative Clustering (4 clusters)."
)

tab_predict, tab_explore = st.tabs(["🔍 Predict a Customer's Segment", "📊 Explore Existing Segments"])

# ---------------------------- TAB 1: PREDICTION ------------------------------------
with tab_predict:
    st.subheader("Enter customer details")

    col1, col2, col3 = st.columns(3)
    with col1:
        income = st.number_input("Annual Income ($)", min_value=0, max_value=600000, value=52000, step=1000)
        age = st.number_input("Age", min_value=18, max_value=100, value=45)
        education = st.selectbox("Education Level", ["Undergraduate", "Graduate", "Postgraduate"])
        living_with = st.selectbox("Living Situation", ["Alone", "Partner"])
        children = st.number_input("Total Children at Home", min_value=0, max_value=5, value=0)

    with col2:
        total_spending = st.number_input("Total Spending (last period, $)", min_value=0, value=600, step=10)
        recency = st.number_input("Days Since Last Purchase (Recency)", min_value=0, max_value=120, value=30)
        tenure = st.number_input("Customer Tenure (days since enrollment)", min_value=0, max_value=3000, value=400)
        complain = st.selectbox("Has Complained Recently?", ["No", "Yes"])
        response = st.selectbox("Responded to Last Campaign?", ["No", "Yes"])

    with col3:
        deals = st.number_input("Number of Deals Purchases", min_value=0, max_value=20, value=2)
        web = st.number_input("Number of Web Purchases", min_value=0, max_value=30, value=4)
        catalog = st.number_input("Number of Catalog Purchases", min_value=0, max_value=30, value=2)
        store = st.number_input("Number of Store Purchases", min_value=0, max_value=30, value=5)
        web_visits = st.number_input("Web Visits per Month", min_value=0, max_value=20, value=5)

    if st.button("Predict Segment", type="primary", use_container_width=True):
        inputs = dict(
            income=income, age=age, education=education, living_with=living_with,
            children=children, total_spending=total_spending, recency=recency,
            tenure=tenure, complain=1 if complain == "Yes" else 0,
            response=1 if response == "Yes" else 0, deals=deals, web=web,
            catalog=catalog, store=store, web_visits=web_visits,
        )
        feature_row = build_feature_row(inputs)
        X_scaled_new = scaler.transform(feature_row)
        X_pca_new = pca.transform(X_scaled_new)[0]
        cluster_id = assign_cluster(X_pca_new, centroids)
        info = CLUSTER_INFO.get(cluster_id, {"name": f"Cluster {cluster_id}", "color": "#999999", "desc": ""})

        st.markdown("---")
        st.markdown(
            f"""
            <div style="padding:20px;border-radius:12px;background-color:{info['color']}22;
                        border:2px solid {info['color']};">
                <h3 style="margin-top:0;color:{info['color']};">Segment: {info['name']} (Cluster {cluster_id})</h3>
                <p style="font-size:16px;">{info['desc']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### How this customer compares to the segment average")
        compare_cols = ["Income", "Total_Spending", "Recency", "NumWebPurchases",
                        "NumStorePurchases", "NumCatalogPurchases", "Total_Children"]
        seg_avg = cluster_summary.loc[cluster_id, compare_cols]
        compare_df = pd.DataFrame({
            "This Customer": [income, total_spending, recency, web, store, catalog, children],
            f"Segment {cluster_id} Average": seg_avg.values.round(1),
        }, index=compare_cols)
        st.dataframe(compare_df, use_container_width=True)

# ---------------------------- TAB 2: EXPLORE ---------------------------------------
with tab_explore:
    st.subheader("Segment Overview")

    cols = st.columns(4)
    for i, cid in enumerate(sorted(CLUSTER_INFO.keys())):
        info = CLUSTER_INFO[cid]
        with cols[i]:
            st.markdown(
                f"""
                <div style="padding:14px;border-radius:10px;background-color:{info['color']}22;
                            border:1px solid {info['color']};text-align:center;">
                    <h4 style="margin:0;color:{info['color']};">{info['name']}</h4>
                    <p style="font-size:24px;margin:6px 0;font-weight:bold;">{cluster_counts.get(cid, 0)}</p>
                    <p style="font-size:13px;margin:0;">customers</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### Average Profile per Segment")
    display_summary = cluster_summary.copy()
    display_summary.index = [f"{CLUSTER_INFO.get(i, {}).get('name', i)} ({i})" for i in display_summary.index]
    st.dataframe(display_summary.round(1), use_container_width=True)

    st.markdown("### 3D Cluster Visualization (PCA space)")
    plot_df = pca_df.copy()
    plot_df["Segment"] = plot_df["labels"].map(lambda c: CLUSTER_INFO.get(c, {}).get("name", str(c)))
    import plotly.express as px
    fig = px.scatter_3d(
        plot_df, x="PC1", y="PC2", z="PC3", color="Segment",
        color_discrete_map={v["name"]: v["color"] for v in CLUSTER_INFO.values()},
        opacity=0.7,
    )
    fig.update_layout(margin=dict(l=0, r=0, b=0, t=0), height=600)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Income vs. Total Spending")
    scatter_df = data_cleaned.copy()
    scatter_df["labels"] = model.labels_
    scatter_df["Segment"] = scatter_df["labels"].map(lambda c: CLUSTER_INFO.get(c, {}).get("name", str(c)))
    fig2 = px.scatter(
        scatter_df, x="Total_Spending", y="Income", color="Segment",
        color_discrete_map={v["name"]: v["color"] for v in CLUSTER_INFO.values()},
        opacity=0.6,
    )
    st.plotly_chart(fig2, use_container_width=True)

st.markdown("---")
st.caption(
    "Note: Agglomerative Clustering has no native way to classify brand-new data points, "
    "so new customers are assigned to the nearest cluster centroid in PCA space — "
    "the standard workaround for this algorithm."
)
