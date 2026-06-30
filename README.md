# 🛒 Smart Cart — Customer Segmentation App

An interactive Streamlit app that segments e-commerce customers into actionable groups using a trained **StandardScaler → PCA → Agglomerative Clustering** pipeline, and predicts which segment a *new* customer belongs to in real time.

---

## ✨ Features

- 🔍 **Predict a Customer's Segment** — enter a customer's income, spending, purchase behavior, and demographics to instantly see which of the 4 segments they fall into, with a side-by-side comparison to the segment average.
- 📊 **Explore Existing Segments** — view segment sizes, average profiles, an interactive 3D PCA cluster plot, and an income-vs-spending scatter plot, all color-coded by segment.
- 🧠 **Smart nearest-centroid prediction** — works around the fact that Agglomerative Clustering can't natively classify new data points.

---

## 🧩 The Segments

| Segment | Profile |
|---|---|
| 🟥 **Budget Households** | Lower income, modest spending, has children at home |
| 🟦 **High Spenders (Low Engagement)** | High income, high spending, low campaign response |
| 🟨 **Value Seekers** | Lower income, modest spending, frequent web visits, has children |
| 🟩 **Premium Loyalists** | High income, high spending, most responsive to campaigns |

*(Rename these anytime in the `CLUSTER_INFO` dictionary at the top of `app.py`.)*

---

## 📁 Project Structure

```
smart_cart_app/
├── app.py                     # Streamlit application
├── model.pkl                  # Trained Agglomerative Clustering model
├── pca.pkl                    # Fitted PCA (3 components)
├── scaler.pkl                 # Fitted StandardScaler
├── smartcart_customers.csv    # Training data (used for cluster centroids/profiles)
├── requirements.txt           # Python dependencies
└── README.md
```

---

## 🚀 Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`).

---

## ☁️ Deploy to Streamlit Community Cloud

1. Push the contents of this folder to a **GitHub repo** (keep all files in the repo root).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in.
3. Click **New app** → select your repo and branch.
4. Set the main file path to `app.py`.
5. Click **Deploy** 🎉

---

## ⚙️ How It Works

```
Raw customer data
      │
      ▼
Feature engineering (age, tenure, total spending, etc.)
      │
      ▼
One-hot encoding (Education, Living Situation)
      │
      ▼
StandardScaler  →  PCA (3 components)  →  Agglomerative Clustering (4 clusters)
```

> **Note:** `AgglomerativeClustering` has no built-in way to classify brand-new data points. To predict a new customer's segment, the app transforms their data through the saved scaler and PCA, then assigns them to the **nearest cluster centroid** in PCA space — the standard workaround for this algorithm.

---

## 🛠️ Tech Stack

`Streamlit` · `scikit-learn` · `pandas` · `numpy` · `plotly` · `joblib`
