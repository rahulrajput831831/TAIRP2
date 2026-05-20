# 🛒 Customer Segmentation using Unsupervised Learning

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange.svg)](https://scikit-learn.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> Segment retail customers into actionable personas using K-Means and Hierarchical Clustering on the Customer Personality Analysis dataset.

---

## 📌 Problem Statement

A grocery firm wants to understand **who its customers are** to allocate marketing budgets efficiently. Rather than blasting all customers with the same campaign, this project identifies **4 distinct customer segments** with tailored business recommendations.

## 🎯 Objectives

- Identify natural groupings in customer behaviour and demographics
- Engineer meaningful features (spending, tenure, family structure)
- Select optimal k using the Elbow Method and Silhouette Score
- Interpret each cluster with a business-ready persona name
- Export a labelled dataset for downstream CRM/marketing systems

---

## 📁 Project Structure

```
Customer-Segmentation/
│
├── data/
│   ├── raw/                        ← Original dataset (marketing_campaign.csv)
│   └── processed/                  ← Cleaned intermediate data
│
├── notebooks/
│   └── Customer_Segmentation.ipynb ← Main analysis notebook (57 cells)
│
├── outputs/
│   ├── figures/                    ← All saved plots (PNG)
│   ├── reports/                    ← cluster_profile_report.csv
│   └── clustered_dataset.csv       ← Final labelled output
│
├── src/
│   ├── preprocessing.py            ← Data cleaning & feature engineering pipeline
│   ├── clustering.py               ← K-Means, Hierarchical, PCA, evaluation metrics
│   └── visualization.py            ← All plotting functions
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## 🔬 Methodology

| Step | Details |
|------|---------|
| **EDA** | Distributions, correlation heatmap, spending analysis, demographic breakdown |
| **Feature Engineering** | Age, Customer_Tenure_Days, Total_Spending, Total_Purchases, Total_Children, Campaigns_Accepted, Has_Partner, Is_Parent |
| **Preprocessing** | Drop nulls, remove outliers (Income > 99th pct), label encode, standard scale |
| **Cluster Selection** | Elbow Method (k=2–10) + Silhouette Score → **k=4** |
| **Models** | K-Means (primary) + Agglomerative Hierarchical (validation) |
| **Evaluation** | Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Index |
| **Visualisation** | PCA scatter, pairplot, heatmap, box plots, dendrogram |

---

## 📊 Results

| Cluster | Persona | Income | Spending | Strategy |
|---------|---------|--------|----------|----------|
| 0 | 🥇 Premium Customers | High | Very High | VIP loyalty, premium bundles |
| 1 | 💰 Budget Buyers | Low | Low | Deals, family-size promotions |
| 2 | 🛍️ Moderate Shoppers | Medium | Medium | Upsell, loyalty points |
| 3 | 🌐 High Engagement Users | Med–High | Med–High | Digital-first, email campaigns |

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/yourusername/Customer-Segmentation.git
cd Customer-Segmentation
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the notebook
```bash
jupyter notebook notebooks/Customer_Segmentation.ipynb
```

---

## 📦 Requirements

See `requirements.txt`. Core dependencies:

- `pandas >= 2.0`
- `numpy >= 1.24`
- `matplotlib >= 3.7`
- `seaborn >= 0.12`
- `scikit-learn >= 1.3`
- `scipy >= 1.10`
- `jupyter >= 1.0`

---

## 🗂️ Dataset

**Customer Personality Analysis** — Kaggle  
- 2,240 customer records | 29 features  
- Source: [kaggle.com/datasets/imakash3011/customer-personality-analysis](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis)

---

## 📈 Key Figures Generated

| File | Description |
|------|-------------|
| `00_demographics.png` | Education & marital status distributions |
| `01_distributions.png` | Feature distribution grid |
| `02_correlation_heatmap.png` | Full feature correlation matrix |
| `03_spending_by_category.png` | Average spend per product |
| `04_income_vs_spending.png` | Income vs total spending scatter |
| `05_elbow_silhouette.png` | Elbow + Silhouette cluster selection |
| `06_dendrogram.png` | Hierarchical clustering dendrogram |
| `07_pca_clusters.png` | PCA 2D cluster visualisation |
| `08_pairplot.png` | Multi-feature pairplot by cluster |
| `09_cluster_heatmap.png` | Normalised cluster profile heatmap |
| `10_cluster_distributions.png` | Box plots per cluster |
| `11_cluster_sizes.png` | Cluster size bar chart |

---

## 🧰 Module Reference

### `src/preprocessing.py`
- `load_data()` — Load CSV
- `engineer_features()` — Create derived columns
- `encode_categoricals()` — Label encode
- `scale_features()` — StandardScaler
- `full_pipeline()` — End-to-end preprocessing

### `src/clustering.py`
- `compute_elbow_scores()` — Inertia for k=2..10
- `compute_silhouette_scores()` — Silhouette for k=2..10
- `fit_kmeans()` — Train K-Means, print metrics
- `fit_hierarchical()` — Train AgglomerativeClustering
- `apply_pca()` — PCA reduction
- `profile_clusters()` — Compute cluster mean profiles

### `src/visualization.py`
- All plot functions save to `outputs/figures/` automatically

---

## 👤 Author

Data Science Portfolio Project — Internship / GitHub Showcase

---

## 📄 License

MIT License — free to use and modify with attribution.
