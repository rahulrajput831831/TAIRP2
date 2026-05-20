"""
clustering.py
-------------
Customer Segmentation Project - Clustering Module

Implements K-Means and Agglomerative Hierarchical Clustering,
optimal cluster selection (Elbow + Silhouette), and PCA for visualization.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import warnings
warnings.filterwarnings("ignore")

RANDOM_STATE = 42


# ─────────────────────────────────────────────────────────────────────────────
# OPTIMAL CLUSTER SELECTION
# ─────────────────────────────────────────────────────────────────────────────

def compute_elbow_scores(df_scaled: pd.DataFrame,
                         k_range: range = range(2, 11)) -> dict:
    """
    Compute Within-Cluster Sum of Squares (inertia) for a range of k values.
    Used to plot the Elbow Curve.
    """
    inertias = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        km.fit(df_scaled)
        inertias[k] = km.inertia_
    return inertias


def compute_silhouette_scores(df_scaled: pd.DataFrame,
                               k_range: range = range(2, 11)) -> dict:
    """
    Compute average Silhouette Score for a range of k values.
    Higher is better (range: -1 to +1).
    """
    scores = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(df_scaled)
        scores[k] = silhouette_score(df_scaled, labels)
    return scores


def recommend_k(silhouette_scores: dict) -> int:
    """Return the k with the highest silhouette score."""
    best_k = max(silhouette_scores, key=silhouette_scores.get)
    print(f"[INFO] Recommended k = {best_k} (Silhouette Score: {silhouette_scores[best_k]:.4f})")
    return best_k


# ─────────────────────────────────────────────────────────────────────────────
# K-MEANS CLUSTERING
# ─────────────────────────────────────────────────────────────────────────────

def fit_kmeans(df_scaled: pd.DataFrame, n_clusters: int) -> tuple:
    """
    Fit K-Means and return (model, labels).
    """
    km = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE,
                n_init=10, max_iter=500)
    labels = km.fit_predict(df_scaled)
    sil = silhouette_score(df_scaled, labels)
    dbi = davies_bouldin_score(df_scaled, labels)
    chi = calinski_harabasz_score(df_scaled, labels)
    print(f"[K-Means | k={n_clusters}] Silhouette={sil:.4f} | Davies-Bouldin={dbi:.4f} | Calinski-Harabasz={chi:.1f}")
    return km, labels


# ─────────────────────────────────────────────────────────────────────────────
# HIERARCHICAL CLUSTERING
# ─────────────────────────────────────────────────────────────────────────────

def fit_hierarchical(df_scaled: pd.DataFrame, n_clusters: int,
                     linkage: str = "ward") -> tuple:
    """
    Fit Agglomerative Hierarchical Clustering and return (model, labels).
    """
    hc = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
    labels = hc.fit_predict(df_scaled)
    sil = silhouette_score(df_scaled, labels)
    dbi = davies_bouldin_score(df_scaled, labels)
    print(f"[Hierarchical | k={n_clusters}] Silhouette={sil:.4f} | Davies-Bouldin={dbi:.4f}")
    return hc, labels


# ─────────────────────────────────────────────────────────────────────────────
# DIMENSIONALITY REDUCTION (PCA)
# ─────────────────────────────────────────────────────────────────────────────

def apply_pca(df_scaled: pd.DataFrame, n_components: int = 2) -> tuple:
    """
    Reduce scaled data to n_components using PCA.
    Returns (df_pca, pca_model).
    """
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    components = pca.fit_transform(df_scaled)
    cols = [f"PC{i+1}" for i in range(n_components)]
    df_pca = pd.DataFrame(components, columns=cols, index=df_scaled.index)
    explained = pca.explained_variance_ratio_.sum() * 100
    print(f"[PCA] {n_components} components explain {explained:.1f}% of total variance.")
    return df_pca, pca


# ─────────────────────────────────────────────────────────────────────────────
# CLUSTER PROFILING
# ─────────────────────────────────────────────────────────────────────────────

def profile_clusters(df_original: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """
    Compute per-cluster mean values for all features.
    Returns a DataFrame with cluster summaries.
    """
    df = df_original.copy()
    df["Cluster"] = labels
    profile = df.groupby("Cluster").mean(numeric_only=True).round(2)
    profile["Count"] = df.groupby("Cluster").size()
    profile["Share_%"] = (profile["Count"] / len(df) * 100).round(1)
    return profile


CLUSTER_NAMES_OLD = {
    0: "Premium Customers",
    1: "Budget Buyers",
    2: "Moderate Shoppers",
    3: "High Engagement Users",
}


def assign_cluster_names(labels: np.ndarray,
                         name_map: dict = None) -> np.ndarray:
    """Map integer cluster labels to descriptive names."""
    if name_map is None:
        name_map = CLUSTER_NAMES
    return np.array([name_map.get(lbl, f"Cluster {lbl}") for lbl in labels])

# Data-derived cluster names (based on Income + Spending rank from actual k=4 run)
# Cluster 2 = highest income+spend = Premium
# Cluster 0 = second = Moderate
# Cluster 1 = third = Budget
# Cluster 3 = lowest income = High Engagement (young, digitally active)
CLUSTER_NAMES = {
    2: "Premium Customers",
    0: "Moderate Shoppers",
    1: "Budget Buyers",
    3: "High Engagement Users",
}
