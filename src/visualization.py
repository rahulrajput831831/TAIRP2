"""
visualization.py
----------------
Customer Segmentation Project - Visualization Module

All plotting functions used throughout the notebook.
Saves figures to outputs/figures/ automatically.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
import warnings
warnings.filterwarnings("ignore")

# ── Styling ──────────────────────────────────────────────────────────────────
PALETTE     = ["#2C6EAB", "#E07B39", "#3DAA77", "#9B59B6", "#E74C3C", "#F1C40F"]
CLUSTER_PAL = ["#2C6EAB", "#E07B39", "#3DAA77", "#9B59B6"]
FIG_DIR     = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")

sns.set_theme(style="whitegrid", palette=PALETTE)
plt.rcParams.update({
    "figure.dpi": 120,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _save(fig, name: str):
    """Save figure to outputs/figures/ directory."""
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    print(f"[SAVED] {path}")


# ─────────────────────────────────────────────────────────────────────────────
# EDA PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_distributions(df: pd.DataFrame, cols: list, save: bool = True):
    """Grid of KDE + histogram distributions for selected numeric columns."""
    n = len(cols)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, nrows * 4))
    axes = axes.flatten()
    for i, col in enumerate(cols):
        sns.histplot(df[col], kde=True, ax=axes[i], color=PALETTE[i % len(PALETTE)],
                     edgecolor="white", alpha=0.85)
        axes[i].set_title(col, fontsize=13, fontweight="bold")
        axes[i].set_xlabel("")
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle("Feature Distributions", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    if save:
        _save(fig, "01_distributions.png")
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, save: bool = True):
    """Full correlation heatmap."""
    fig, ax = plt.subplots(figsize=(16, 12))
    corr = df.select_dtypes(include=np.number).corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn",
                center=0, linewidths=0.5, linecolor="white",
                annot_kws={"size": 8}, ax=ax)
    ax.set_title("Feature Correlation Matrix", fontsize=16, fontweight="bold", pad=15)
    plt.tight_layout()
    if save:
        _save(fig, "02_correlation_heatmap.png")
    return fig


def plot_spending_by_category(df: pd.DataFrame, save: bool = True):
    """Bar plot comparing average spend per product category."""
    spend_cols = ["MntWines", "MntFruits", "MntMeatProducts",
                  "MntFishProducts", "MntSweetProducts", "MntGoldProds"]
    means = df[spend_cols].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(means.index, means.values, color=PALETTE[:len(means)], edgecolor="white")
    ax.bar_label(bars, fmt="$%.0f", padding=4, fontsize=11)
    ax.set_title("Average Spend per Product Category", fontsize=14, fontweight="bold")
    ax.set_ylabel("Mean Spend ($)")
    ax.set_xticklabels([c.replace("Mnt", "") for c in means.index], rotation=20)
    plt.tight_layout()
    if save:
        _save(fig, "03_spending_by_category.png")
    return fig


def plot_income_vs_spending(df: pd.DataFrame, save: bool = True):
    """Scatter plot: Income vs Total Spending."""
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(df["Income"], df["Total_Spending"], alpha=0.4,
               color=PALETTE[0], edgecolors="white", linewidths=0.3, s=40)
    ax.set_xlabel("Annual Income ($)", fontsize=12)
    ax.set_ylabel("Total Spending ($)", fontsize=12)
    ax.set_title("Income vs. Total Spending", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save:
        _save(fig, "04_income_vs_spending.png")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# CLUSTERING DIAGNOSTICS
# ─────────────────────────────────────────────────────────────────────────────

def plot_elbow_and_silhouette(inertias: dict, silhouette_scores: dict,
                               best_k: int, save: bool = True):
    """Side-by-side Elbow and Silhouette score plots."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ks = list(inertias.keys())

    # Elbow
    ax1.plot(ks, list(inertias.values()), marker="o", color=PALETTE[0],
             linewidth=2.5, markersize=8)
    ax1.axvline(best_k, color="red", linestyle="--", alpha=0.7, label=f"Optimal k={best_k}")
    ax1.set_title("Elbow Method (Inertia)", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Inertia (WCSS)")
    ax1.legend()

    # Silhouette
    sil_vals = list(silhouette_scores.values())
    bars = ax2.bar(ks, sil_vals, color=[PALETTE[0]] * len(ks))
    bars[ks.index(best_k)].set_color("red")
    ax2.set_title("Silhouette Score by k", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Number of Clusters (k)")
    ax2.set_ylabel("Silhouette Score")
    ax2.axhline(silhouette_scores[best_k], color="red", linestyle="--", alpha=0.5)

    fig.suptitle("Optimal Cluster Selection", fontsize=15, fontweight="bold")
    plt.tight_layout()
    if save:
        _save(fig, "05_elbow_silhouette.png")
    return fig


def plot_dendrogram(df_scaled: pd.DataFrame, save: bool = True):
    """Truncated dendrogram for Hierarchical Clustering."""
    sample = df_scaled.sample(200, random_state=42) if len(df_scaled) > 200 else df_scaled
    Z = linkage(sample, method="ward")
    fig, ax = plt.subplots(figsize=(14, 6))
    dendrogram(Z, truncate_mode="level", p=5, ax=ax,
               color_threshold=Z[-4, 2],
               above_threshold_color="grey")
    ax.set_title("Hierarchical Clustering Dendrogram (sample n=200)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Customer Index")
    ax.set_ylabel("Ward Linkage Distance")
    plt.tight_layout()
    if save:
        _save(fig, "06_dendrogram.png")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# CLUSTER VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────

def plot_pca_clusters(df_pca: pd.DataFrame, labels: np.ndarray,
                      cluster_names: dict = None, save: bool = True):
    """2-D PCA scatter coloured by cluster with centroids marked."""
    fig, ax = plt.subplots(figsize=(11, 7))
    unique_labels = np.unique(labels)
    for i, lbl in enumerate(unique_labels):
        mask = labels == lbl
        name = (cluster_names or {}).get(lbl, f"Cluster {lbl}")
        ax.scatter(df_pca.iloc[mask]["PC1"], df_pca.iloc[mask]["PC2"],
                   c=CLUSTER_PAL[i % len(CLUSTER_PAL)], label=name,
                   alpha=0.65, edgecolors="white", linewidths=0.3, s=50)
        cx, cy = df_pca.iloc[mask]["PC1"].mean(), df_pca.iloc[mask]["PC2"].mean()
        ax.scatter(cx, cy, marker="X", s=250, c=CLUSTER_PAL[i % len(CLUSTER_PAL)],
                   edgecolors="black", linewidths=1.5, zorder=5)

    ax.set_title("Customer Clusters (PCA 2-D Projection)", fontsize=15, fontweight="bold")
    ax.set_xlabel("Principal Component 1", fontsize=12)
    ax.set_ylabel("Principal Component 2", fontsize=12)
    ax.legend(title="Segment", fontsize=11)
    plt.tight_layout()
    if save:
        _save(fig, "07_pca_clusters.png")
    return fig


def plot_cluster_pairplot(df: pd.DataFrame, labels: np.ndarray,
                          features: list = None, save: bool = True):
    """Seaborn pairplot for key features coloured by cluster."""
    df_plot = df.copy()
    df_plot["Cluster"] = labels.astype(str)
    if features is None:
        features = ["Income", "Total_Spending", "Age", "Total_Purchases", "Campaigns_Accepted"]
        features = [f for f in features if f in df_plot.columns]
    g = sns.pairplot(df_plot[features + ["Cluster"]], hue="Cluster",
                     palette=CLUSTER_PAL[:len(np.unique(labels))],
                     plot_kws={"alpha": 0.5, "s": 25}, diag_kind="kde",
                     corner=True)
    g.figure.suptitle("Pairplot of Key Features by Cluster",
                       fontsize=14, fontweight="bold", y=1.01)
    if save:
        _save(g.figure, "08_pairplot.png")
    return g.figure


def plot_cluster_profile_heatmap(profile: pd.DataFrame, save: bool = True):
    """Normalised heatmap of cluster mean feature values."""
    profile_norm = (profile - profile.min()) / (profile.max() - profile.min() + 1e-9)
    drop_cols = ["Count", "Share_%"]
    profile_norm = profile_norm.drop(columns=[c for c in drop_cols if c in profile_norm.columns])

    fig, ax = plt.subplots(figsize=(16, max(4, len(profile_norm.index) * 1.2)))
    sns.heatmap(profile_norm.T, annot=True, fmt=".2f", cmap="YlOrRd",
                linewidths=0.5, linecolor="white",
                xticklabels=[f"Cluster {i}" for i in profile_norm.index],
                ax=ax)
    ax.set_title("Cluster Profile Heatmap (Normalised Feature Means)",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Cluster")
    plt.tight_layout()
    if save:
        _save(fig, "09_cluster_heatmap.png")
    return fig


def plot_cluster_distributions(df: pd.DataFrame, labels: np.ndarray,
                                features: list = None, save: bool = True):
    """Box plots comparing feature distributions across clusters."""
    df_plot = df.copy()
    df_plot["Cluster"] = labels.astype(str)
    if features is None:
        features = ["Income", "Total_Spending", "Age", "Total_Purchases"]
        features = [f for f in features if f in df_plot.columns]

    fig, axes = plt.subplots(1, len(features), figsize=(5 * len(features), 6))
    if len(features) == 1:
        axes = [axes]
    for ax, feat in zip(axes, features):
        sns.boxplot(data=df_plot, x="Cluster", y=feat,
                    palette=CLUSTER_PAL[:len(np.unique(labels))], ax=ax,
                    width=0.55, linewidth=1.5)
        ax.set_title(feat, fontsize=12, fontweight="bold")
        ax.set_xlabel("Cluster")
    fig.suptitle("Feature Distribution by Cluster", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save:
        _save(fig, "10_cluster_distributions.png")
    return fig


def plot_cluster_bar_summary(profile: pd.DataFrame, save: bool = True):
    """Bar chart of cluster sizes."""
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar([f"Cluster {i}" for i in profile.index],
                  profile["Count"],
                  color=CLUSTER_PAL[:len(profile)], edgecolor="white")
    ax.bar_label(bars, labels=[f"{v} ({s}%)" for v, s in
                                zip(profile["Count"], profile["Share_%"])],
                 padding=5, fontsize=11)
    ax.set_title("Cluster Size Distribution", fontsize=14, fontweight="bold")
    ax.set_ylabel("Number of Customers")
    ax.set_ylim(0, profile["Count"].max() * 1.2)
    plt.tight_layout()
    if save:
        _save(fig, "11_cluster_sizes.png")
    return fig
