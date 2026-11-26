"""Pastel-themed, user-friendly Streamlit app for EDA, Clustering & Random Forest."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from PIL import Image
from sklearn.metrics import confusion_matrix

from ml_pipeline import (
    extract_clip_embedding,
    load_clip_bundle,
    load_image_dataset,
    load_saved_artifacts,
    predict_with_saved_models,
    run_clustering,
    train_random_forest,
)

BASE_DIR = Path(__file__).resolve().parent
PHOTOS_DIR = BASE_DIR / "photos_no_class"
MODEL_DIR = BASE_DIR / "model"
LABELS_CSV = BASE_DIR / "image_labels.csv"
TESTING_CSV = BASE_DIR / "testing_prediction.csv"

PASTEL_PALETTE = [
    "#8CC2F8",  # Pastel Sky
    "#8FDCC8",  # Pastel Mint
    "#B8A9F5",  # Pastel Lavender
    "#F5A9BC",  # Pastel Rose
    "#F8CA93",  # Pastel Peach
    "#A5D8AD",  # Pastel Sage
    "#C8B6FF",  # Soft Lilac
    "#9AD9EA",  # Powder Cyan
    "#F7B7A3",  # Soft Coral
    "#CDE7B0",  # Soft Meadow
]

st.set_page_config(
    page_title="Pastel Image Studio | EDA, Clustering & Random Forest",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded",
)

sns.set_theme(
    style="whitegrid",
    rc={
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "axes.edgecolor": "#E4E8F4",
        "grid.color": "#F0F2FA",
        "grid.linestyle": "--",
        "text.color": "#242D3C",
        "axes.labelcolor": "#475569",
        "xtick.color": "#5B677D",
        "ytick.color": "#5B677D",
        "axes.titlecolor": "#1E293B",
        "axes.titleweight": "semibold",
    },
)


def inject_pastel_css() -> None:
    """Apply soft pastel surfaces, cards, pills, and user-friendly spacing."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #FAF8FC;
            color: #242D3C;
        }
        [data-testid="stSidebar"] {
            background-color: #F4F7FB;
            border-right: 1px solid #E4E8F4;
        }
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1360px;
        }
        /* Pastel Hero Header */
        .pastel-hero {
            background: linear-gradient(135deg, #EEF4FF 0%, #F5F0FF 52%, #ECFDF7 100%);
            border: 1px solid #DCE5F7;
            border-radius: 18px;
            padding: 1.45rem 1.85rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 6px 20px rgba(109, 142, 242, 0.06);
        }
        .pastel-title {
            font-size: 1.8rem;
            font-weight: 700;
            color: #1E293B;
            margin: 0 0 0.3rem 0;
            letter-spacing: -0.02em;
        }
        .pastel-subtitle {
            font-size: 0.96rem;
            color: #526077;
            margin: 0 0 0.9rem 0;
        }
        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .pastel-pill {
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.28rem 0.78rem;
            border-radius: 999px;
            border: 1px solid transparent;
        }
        .pill-sky {
            background-color: #EBF3FE;
            color: #2F5FB3;
            border-color: #CDE0FC;
        }
        .pill-mint {
            background-color: #E7F9F4;
            color: #1B7A62;
            border-color: #BDEEE0;
        }
        .pill-lavender {
            background-color: #F2EEFE;
            color: #5B43B8;
            border-color: #DDD3FC;
        }
        .pill-peach {
            background-color: #FFF4E8;
            color: #A85B1C;
            border-color: #FCE0BE;
        }
        /* Metric Cards */
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E6EAF5;
            border-top: 4px solid #8CC2F8;
            border-radius: 14px;
            padding: 0.9rem 1.05rem;
            box-shadow: 0 3px 12px rgba(36, 45, 60, 0.03);
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.82rem;
            font-weight: 600;
            color: #64748B;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.5rem;
            font-weight: 700;
            color: #1E293B;
        }
        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.45rem;
            background-color: #FFFFFF;
            padding: 0.38rem;
            border-radius: 14px;
            border: 1px solid #E6EAF5;
            box-shadow: 0 2px 10px rgba(36, 45, 60, 0.02);
            margin-bottom: 1.1rem;
        }
        .stTabs [data-baseweb="tab"] {
            height: 2.55rem;
            border-radius: 10px;
            padding: 0 1.15rem;
            font-weight: 600;
            color: #5B677D;
            background-color: transparent;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #EBF3FE 0%, #F2EEFE 100%) !important;
            color: #3655B3 !important;
            border: 1px solid #CFDDFC;
        }
        /* Card Containers */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border-radius: 16px;
            border-color: #E6EAF5 !important;
            box-shadow: 0 3px 14px rgba(36, 45, 60, 0.03);
        }
        [data-testid="stImage"] img {
            border-radius: 12px;
            border: 1px solid #E8ECF6;
        }
        .card-heading {
            font-size: 1.04rem;
            font-weight: 700;
            color: #1E293B;
            margin-bottom: 0.15rem;
        }
        .card-hint {
            font-size: 0.84rem;
            color: #64748B;
            margin-bottom: 0.7rem;
        }
        .result-box {
            background: linear-gradient(135deg, #F3F7FF 0%, #F6F2FF 100%);
            border: 1px solid #DCE5F9;
            border-radius: 14px;
            padding: 1rem 1.2rem;
            margin-top: 0.75rem;
            line-height: 1.75;
        }
        .status-agree {
            display: inline-block;
            background-color: #E6F9F1;
            color: #0F766E;
            border: 1px solid #A7F3D0;
            padding: 0.15rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .status-disagree {
            display: inline-block;
            background-color: #FFF1F2;
            color: #BE123C;
            border: 1px solid #FECDD3;
            padding: 0.15rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_axes(ax: plt.Axes) -> None:
    """Apply clean pastel-friendly spine styling to matplotlib axes."""
    sns.despine(ax=ax, top=True, right=True)
    ax.spines["left"].set_color("#DCE2F0")
    ax.spines["bottom"].set_color("#DCE2F0")


@st.cache_data(show_spinner=False)
def cached_load_dataset(photos_str: str, labels_str: str, testing_str: str) -> pd.DataFrame:
    """Load dataset metadata and CSV outputs once across reruns."""
    return load_image_dataset(
        Path(photos_str),
        labels_csv=Path(labels_str),
        testing_csv=Path(testing_str),
    )


@st.cache_resource(show_spinner=False)
def cached_artifacts(model_str: str):
    """Load saved models and precomputed CLIP features."""
    return load_saved_artifacts(Path(model_str))


@st.cache_resource(show_spinner="Loading local CLIP vision encoder...")
def cached_clip_bundle():
    """Load and cache CLIP model/processor only when predicting an uploaded image."""
    return load_clip_bundle()


def render_image_grid(paths: list[str], captions: list[str], cols_per_row: int = 4) -> None:
    """Display image thumbnails cleanly in a responsive grid."""
    if not paths:
        st.info("No matching images found for the selected filter.")
        return

    for start in range(0, len(paths), cols_per_row):
        cols = st.columns(cols_per_row)
        for col, path, cap in zip(
            cols,
            paths[start : start + cols_per_row],
            captions[start : start + cols_per_row],
        ):
            with col:
                with Image.open(path) as img:
                    st.image(img.convert("RGB"), caption=cap, use_container_width=True)


def main() -> None:
    inject_pastel_css()

    if not PHOTOS_DIR.exists():
        st.error(f"Image folder not found at `{PHOTOS_DIR}`.")
        st.stop()

    df = cached_load_dataset(str(PHOTOS_DIR), str(LABELS_CSV), str(TESTING_CSV))
    if df.empty:
        st.warning("No images found in `photos_no_class`.")
        st.stop()

    artifacts = cached_artifacts(str(MODEL_DIR))
    if artifacts is None:
        st.error(
            "Saved model files were not found in `model/`. "
            "Please run `python imageclustering.py` first."
        )
        st.stop()

    X_clip = artifacts.image_features
    if len(X_clip) != len(df):
        st.warning(
            f"Found {len(df)} images in `photos_no_class`, while `model/image_features.npy` "
            f"has {len(X_clip)} rows. Showing aligned records."
        )
        n_min = min(len(df), len(X_clip))
        df = df.iloc[:n_min].copy()
        X_clip = X_clip[:n_min]

    feature_names = [f"clip_dim_{i}" for i in range(X_clip.shape[1])]

    # =====================================
    # SIDEBAR CONTROLS
    # =====================================
    with st.sidebar:
        st.markdown("### 🎨 Studio Controls")
        st.caption(
            "Explore the saved CLIP + K-Means + Random Forest pipeline or adjust parameters below."
        )

        with st.expander("🧩 Clustering Settings", expanded=True):
            use_saved_clusters = st.checkbox(
                "Use saved K-Means clusters (k=6)",
                value=True,
                help="Uses the exact cluster assignments saved in image_labels.csv / kmeans_model.pkl.",
            )
            cluster_algo = st.selectbox(
                "Algorithm",
                ["KMeans", "Agglomerative"],
                disabled=use_saved_clusters,
            )
            n_clusters = st.slider(
                "Number of Clusters (k)",
                min_value=2,
                max_value=10,
                value=int(artifacts.kmeans.n_clusters),
                disabled=use_saved_clusters,
            )
            use_pca = st.checkbox(
                "Apply PCA before clustering",
                value=False,
                disabled=use_saved_clusters,
            )
            pca_components = st.slider(
                "PCA Components",
                min_value=2,
                max_value=30,
                value=20,
                disabled=(use_saved_clusters or not use_pca),
            )

        with st.expander("🌲 Random Forest Sandbox", expanded=True):
            use_cluster_features = st.checkbox(
                "Include Cluster Features",
                value=True,
                help="Adds K-Means cluster distances and cluster membership to CLIP embeddings when training the interactive Random Forest.",
            )
            n_estimators = st.slider(
                "Number of Trees", min_value=50, max_value=300, value=300, step=50
            )
            max_depth_opt = st.selectbox(
                "Max Tree Depth", options=["None", 5, 10, 15, 20], index=0
            )
            max_depth = None if max_depth_opt == "None" else int(max_depth_opt)
            test_size = st.slider(
                "Test Split Ratio", min_value=0.15, max_value=0.40, value=0.20, step=0.05
            )

        st.divider()
        st.caption("📁 **Workspace Sources**")
        st.caption("• Images: `photos_no_class/`\n• Labels: `image_labels.csv`\n• Testing: `testing_prediction.csv`\n• Models: `model/`")

    # =====================================
    # COMPUTE ACTIVE CLUSTERING & INTERACTIVE RF
    # =====================================
    clustering_res = run_clustering(
        X=X_clip,
        y_true=df["category"].to_numpy(),
        feature_names=feature_names,
        n_clusters=int(artifacts.kmeans.n_clusters) if use_saved_clusters else n_clusters,
        algorithm="KMeans" if use_saved_clusters else cluster_algo,
        use_pca=False if use_saved_clusters else use_pca,
        pca_components=pca_components,
        standardize=False,
    )

    df_work = df.copy()
    if use_saved_clusters and "saved_cluster" in df_work.columns and df_work["saved_cluster"].notna().all():
        df_work["cluster"] = df_work["saved_cluster"].astype(int)
        saved_pca_coords = artifacts.pca.transform(X_clip)
        df_work["pca_1"] = saved_pca_coords[:, 0]
        df_work["pca_2"] = saved_pca_coords[:, 1]
    else:
        df_work["cluster"] = clustering_res.labels
        df_work["pca_1"] = clustering_res.X_2d[:, 0]
        df_work["pca_2"] = clustering_res.X_2d[:, 1]

    rf_sandbox = train_random_forest(
        clustering_res=clustering_res,
        y_categories=df_work["category"].to_numpy(),
        filenames=df_work["filename"].tolist(),
        use_cluster_features=use_cluster_features,
        test_size=test_size,
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_per_class=2,
    )

    # =====================================
    # PASTEL HERO HEADER
    # =====================================
    n_cats = int(df_work["category"].nunique())
    n_clust = int(df_work["cluster"].nunique())
    agree_rate = (
        df_work["agreement_result"].eq("Agreement").mean() * 100
        if "agreement_result" in df_work.columns and df_work["agreement_result"].notna().any()
        else rf_sandbox.accuracy * 100
    )

    st.markdown(
        f"""
        <div class="pastel-hero">
            <div class="pastel-title">Image Analytics &amp; Clustering Studio</div>
            <div class="pastel-subtitle">
                A friendly workspace for Exploratory Data Analysis, CLIP + K-Means Clustering, and Random Forest Image Classification
            </div>
            <div class="badge-row">
                <span class="pastel-pill pill-sky">{len(df_work)} Images in photos_no_class</span>
                <span class="pastel-pill pill-mint">{n_cats} Categories Detected</span>
                <span class="pastel-pill pill-lavender">{n_clust} K-Means Clusters</span>
                <span class="pastel-pill pill-peach">CLIP–RF Agreement: {agree_rate:.1f}%</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_eda, tab_cluster, tab_rf, tab_predict = st.tabs(
        [
            "📊 Overview & EDA",
            "🧩 Clustering Explorer",
            "🌲 Random Forest & Testing",
            "🔎 Predict & Test Image",
        ]
    )

    # =====================================
    # TAB 1: BASIC EDA
    # =====================================
    with tab_eda:
        cat_counts = df_work["category"].value_counts()
        avg_conf = (
            f"{df_work['clip_confidence'].mean():.1f}%"
            if "clip_confidence" in df_work.columns and df_work["clip_confidence"].notna().any()
            else "N/A"
        )

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Total Images", len(df_work))
        m2.metric("Categories", int(cat_counts.shape[0]))
        m3.metric("Avg Resolution", f"{int(df_work['width'].mean())}×{int(df_work['height'].mean())}")
        m4.metric("Avg File Size", f"{df_work['file_size_kb'].mean():.1f} KB")
        m5.metric("Avg CLIP Confidence", avg_conf)

        st.write("")
        col_a, col_b = st.columns([1.1, 1])
        with col_a:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Category Distribution</div>', unsafe_allow_html=True)
                st.markdown('<div class="card-hint">Number of images automatically grouped into each category by CLIP.</div>', unsafe_allow_html=True)
                fig, ax = plt.subplots(figsize=(6.4, 3.8))
                sns.barplot(
                    x=cat_counts.values,
                    y=cat_counts.index,
                    palette=PASTEL_PALETTE[: len(cat_counts)],
                    hue=cat_counts.index,
                    legend=False,
                    ax=ax,
                )
                for idx, val in enumerate(cat_counts.values):
                    ax.text(val + 0.4, idx, str(val), va="center", fontsize=10, color="#334155")
                ax.set_xlim(0, cat_counts.max() * 1.18)
                ax.set_xlabel("Number of Images")
                ax.set_ylabel("")
                style_axes(ax)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        with col_b:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Category Summary Statistics</div>', unsafe_allow_html=True)
                st.markdown('<div class="card-hint">Average dimensions, file size, brightness, and color saturation per category.</div>', unsafe_allow_html=True)
                summary_tbl = (
                    df_work.groupby("category")
                    .agg(
                        Images=("filename", "count"),
                        Width=("width", "mean"),
                        Height=("height", "mean"),
                        Size_KB=("file_size_kb", "mean"),
                        Brightness=("brightness", "mean"),
                        Saturation=("saturation", "mean"),
                    )
                    .round(2)
                    .sort_values("Images", ascending=False)
                )
                st.dataframe(summary_tbl, use_container_width=True, height=280)

        col_c, col_d = st.columns(2)
        with col_c:
            with st.container(border=True):
                st.markdown('<div class="card-heading">File Size Distribution</div>', unsafe_allow_html=True)
                st.markdown('<div class="card-hint">Spread of image storage sizes in kilobytes (KB).</div>', unsafe_allow_html=True)
                fig, ax = plt.subplots(figsize=(6.4, 3.6))
                sns.histplot(
                    df_work["file_size_kb"],
                    bins=15,
                    kde=True,
                    color="#8CC2F8",
                    edgecolor="#FFFFFF",
                    alpha=0.85,
                    ax=ax,
                )
                ax.set_xlabel("File Size (KB)")
                ax.set_ylabel("Count")
                style_axes(ax)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        with col_d:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Brightness vs Contrast</div>', unsafe_allow_html=True)
                st.markdown('<div class="card-hint">Visual tone profile across categories (higher contrast = sharper light/dark range).</div>', unsafe_allow_html=True)
                fig, ax = plt.subplots(figsize=(6.4, 3.6))
                sns.scatterplot(
                    data=df_work,
                    x="brightness",
                    y="contrast",
                    hue="category",
                    palette=PASTEL_PALETTE[:n_cats],
                    s=85,
                    alpha=0.9,
                    edgecolor="#475569",
                    linewidth=0.4,
                    ax=ax,
                )
                ax.set_xlabel("Mean Brightness")
                ax.set_ylabel("Contrast (Std)")
                ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, fontsize=8)
                style_axes(ax)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        col_e, col_f = st.columns(2)
        with col_e:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Mean RGB Channel Intensity</div>', unsafe_allow_html=True)
                st.markdown('<div class="card-hint">Average red, green, and blue levels across each category.</div>', unsafe_allow_html=True)
                fig, ax = plt.subplots(figsize=(6.4, 3.6))
                rgb_means = (
                    df_work.groupby("category")[["mean_r", "mean_g", "mean_b"]]
                    .mean()
                    .reset_index()
                    .melt(id_vars="category", var_name="channel", value_name="intensity")
                )
                sns.barplot(
                    data=rgb_means,
                    x="category",
                    y="intensity",
                    hue="channel",
                    palette={"mean_r": "#F5A9BC", "mean_g": "#8FDCC8", "mean_b": "#8CC2F8"},
                    ax=ax,
                )
                ax.set_xlabel("")
                ax.set_ylabel("Normalized Intensity (0–1)")
                ax.tick_params(axis="x", rotation=18)
                ax.legend(title="Channel", frameon=False, fontsize=8)
                style_axes(ax)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        with col_f:
            with st.container(border=True):
                if "clip_confidence" in df_work.columns and df_work["clip_confidence"].notna().any():
                    st.markdown('<div class="card-heading">CLIP Confidence Score by Category</div>', unsafe_allow_html=True)
                    st.markdown('<div class="card-hint">How confident CLIP was when labeling images in each category.</div>', unsafe_allow_html=True)
                    fig, ax = plt.subplots(figsize=(6.4, 3.6))
                    sns.boxplot(
                        data=df_work.dropna(subset=["clip_confidence"]),
                        x="category",
                        y="clip_confidence",
                        palette=PASTEL_PALETTE[:n_cats],
                        hue="category",
                        legend=False,
                        ax=ax,
                    )
                    ax.set_xlabel("")
                    ax.set_ylabel("CLIP Confidence (%)")
                    ax.tick_params(axis="x", rotation=18)
                else:
                    st.markdown('<div class="card-heading">Aspect Ratio Distribution</div>', unsafe_allow_html=True)
                    st.markdown('<div class="card-hint">Distribution of image width-to-height ratios.</div>', unsafe_allow_html=True)
                    fig, ax = plt.subplots(figsize=(6.4, 3.6))
                    sns.histplot(df_work["aspect_ratio"], bins=15, kde=True, color="#B8A9F5", ax=ax)
                style_axes(ax)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        with st.container(border=True):
            st.markdown('<div class="card-heading">Interactive Image Gallery</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-hint">Filter images by category, cluster, agreement status, or filename.</div>', unsafe_allow_html=True)
            f1, f2, f3, f4 = st.columns([1.1, 1, 1, 1.2])
            with f1:
                sel_cat = st.selectbox("Category", ["All"] + sorted(cat_counts.index.tolist()))
            with f2:
                sel_clu = st.selectbox(
                    "Cluster",
                    ["All"] + [f"Cluster {c}" for c in sorted(df_work["cluster"].unique().tolist())],
                )
            with f3:
                has_agr = "agreement_result" in df_work.columns and df_work["agreement_result"].notna().any()
                sel_agr = st.selectbox(
                    "Model Agreement",
                    ["All", "Agreement", "Disagreement"] if has_agr else ["All"],
                )
            with f4:
                search_q = st.text_input("Search filename", placeholder="e.g., cat, pizza, family")

            gal = df_work.copy()
            if sel_cat != "All":
                gal = gal[gal["category"] == sel_cat]
            if sel_clu != "All":
                cid = int(sel_clu.replace("Cluster ", ""))
                gal = gal[gal["cluster"] == cid]
            if sel_agr != "All" and has_agr:
                gal = gal[gal["agreement_result"] == sel_agr]
            if search_q.strip():
                gal = gal[gal["filename"].str.contains(search_q.strip(), case=False, na=False)]

            g_cols = st.columns([1, 2])
            with g_cols[0]:
                cols_per_row = st.radio("Grid Columns", [3, 4, 5], index=1, horizontal=True)
            with g_cols[1]:
                max_preview = (
                    st.slider("Images to display", 1, min(32, len(gal)), min(8, len(gal)))
                    if len(gal) > 1
                    else len(gal)
                )

            preview = gal.head(max_preview)
            render_image_grid(
                preview["filepath"].tolist(),
                [
                    f"{r.filename} • {r.category} (Cluster {r.cluster})"
                    for r in preview.itertuples()
                ],
                cols_per_row=cols_per_row,
            )

        with st.expander("📋 View Full Image Dataset Table"):
            display_cols = [
                c
                for c in [
                    "filename",
                    "category",
                    "cluster",
                    "clip_confidence",
                    "rf_category",
                    "rf_confidence",
                    "agreement_result",
                    "width",
                    "height",
                    "file_size_kb",
                ]
                if c in df_work.columns
            ]
            st.dataframe(df_work[display_cols], use_container_width=True)

    # =====================================
    # TAB 2: CLUSTERING EXPLORER
    # =====================================
    with tab_cluster:
        mode_label = "Saved K-Means (k=6)" if use_saved_clusters else f"{cluster_algo} (k={clustering_res.n_clusters})"
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Clustering Mode", mode_label)
        c2.metric(
            "Silhouette Score",
            f"{clustering_res.silhouette:.3f}" if clustering_res.silhouette is not None else "N/A",
        )
        c3.metric("Adjusted Rand Index", f"{clustering_res.ari:.3f}")
        c4.metric("Normalized Mutual Info", f"{clustering_res.nmi:.3f}")

        st.write("")
        col_c1, col_c2 = st.columns([1.2, 1])
        with col_c1:
            with st.container(border=True):
                st.markdown('<div class="card-heading">2D PCA Cluster Visualization</div>', unsafe_allow_html=True)
                st.markdown('<div class="card-hint">Each point is an image projected from 512-D CLIP space onto 2 principal components.</div>', unsafe_allow_html=True)
                pca_obj = artifacts.pca if use_saved_clusters else clustering_res.pca_2d_model
                var_ratio = pca_obj.explained_variance_ratio_
                fig, ax = plt.subplots(figsize=(6.8, 4.6))
                sns.scatterplot(
                    data=df_work,
                    x="pca_1",
                    y="pca_2",
                    hue="cluster",
                    style="category",
                    palette=PASTEL_PALETTE[:n_clust],
                    s=100,
                    alpha=0.92,
                    edgecolor="#475569",
                    linewidth=0.5,
                    ax=ax,
                )
                ax.set_xlabel(f"PC1 ({var_ratio[0] * 100:.1f}% variance)")
                ax.set_ylabel(f"PC2 ({var_ratio[1] * 100:.1f}% variance)")
                ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, fontsize=8)
                style_axes(ax)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        with col_c2:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Cluster vs Category Alignment</div>', unsafe_allow_html=True)
                st.markdown('<div class="card-hint">Shows how closely unsupervised clusters match CLIP semantic categories.</div>', unsafe_allow_html=True)
                ct = pd.crosstab(df_work["cluster"], df_work["category"])
                ct.index = [f"Cluster {i}" for i in ct.index]
                fig, ax = plt.subplots(figsize=(6.0, 4.6))
                sns.heatmap(
                    ct,
                    annot=True,
                    fmt="d",
                    cmap="BuPu",
                    linewidths=0.8,
                    linecolor="#FFFFFF",
                    cbar=False,
                    ax=ax,
                )
                ax.set_xlabel("CLIP Category")
                ax.set_ylabel("")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        if not clustering_res.elbow_df.empty:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Optimal Cluster Count Diagnostics (Elbow &amp; Silhouette)</div>', unsafe_allow_html=True)
                st.markdown('<div class="card-hint">Dashed coral line marks the currently active number of clusters.</div>', unsafe_allow_html=True)
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.5))
                ax1.plot(
                    clustering_res.elbow_df["k"],
                    clustering_res.elbow_df["inertia"],
                    marker="o",
                    color="#8CC2F8",
                    markerfacecolor="#4F7DF0",
                    linewidth=2.4,
                )
                ax1.axvline(n_clust, color="#F5A9BC", linestyle="--", linewidth=2)
                ax1.set_title("Elbow Curve (Inertia)")
                ax1.set_xlabel("k")
                ax1.set_ylabel("Inertia")
                style_axes(ax1)

                ax2.plot(
                    clustering_res.elbow_df["k"],
                    clustering_res.elbow_df["silhouette"],
                    marker="s",
                    color="#8FDCC8",
                    markerfacecolor="#249D83",
                    linewidth=2.4,
                )
                ax2.axvline(n_clust, color="#F5A9BC", linestyle="--", linewidth=2)
                ax2.set_title("Silhouette Score vs k")
                ax2.set_xlabel("k")
                ax2.set_ylabel("Silhouette")
                style_axes(ax2)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        with st.container(border=True):
            st.markdown('<div class="card-heading">Inspect Images Inside a Cluster</div>', unsafe_allow_html=True)
            chosen_cluster = st.selectbox(
                "Choose Cluster",
                options=sorted(df_work["cluster"].unique().tolist()),
                format_func=lambda x: f"Cluster {x} ({(df_work['cluster'] == x).sum()} images)",
            )
            cluster_subset = df_work[df_work["cluster"] == chosen_cluster]
            mix = ", ".join(f"{k}: {v}" for k, v in cluster_subset["category"].value_counts().items())
            st.caption(f"Category mix: {mix}")
            render_image_grid(
                cluster_subset.head(12)["filepath"].tolist(),
                [f"{r.filename} • {r.category}" for r in cluster_subset.head(12).itertuples()],
            )

    # =====================================
    # TAB 3: RANDOM FOREST & TESTING
    # =====================================
    with tab_rf:
        sub_saved, sub_sandbox = st.tabs(
            ["Saved Model Evaluation (testing_prediction.csv)", "Interactive Clustering + RF Sandbox"]
        )

        with sub_saved:
            has_testing = (
                "agreement_result" in df_work.columns
                and df_work["agreement_result"].notna().any()
            )
            if not has_testing:
                st.info("Run `python imageclustering_testing.py` to populate `testing_prediction.csv`.")
            else:
                agree_count = int(df_work["agreement_result"].eq("Agreement").sum())
                disagree_count = int(len(df_work) - agree_count)
                agree_pct = agree_count / len(df_work) * 100

                s1, s2, s3, s4 = st.columns(4)
                s1.metric("Tested Images", len(df_work))
                s2.metric("CLIP–RF Agreement", f"{agree_pct:.1f}%")
                s3.metric("Agreements", agree_count)
                s4.metric("Disagreements", disagree_count)

                st.write("")
                col_s1, col_s2 = st.columns(2)
                with col_s1:
                    with st.container(border=True):
                        st.markdown('<div class="card-heading">CLIP vs Random Forest Confusion Matrix</div>', unsafe_allow_html=True)
                        st.markdown('<div class="card-hint">Compares CLIP zero-shot labels against saved Random Forest predictions across all 80 images.</div>', unsafe_allow_html=True)
                        labels_all = list(artifacts.label_encoder.classes_)
                        cm_saved = confusion_matrix(
                            df_work["clip_category"],
                            df_work["rf_category"],
                            labels=labels_all,
                        )
                        fig, ax = plt.subplots(figsize=(6, 4.4))
                        sns.heatmap(
                            cm_saved,
                            annot=True,
                            fmt="d",
                            cmap="PuBu",
                            linewidths=0.8,
                            linecolor="#FFFFFF",
                            xticklabels=labels_all,
                            yticklabels=labels_all,
                            cbar=False,
                            ax=ax,
                        )
                        ax.set_xlabel("Random Forest Prediction")
                        ax.set_ylabel("CLIP Category")
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)

                with col_s2:
                    with st.container(border=True):
                        st.markdown('<div class="card-heading">Confidence Comparison</div>', unsafe_allow_html=True)
                        st.markdown('<div class="card-hint">Random Forest vs CLIP confidence scores colored by Agreement / Disagreement.</div>', unsafe_allow_html=True)
                        fig, ax = plt.subplots(figsize=(6, 4.4))
                        sns.scatterplot(
                            data=df_work,
                            x="test_clip_confidence",
                            y="rf_confidence",
                            hue="agreement_result",
                            palette={"Agreement": "#8FDCC8", "Disagreement": "#F5A9BC"},
                            s=90,
                            edgecolor="#475569",
                            linewidth=0.5,
                            ax=ax,
                        )
                        ax.set_xlabel("CLIP Confidence (%)")
                        ax.set_ylabel("Random Forest Confidence (%)")
                        ax.legend(title="Result", frameon=False)
                        style_axes(ax)
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)

                with st.container(border=True):
                    st.markdown('<div class="card-heading">Browse Saved Predictions &amp; Disagreements</div>', unsafe_allow_html=True)
                    filter_res = st.radio(
                        "Filter results",
                        ["All", "Disagreement", "Agreement"],
                        horizontal=True,
                    )
                    res_df = (
                        df_work
                        if filter_res == "All"
                        else df_work[df_work["agreement_result"] == filter_res]
                    )
                    st.dataframe(
                        res_df[
                            [
                                "filename",
                                "clip_category",
                                "rf_category",
                                "test_clip_confidence",
                                "rf_confidence",
                                "agreement_result",
                            ]
                        ],
                        use_container_width=True,
                    )
                    if filter_res == "Disagreement" and not res_df.empty:
                        st.markdown("**Disagreement Previews**")
                        render_image_grid(
                            res_df.head(8)["filepath"].tolist(),
                            [
                                f"{r.filename} | CLIP: {r.clip_category} vs RF: {r.rf_category}"
                                for r in res_df.head(8).itertuples()
                            ],
                        )

        with sub_sandbox:
            if rf_sandbox.excluded_classes:
                st.info(
                    f"Excluded classes with < 2 images for stratified split: "
                    f"`{', '.join(rf_sandbox.excluded_classes)}`."
                )
            if rf_sandbox.use_cluster_features:
                st.caption(
                    "Cluster-augmented Random Forest active: K-Means cluster distances & one-hot cluster membership are combined with CLIP features."
                )

            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Test Accuracy", f"{rf_sandbox.accuracy * 100:.1f}%")
            r2.metric("Macro F1", f"{rf_sandbox.f1_macro:.3f}")
            r3.metric("Weighted F1", f"{rf_sandbox.f1_weighted:.3f}")
            r4.metric("Train / Test Split", f"{rf_sandbox.n_train} / {rf_sandbox.n_test}")

            st.write("")
            col_r1, col_r2 = st.columns(2)
            with col_r1:
                with st.container(border=True):
                    st.markdown('<div class="card-heading">Hold-Out Confusion Matrix</div>', unsafe_allow_html=True)
                    fig, ax = plt.subplots(figsize=(6, 4.3))
                    sns.heatmap(
                        rf_sandbox.confusion_mat,
                        annot=True,
                        fmt="d",
                        cmap="BuGn",
                        linewidths=0.8,
                        linecolor="#FFFFFF",
                        xticklabels=rf_sandbox.class_names,
                        yticklabels=rf_sandbox.class_names,
                        cbar=False,
                        ax=ax,
                    )
                    ax.set_xlabel("Predicted")
                    ax.set_ylabel("Actual")
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

            with col_r2:
                with st.container(border=True):
                    st.markdown('<div class="card-heading">Top 15 Feature Importances</div>', unsafe_allow_html=True)
                    top_imp = rf_sandbox.feature_importances_df.head(15)
                    fig, ax = plt.subplots(figsize=(6, 4.3))
                    sns.barplot(
                        data=top_imp,
                        x="importance",
                        y="feature",
                        palette="pastel",
                        hue="feature",
                        legend=False,
                        ax=ax,
                    )
                    ax.set_xlabel("Gini Importance")
                    ax.set_ylabel("")
                    style_axes(ax)
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

            with st.container(border=True):
                st.markdown('<div class="card-heading">Classification Report</div>', unsafe_allow_html=True)
                st.dataframe(rf_sandbox.report_df.round(3), use_container_width=True)

    # =====================================
    # TAB 4: PREDICT & TEST ANY IMAGE
    # =====================================
    with tab_predict:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Test Saved Clustering + Random Forest Pipeline</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-hint">Pick an image from your dataset (instant) or upload a new image to classify with CLIP, K-Means, and Random Forest.</div>', unsafe_allow_html=True)
            input_source = st.radio(
                "Source",
                ["Pick from photos_no_class", "Upload a new image"],
                horizontal=True,
                label_visibility="collapsed",
            )

            test_image: Image.Image | None = None
            embedding: np.ndarray | None = None
            image_label = ""
            saved_label: str | None = None

            if input_source == "Pick from photos_no_class":
                options = [f"{r.filename} ({r.category})" for r in df_work.itertuples()]
                idx = st.selectbox(
                    "Choose an image",
                    options=range(len(options)),
                    format_func=lambda i: options[i],
                )
                row = df_work.iloc[idx]
                with Image.open(row["filepath"]) as img:
                    test_image = img.convert("RGB")
                embedding = X_clip[idx]
                image_label = str(row["filename"])
                saved_label = str(row["category"])
            else:
                uploaded = st.file_uploader(
                    "Upload JPG, JPEG, PNG, BMP, or WEBP image",
                    type=["jpg", "jpeg", "png", "bmp", "webp"],
                )
                if uploaded is not None:
                    test_image = Image.open(uploaded).convert("RGB")
                    image_label = uploaded.name
                    clip_bundle = cached_clip_bundle()
                    embedding = extract_clip_embedding(test_image, clip_bundle)

        if test_image is not None and embedding is not None:
            pred = predict_with_saved_models(embedding, artifacts)
            status_cls = "status-agree" if pred["agreement"] == "Agreement" else "status-disagree"

            col_p1, col_p2 = st.columns([1, 1.35])
            with col_p1:
                with st.container(border=True):
                    st.image(test_image, caption=image_label, use_container_width=True)
                    saved_line = (
                        f"<div><strong>Saved Label (CSV):</strong> <code>{saved_label}</code></div>"
                        if saved_label is not None
                        else ""
                    )
                    st.markdown(
                        f"""
                        <div class="result-box">
                            {saved_line}
                            <div><strong>Random Forest Prediction:</strong> <code>{pred['rf_category']}</code> ({pred['rf_confidence']:.1f}%)</div>
                            <div><strong>CLIP Category Match:</strong> <code>{pred['clip_category']}</code> ({pred['clip_confidence']:.1f}%)</div>
                            <div><strong>Assigned K-Means Cluster:</strong> <code>Cluster {pred['cluster_id']}</code></div>
                            <div style="margin-top:0.35rem;"><span class="{status_cls}">{pred['agreement']}</span></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            with col_p2:
                with st.container(border=True):
                    st.markdown('<div class="card-heading">Model Probability Comparison</div>', unsafe_allow_html=True)
                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.3))
                    sns.barplot(
                        data=pred["rf_probabilities"],
                        x="Probability (%)",
                        y="Category",
                        palette=PASTEL_PALETTE[: len(pred["rf_probabilities"])],
                        hue="Category",
                        legend=False,
                        ax=ax1,
                    )
                    ax1.set_title("Random Forest Confidence")
                    ax1.set_xlim(0, 105)
                    ax1.set_ylabel("")
                    style_axes(ax1)

                    sns.barplot(
                        data=pred["clip_similarities"],
                        x="CLIP Similarity (%)",
                        y="Category",
                        palette=PASTEL_PALETTE[: len(pred["clip_similarities"])],
                        hue="Category",
                        legend=False,
                        ax=ax2,
                    )
                    ax2.set_title("CLIP Category Similarity")
                    ax2.set_ylabel("")
                    style_axes(ax2)
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

                with st.container(border=True):
                    st.markdown('<div class="card-heading">Image Location in 2D PCA Cluster Map</div>', unsafe_allow_html=True)
                    saved_pca_coords = artifacts.pca.transform(X_clip)
                    pca_df = pd.DataFrame(
                        {
                            "pc1": saved_pca_coords[:, 0],
                            "pc2": saved_pca_coords[:, 1],
                            "cluster": artifacts.kmeans.predict(X_clip),
                        }
                    )
                    fig, ax = plt.subplots(figsize=(6.4, 3.2))
                    sns.scatterplot(
                        data=pca_df,
                        x="pc1",
                        y="pc2",
                        hue="cluster",
                        palette=PASTEL_PALETTE[: int(artifacts.kmeans.n_clusters)],
                        alpha=0.65,
                        s=60,
                        edgecolor="#FFFFFF",
                        linewidth=0.5,
                        ax=ax,
                    )
                    ax.scatter(
                        pred["pca_coords"][0],
                        pred["pca_coords"][1],
                        marker="*",
                        s=300,
                        color="#F43F5E",
                        edgecolor="#1E293B",
                        zorder=5,
                        label="Tested Image",
                    )
                    ax.set_xlabel("PC1")
                    ax.set_ylabel("PC2")
                    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, fontsize=8)
                    style_axes(ax)
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

            with st.container(border=True):
                st.markdown(
                    f'<div class="card-heading">Images in the Same Cluster (Cluster {pred["cluster_id"]})</div>',
                    unsafe_allow_html=True,
                )
                saved_clusters_arr = artifacts.kmeans.predict(X_clip)
                neighbor_df = df_work[saved_clusters_arr == pred["cluster_id"]].head(4)
                render_image_grid(
                    neighbor_df["filepath"].tolist(),
                    [f"{r.filename} • {r.category}" for r in neighbor_df.itertuples()],
                )


if __name__ == "__main__":
    main()
