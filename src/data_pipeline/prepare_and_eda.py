"""
Agri Nexa AI — Data Preprocessing & Exploratory Data Analysis (EDA)
====================================================================
Performs strict, leakage-free dataset preparation and generates publication/PPT-ready
visualizations for both Agri Nexa AI core modules:
  1. Crop Health Assessment (1,200 multivariate soil & sensor rows)
  2. Plant Disease Detection (2,400 balanced leaf images across 16 classes)
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("AgriNexaPrepEDA")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = PROJECT_ROOT / "datasets" / "raw"
PROC_DIR = PROJECT_ROOT / "datasets" / "processed"
EDA_DIR = PROJECT_ROOT / "reports" / "eda"

# Clean PPT-ready Matplotlib Styling
sns.set_theme(style="whitegrid", context="talk")
PALETTE = {
    "Healthy": "#2E7D32",
    "Moderate Stress": "#F57C00",
    "High Stress": "#C62828",
}

CROP_HEALTH_FEATURES: List[str] = [
    "soil_moisture",
    "ambient_temperature",
    "soil_temperature",
    "humidity",
    "light_intensity",
    "soil_ph",
    "nitrogen_level",
    "phosphorus_level",
    "potassium_level",
    "chlorophyll_content",
    "electrochemical_signal",
]

RAW_COL_RENAME: Dict[str, str] = {
    "Soil_Moisture": "soil_moisture",
    "Ambient_Temperature": "ambient_temperature",
    "Soil_Temperature": "soil_temperature",
    "Humidity": "humidity",
    "Light_Intensity": "light_intensity",
    "Soil_pH": "soil_ph",
    "Nitrogen_Level": "nitrogen_level",
    "Phosphorus_Level": "phosphorus_level",
    "Potassium_Level": "potassium_level",
    "Chlorophyll_Content": "chlorophyll_content",
    "Electrochemical_Signal": "electrochemical_signal",
    "Plant_Health_Status": "plant_health_status",
}


def prepare_crop_health_data() -> Dict[str, any]:
    """Clean, partition (80/20 stratified), scale without leakage, and plot EDA for Crop Health."""
    raw_csv = RAW_DIR / "crop_health" / "crop_health_data.csv"
    out_dir = PROC_DIR / "crop_health"
    out_dir.mkdir(parents=True, exist_ok=True)
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_csv).rename(columns=RAW_COL_RENAME)
    initial_rows = len(df)
    df = df.dropna().drop_duplicates().reset_index(drop=True)
    logger.info("Crop Health loaded: %d rows (%d valid unique)", initial_rows, len(df))

    # Encode target cleanly
    le = LabelEncoder()
    df["target"] = le.fit_transform(df["plant_health_status"])

    # Leakage-free stratified split BEFORE scaling or baseline computation
    train_df, test_df = train_test_split(
        df, test_size=0.20, random_state=42, stratify=df["target"]
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Fit StandardScaler strictly on train_df
    scaler = StandardScaler()
    scaler.fit(train_df[CROP_HEALTH_FEATURES].values)

    # Persist artifacts
    train_df.to_csv(out_dir / "train.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)
    joblib.dump(le, out_dir / "label_encoder.joblib")
    joblib.dump(scaler, out_dir / "scaler.joblib")

    # Compute healthy reference baseline strictly from training split (no test leakage)
    healthy_train = train_df[train_df["plant_health_status"] == "Healthy"]
    baseline = {
        feat: {
            "healthy_mean": round(float(healthy_train[feat].mean()), 2),
            "healthy_std": round(float(healthy_train[feat].std()), 2),
            "global_min": round(float(train_df[feat].min()), 2),
            "global_max": round(float(train_df[feat].max()), 2),
        }
        for feat in CROP_HEALTH_FEATURES
    }
    with open(out_dir / "healthy_baseline.json", "w") as f:
        json.dump(baseline, f, indent=2)

    # Extract 3 genuine test-set sample profiles for frontend/demo verification
    demo_presets = {}
    for status in ["Healthy", "Moderate Stress", "High Stress"]:
        row = test_df[test_df["plant_health_status"] == status].iloc[0]
        demo_presets[status] = {feat: round(float(row[feat]), 2) for feat in CROP_HEALTH_FEATURES}
    with open(out_dir / "demo_presets.json", "w") as f:
        json.dump(demo_presets, f, indent=2)

    # --- EDA Plots ---
    # 1. Class distribution
    plt.figure(figsize=(8, 5), dpi=300)
    order = ["Healthy", "Moderate Stress", "High Stress"]
    counts = df["plant_health_status"].value_counts().reindex(order)
    bars = plt.bar(counts.index, counts.values, color=[PALETTE[k] for k in order], width=0.55)
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, h + 10, f"{int(h)} ({h/len(df)*100:.1f}%)",
                 ha="center", va="bottom", fontweight="bold", fontsize=11)
    plt.title("Crop Health Dataset — Health Status Distribution (N = 1,200)", fontweight="bold", pad=14)
    plt.ylabel("Sample Count")
    plt.ylim(0, counts.max() * 1.15)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "01_crop_health_class_distribution.png", dpi=300)
    plt.close()

    # 2. Key physiological driver boxplots
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=300)
    key_feats = [
        ("soil_moisture", "Soil Moisture (%)"),
        ("nitrogen_level", "Nitrogen Level (mg/kg)"),
        ("chlorophyll_content", "Chlorophyll Content (mg/m²)"),
        ("soil_ph", "Soil pH"),
    ]
    for ax, (col, label) in zip(axes.flat, key_feats):
        sns.boxplot(
            data=df, x="plant_health_status", y=col, order=order,
            hue="plant_health_status", palette=PALETTE, legend=False, ax=ax
        )
        ax.set_title(label, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(label)
    fig.suptitle("Crop Health Indicators Across Stress Categories", fontweight="bold", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "02_crop_health_key_features_boxplot.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Correlation Heatmap
    plt.figure(figsize=(11, 9), dpi=300)
    corr_df = df[CROP_HEALTH_FEATURES].copy()
    corr_df.columns = [c.replace("_", " ").title() for c in corr_df.columns]
    sns.heatmap(corr_df.corr(), annot=True, fmt=".2f", cmap="YlGnBu", linewidths=0.5, annot_kws={"size": 8})
    plt.title("Feature Correlation Matrix — Crop Health Parameters", fontweight="bold", pad=14)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "03_crop_health_correlation_heatmap.png", dpi=300)
    plt.close()

    logger.info("Crop Health preprocessing & EDA complete: Train=%d, Test=%d", len(train_df), len(test_df))
    return {
        "total_rows": len(df),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "class_distribution": df["plant_health_status"].value_counts().to_dict(),
    }


def prepare_plant_disease_data() -> Dict[str, any]:
    """Create strict zero-leakage stratified 70/15/15 image manifests and EDA visuals."""
    raw_disease_dir = RAW_DIR / "plant_disease"
    out_dir = PROC_DIR / "plant_disease"
    out_dir.mkdir(parents=True, exist_ok=True)
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    categories = sorted([d.name for d in raw_disease_dir.iterdir() if d.is_dir()])
    if not categories:
        raise RuntimeError(f"No plant disease class directories found in {raw_disease_dir}")

    class_indices = {cat: idx for idx, cat in enumerate(categories)}
    with open(out_dir / "class_indices.json", "w") as f:
        json.dump(class_indices, f, indent=2)

    records = []
    for cat in categories:
        cat_dir = raw_disease_dir / cat
        files = sorted([
            p for p in cat_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ])
        for p in files:
            records.append({
                "filepath": str(p.relative_to(PROJECT_ROOT)),
                "category": cat,
                "label_idx": class_indices[cat],
                "condition": "Healthy" if "healthy" in cat.lower() else "Diseased",
            })

    full_df = pd.DataFrame(records)
    logger.info("Plant Disease corpus: %d images across %d classes", len(full_df), len(categories))

    # Strict 70% Train, 15% Val, 15% Test stratified split
    train_df, temp_df = train_test_split(
        full_df, test_size=0.30, random_state=42, stratify=full_df["label_idx"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=42, stratify=temp_df["label_idx"]
    )

    train_df.reset_index(drop=True).to_csv(out_dir / "manifest_train.csv", index=False)
    val_df.reset_index(drop=True).to_csv(out_dir / "manifest_val.csv", index=False)
    test_df.reset_index(drop=True).to_csv(out_dir / "manifest_test.csv", index=False)

    # Verify zero overlap
    train_set = set(train_df["filepath"])
    val_set = set(val_df["filepath"])
    test_set = set(test_df["filepath"])
    assert len(train_set & val_set) == 0
    assert len(train_set & test_set) == 0
    assert len(val_set & test_set) == 0

    # --- EDA Plots ---
    # 4. Class balance bar chart
    plt.figure(figsize=(12, 7), dpi=300)
    cat_counts = full_df.groupby(["category", "condition"]).size().reset_index(name="count")
    cat_counts["pretty"] = cat_counts["category"].str.replace("___", " — ").str.replace("_", " ")
    cat_counts = cat_counts.sort_values("pretty")
    colors = ["#2E7D32" if c == "Healthy" else "#C62828" for c in cat_counts["condition"]]
    plt.barh(cat_counts["pretty"], cat_counts["count"], color=colors)
    plt.title(f"Plant Disease Image Dataset Distribution ({len(full_df):,} Leaf Images, {len(categories)} Classes)", fontweight="bold")
    plt.xlabel("Image Count (Green = Healthy, Red = Diseased)")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "04_plant_disease_class_distribution.png", dpi=300)
    plt.close()

    # 5. 4x4 Sample Grid across 16 classes (from test set only)
    grid_classes = categories[:16]
    fig, axes = plt.subplots(4, 4, figsize=(14, 14), dpi=250)
    for ax, cat in zip(axes.flat, grid_classes):
        sample_row = test_df[test_df["category"] == cat].iloc[0]
        img = Image.open(PROJECT_ROOT / sample_row["filepath"]).convert("RGB")
        ax.imshow(img)
        pretty = cat.replace("___", "\n").replace("_", " ")
        ax.set_title(pretty, fontsize=10, fontweight="bold",
                     color="#1B5E20" if "healthy" in cat.lower() else "#B71C1C")
        ax.axis("off")
    fig.suptitle("Representative Sample Leaves Across All 16 PlantVillage Classes", fontweight="bold", fontsize=16, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(EDA_DIR / "05_plant_disease_sample_grid.png", dpi=250)
    plt.close()

    logger.info(
        "Plant Disease splits saved: Train=%d, Val=%d, Test=%d",
        len(train_df), len(val_df), len(test_df)
    )
    return {
        "total_images": len(full_df),
        "num_classes": len(categories),
        "train_images": len(train_df),
        "val_images": len(val_df),
        "test_images": len(test_df),
    }


def run_all() -> None:
    health_meta = prepare_crop_health_data()
    disease_meta = prepare_plant_disease_data()
    summary = {"crop_health": health_meta, "plant_disease": disease_meta}
    with open(PROC_DIR / "preprocessing_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("=== Data Preparation & EDA Completed Successfully ===")


if __name__ == "__main__":
    run_all()
