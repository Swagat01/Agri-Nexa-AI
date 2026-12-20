"""
Agri Nexa AI — Plant Disease Deep Learning Training Pipeline
============================================================
Trains an efficient, high-accuracy MobileNetV2 Transfer Learning classifier
on 2,400 balanced PlantVillage leaf images (16 Healthy & Diseased classes).
Generates PPT-ready learning curves, confusion matrix, per-class F1 chart,
and Grad-CAM explainability sample overlays on the unseen test split.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow.keras import applications, layers, models, optimizers

from src.plant_disease.gradcam import make_gradcam_heatmap, overlay_gradcam
from src.plant_disease.knowledge_base import get_disease_info

np.random.seed(42)
tf.random.set_seed(42)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("PlantDiseaseTrainer")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "datasets" / "processed" / "plant_disease"
MODEL_DIR = PROJECT_ROOT / "models" / "plant_disease"
REPORT_DIR = PROJECT_ROOT / "reports" / "plant_disease"
GRADCAM_DIR = PROJECT_ROOT / "reports" / "gradcam_samples"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

sns.set_theme(style="whitegrid", context="talk")


def build_dataset_from_manifest(
    manifest_path: Path,
    num_classes: int,
    shuffle: bool = False,
    augment: bool = False,
) -> Tuple[tf.data.Dataset, pd.DataFrame]:
    """Stream and preprocess leaf images cleanly from a split CSV manifest."""
    df = pd.read_csv(manifest_path)
    abs_paths = [str(PROJECT_ROOT / p) for p in df["filepath"].tolist()]
    labels = tf.keras.utils.to_categorical(df["label_idx"].values, num_classes=num_classes)

    def _load(path: tf.Tensor, label: tf.Tensor):
        raw = tf.io.read_file(path)
        img = tf.image.decode_image(raw, channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        img = tf.image.resize(img, IMG_SIZE, method=tf.image.ResizeMethod.AREA)
        img = tf.cast(img, tf.float32) / 255.0
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((abs_paths, labels))
    if shuffle:
        ds = ds.shuffle(len(df), seed=42, reshuffle_each_iteration=True)
    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE)

    if augment:
        aug_layer = tf.keras.Sequential(
            [
                layers.RandomFlip("horizontal_and_vertical", seed=42),
                layers.RandomRotation(0.12, seed=42),
                layers.RandomContrast(0.10, seed=42),
            ],
            name="leaf_augmentation",
        )
        ds = ds.map(lambda x, y: (aug_layer(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds, df


def build_mobilenetv2_model(num_classes: int, learning_rate: float = 1e-3) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """Construct lightweight MobileNetV2 Transfer Learning classifier."""
    inputs = layers.Input(shape=(224, 224, 3), name="input_leaf_image")
    # Convert [0, 1] RGB inputs cleanly to MobileNetV2 [-1, 1] range
    rescaled = layers.Rescaling(scale=2.0, offset=-1.0, name="rescale_mobilenet")(inputs)

    base_model = applications.MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3),
        input_tensor=rescaled,
    )
    base_model.trainable = False

    x = base_model.output
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.BatchNormalization(name="bn_head")(x)
    x = layers.Dense(128, activation="relu", kernel_initializer="he_normal", name="dense_head")(x)
    x = layers.Dropout(0.30, name="dropout_head")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="disease_probabilities")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="AgriNexa_MobileNetV2")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def train_and_evaluate() -> Dict[str, Any]:
    """Execute staged MobileNetV2 training, unseen test evaluation, and PPT plotting."""
    logger.info("=== Starting Agri Nexa AI Plant Disease Training Pipeline ===")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

    with open(DATA_DIR / "class_indices.json") as f:
        class_map: Dict[str, int] = json.load(f)
    inv_class_map = {v: k for k, v in class_map.items()}
    num_classes = len(class_map)
    class_names_ordered = [inv_class_map[i] for i in range(num_classes)]

    with open(MODEL_DIR / "class_indices.json", "w") as f:
        json.dump(class_map, f, indent=2)

    train_ds, train_df = build_dataset_from_manifest(DATA_DIR / "manifest_train.csv", num_classes, shuffle=True, augment=True)
    val_ds, val_df = build_dataset_from_manifest(DATA_DIR / "manifest_val.csv", num_classes, shuffle=False, augment=False)
    test_ds, test_df = build_dataset_from_manifest(DATA_DIR / "manifest_test.csv", num_classes, shuffle=False, augment=False)

    logger.info("Split sizes -> Train: %d | Val: %d | Test: %d | Classes: %d",
                len(train_df), len(val_df), len(test_df), num_classes)

    model, base_model = build_mobilenetv2_model(num_classes=num_classes, learning_rate=1e-3)

    callbacks_stage1 = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
    ]

    logger.info("--- Stage 1: Feature Extraction (Frozen MobileNetV2 Backbone, 12 epochs) ---")
    hist1 = model.fit(train_ds, validation_data=val_ds, epochs=12, callbacks=callbacks_stage1, verbose=1)
    stage1_val_loss, stage1_val_acc = model.evaluate(val_ds, verbose=0)
    logger.info("Stage 1 Best Val Acc: %.4f | Val Loss: %.4f", stage1_val_acc, stage1_val_loss)
    stage1_path = MODEL_DIR / "_stage1_best.keras"
    model.save(stage1_path)

    logger.info("--- Stage 2: Gentle Fine-Tuning (Unfreezing Conv layers >= 120, keeping BatchNorm frozen) ---")
    base_model.trainable = True
    for i, layer in enumerate(base_model.layers):
        if i < 120 or isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    model.compile(
        optimizer=optimizers.Adam(learning_rate=5e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks_stage2 = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7),
    ]
    hist2 = model.fit(train_ds, validation_data=val_ds, epochs=5, callbacks=callbacks_stage2, verbose=1)
    stage2_val_loss, stage2_val_acc = model.evaluate(val_ds, verbose=0)
    logger.info("Stage 2 Best Val Acc: %.4f | Val Loss: %.4f", stage2_val_acc, stage2_val_loss)

    # Select best weights cleanly by validation loss
    if stage1_val_loss < stage2_val_loss and stage1_val_acc >= stage2_val_acc:
        logger.info("Retaining Stage 1 checkpoint as best model (lower val_loss).")
        model = tf.keras.models.load_model(stage1_path)
    if stage1_path.exists():
        stage1_path.unlink()

    # Save champion Keras model
    model_path = MODEL_DIR / "best_model.keras"
    model.save(model_path)
    logger.info("Saved MobileNetV2 champion model -> %s", model_path)

    # Unbiased Evaluation on Held-Out Test Split
    logger.info("Evaluating on unseen Test Set (%d images)...", len(test_df))
    y_pred_probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = test_df["label_idx"].values

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    pretty_names = [c.replace("___", " - ").replace("_", " ") for c in class_names_ordered]
    cls_report_dict = classification_report(
        y_true, y_pred, target_names=pretty_names, output_dict=True, zero_division=0
    )
    cls_report_txt = classification_report(
        y_true, y_pred, target_names=pretty_names, digits=4, zero_division=0
    )
    with open(REPORT_DIR / "classification_report.txt", "w") as f:
        f.write("Agri Nexa AI — Plant Disease Detection Report (MobileNetV2 Transfer Learning)\n")
        f.write("=" * 75 + "\n\n")
        f.write(cls_report_txt)

    # Combine stage 1 and stage 2 histories cleanly
    combined_hist = {
        k: hist1.history.get(k, []) + hist2.history.get(k, [])
        for k in ["accuracy", "val_accuracy", "loss", "val_loss"]
    }
    stage1_epochs = len(hist1.history.get("accuracy", []))

    # Plot 1: Learning Curves
    epochs_range = np.arange(1, len(combined_hist["accuracy"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
    ax1.plot(epochs_range, np.array(combined_hist["accuracy"]) * 100, "o-", color="#173D2B", label="Train Accuracy")
    ax1.plot(epochs_range, np.array(combined_hist["val_accuracy"]) * 100, "s-", color="#7D9B79", label="Validation Accuracy")
    ax1.axvline(x=stage1_epochs + 0.5, color="#F57C00", linestyle="--", label="Fine-Tuning Start")
    ax1.set_title("MobileNetV2 Training & Validation Accuracy", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.legend(loc="lower right", fontsize=9.5)

    ax2.plot(epochs_range, combined_hist["loss"], "o-", color="#173D2B", label="Train Loss")
    ax2.plot(epochs_range, combined_hist["val_loss"], "s-", color="#C62828", label="Validation Loss")
    ax2.axvline(x=stage1_epochs + 0.5, color="#F57C00", linestyle="--", label="Fine-Tuning Start")
    ax2.set_title("MobileNetV2 Categorical Cross-Entropy Loss", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend(loc="upper right", fontsize=9.5)

    plt.tight_layout()
    plt.savefig(REPORT_DIR / "01_training_curves_mobilenetv2.png", dpi=300)
    plt.close()

    # Plot 2: Confusion Matrix (16x16)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(13, 10.5), dpi=300)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=pretty_names, yticklabels=pretty_names,
                linewidths=0.5, annot_kws={"size": 9})
    plt.xticks(rotation=45, ha="right", fontsize=8.5)
    plt.yticks(rotation=0, fontsize=8.5)
    plt.xlabel("Predicted Plant Pathology Class", fontweight="bold")
    plt.ylabel("True Plant Pathology Class", fontweight="bold")
    plt.title(f"Plant Disease Confusion Matrix — MobileNetV2 (Unseen Test Set, N = {len(test_df)}, Acc = {acc*100:.2f}%)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "02_plant_disease_confusion_matrix.png", dpi=300)
    plt.close()

    # Plot 3: Per-Class F1 Scores
    per_class_f1 = [(name, cls_report_dict[name]["f1-score"] * 100) for name in pretty_names]
    per_class_f1.sort(key=lambda x: x[1])
    plt.figure(figsize=(10.5, 7), dpi=300)
    names_sorted = [x[0] for x in per_class_f1]
    scores_sorted = [x[1] for x in per_class_f1]
    bar_colors = ["#2E7D32" if "healthy" in n.lower() else "#173D2B" for n in names_sorted]
    bars = plt.barh(names_sorted, scores_sorted, color=bar_colors)
    for b in bars:
        w = b.get_width()
        plt.text(w + 0.8, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.5, fontweight="bold")
    plt.xlim(0, 112)
    plt.xlabel("Test F1-Score (%)", fontweight="bold")
    plt.title("Per-Class Test F1-Score Across All 16 Leaf Classes", fontweight="bold")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "03_per_class_f1_chart.png", dpi=300)
    plt.close()

    # Generate 4 Verified Grad-CAM Visual Samples (from unseen test split only!)
    sample_targets = [
        "Apple___Apple_scab",
        "Corn_(maize)___Common_rust_",
        "Potato___Late_blight",
        "Tomato___healthy",
    ]
    for idx_s, cat in enumerate(sample_targets, 1):
        matches = test_df[test_df["category"] == cat]
        if matches.empty:
            continue
        row = matches.iloc[0]
        img_path = PROJECT_ROOT / row["filepath"]
        bgr = cv2.imread(str(img_path))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb_resized = cv2.resize(rgb, IMG_SIZE, interpolation=cv2.INTER_AREA)
        img_norm = rgb_resized.astype(np.float32) / 255.0
        batch = np.expand_dims(img_norm, axis=0)

        preds = model.predict(batch, verbose=0)[0]
        pred_idx = int(np.argmax(preds))
        conf = float(preds[pred_idx]) * 100
        pred_cat = inv_class_map[pred_idx]
        info = get_disease_info(pred_cat)

        heatmap = make_gradcam_heatmap(batch, model, pred_index=pred_idx)
        overlay = overlay_gradcam(rgb_resized, heatmap, alpha=0.42)

        fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), dpi=250)
        axes[0].imshow(rgb_resized)
        axes[0].set_title("Original Leaf Image", fontweight="bold", fontsize=11)
        axes[0].axis("off")
        axes[1].imshow(overlay)
        axes[1].set_title("Grad-CAM Saliency Map", fontweight="bold", fontsize=11)
        axes[1].axis("off")
        fig.suptitle(
            f"True: {cat.replace('___', ' - ').replace('_', ' ')} | Pred: {info['crop']} - {info['disease']} ({conf:.1f}%)",
            fontweight="bold", fontsize=11, y=0.98
        )
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        safe_cat = cat.replace("(", "").replace(")", "").replace(",", "").replace(" ", "_")
        plt.savefig(GRADCAM_DIR / f"gradcam_{idx_s}_{safe_cat}.png", dpi=250)
        plt.close()

    summary = {
        "model_name": "MobileNetV2 (Transfer Learning + Fine-Tuning)",
        "num_classes": num_classes,
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "test_samples": len(test_df),
        "metrics": {
            "test_accuracy": round(acc, 4),
            "precision_macro": round(prec, 4),
            "recall_macro": round(rec, 4),
            "f1_macro": round(f1, 4),
            "best_val_accuracy": round(float(max(combined_hist["val_accuracy"])), 4),
        },
        "history": {k: [round(float(v), 4) for v in vals] for k, vals in combined_hist.items()},
        "classes": class_names_ordered,
        "trainable_params": int(np.sum([np.prod(v.shape) for v in model.trainable_weights])),
        "total_params": int(model.count_params()),
    }
    with open(MODEL_DIR / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        "=== MobileNetV2 Final Test Metrics -> Acc: %.4f (%.2f%%) | Macro-F1: %.4f ===",
        acc, acc * 100, f1
    )
    return summary


if __name__ == "__main__":
    train_and_evaluate()
