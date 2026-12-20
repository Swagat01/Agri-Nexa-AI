"""
Agri Nexa AI — Grad-CAM Visual Explainability Engine
====================================================
Generates Gradient-weighted Class Activation Mapping (Grad-CAM) heatmaps
identifying exact foliar lesion regions driving MobileNetV2 classifications.
"""

from typing import Optional

import cv2
import numpy as np
import tensorflow as tf


def find_last_conv_layer(model: tf.keras.Model) -> str:
    """Locate the final 4D convolutional layer in the Keras Functional graph."""
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
        if hasattr(layer, "layers"):
            for sub in reversed(layer.layers):
                if isinstance(sub, tf.keras.layers.Conv2D):
                    return sub.name
    raise ValueError("No Conv2D layer present in model architecture.")


def make_gradcam_heatmap(
    img_batch: np.ndarray,
    model: tf.keras.Model,
    last_conv_layer_name: Optional[str] = None,
    pred_index: Optional[int] = None,
) -> np.ndarray:
    """Compute a normalized [0, 1] Grad-CAM attention map for a (1, H, W, 3) tensor."""
    if last_conv_layer_name is None:
        last_conv_layer_name = find_last_conv_layer(model)

    conv_layer = None
    try:
        conv_layer = model.get_layer(last_conv_layer_name)
    except ValueError:
        for layer in model.layers:
            if hasattr(layer, "get_layer"):
                try:
                    conv_layer = layer.get_layer(last_conv_layer_name)
                    break
                except ValueError:
                    continue

    if conv_layer is None:
        raise ValueError(f"Convolutional layer '{last_conv_layer_name}' not found.")

    grad_model = tf.keras.models.Model(
        inputs=model.inputs[0] if isinstance(model.inputs, list) else model.inputs,
        outputs=[conv_layer.output, model.output],
    )

    img_tensor = tf.convert_to_tensor(img_batch, dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_outputs, preds = grad_model(img_tensor)
        if pred_index is None:
            pred_index = int(tf.argmax(preds[0]))
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_map = conv_outputs[0]
    heatmap = conv_map @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0.0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_gradcam(
    original_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.42,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Overlay a Jet Grad-CAM attention map onto the original RGB leaf image."""
    if original_rgb.max() <= 1.0:
        base_uint8 = (original_rgb * 255.0).astype(np.uint8)
    else:
        base_uint8 = original_rgb.astype(np.uint8)

    heatmap_resized = cv2.resize(heatmap, (base_uint8.shape[1], base_uint8.shape[0]))
    heatmap_uint8 = np.uint8(255 * np.clip(heatmap_resized, 0.0, 1.0))

    colored_bgr = cv2.applyColorMap(heatmap_uint8, colormap)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(base_uint8, 1.0 - alpha, colored_rgb, alpha, 0)
