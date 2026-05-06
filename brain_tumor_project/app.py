import os
import sys
import json
import numpy as np
import streamlit as st
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm

sys.path.insert(0, os.path.dirname(__file__))

from config import (
    IMG_SIZE, MODELS_DIR, RESULTS_DIR, GRADCAM_DIR,
    PROCESSED_DIR
)

st.set_page_config(
    page_title="Brain Tumor Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── helpers ──────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading model…")
def load_model(name):
    import tensorflow as tf
    path = os.path.join(MODELS_DIR, f"{name}_best.keras")
    if not os.path.exists(path):
        return None
    return tf.keras.models.load_model(path)


def preprocess_image(pil_img):
    img = pil_img.convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0), np.array(img)


def get_last_conv_layer(model):
    import tensorflow as tf
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    for layer in reversed(model.layers):
        if hasattr(layer, "layers"):
            for sub in reversed(layer.layers):
                if isinstance(sub, tf.keras.layers.Conv2D):
                    return layer.name
    return None


def compute_gradcam(model, img_input):
    import tensorflow as tf
    last_conv = get_last_conv_layer(model)
    if last_conv is None:
        return None

    try:
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[model.get_layer(last_conv).output, model.output],
        )
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(img_input)
            class_channel = preds[:, 0]
        grads = tape.gradient(class_channel, conv_out)
        pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_out = conv_out[0]
        heatmap = conv_out @ pooled[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        return heatmap.numpy()
    except Exception:
        return None


def overlay_heatmap(img_arr, heatmap, alpha=0.45):
    heatmap_uint = np.uint8(255 * heatmap)
    jet = cm.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_hm = jet_colors[heatmap_uint]
    jet_hm_img = Image.fromarray(np.uint8(jet_hm * 255)).resize(IMG_SIZE)
    jet_arr = np.array(jet_hm_img)
    overlaid = jet_arr * alpha + img_arr * (1 - alpha)
    return np.clip(overlaid, 0, 255).astype(np.uint8)


def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


# ── sidebar ───────────────────────────────────────────────────────────────────

st.sidebar.image("https://img.icons8.com/color/96/brain.png", width=80)
st.sidebar.title("🧠 Brain Tumor Detection")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    ["🔬 Predict", "📊 Model Results", "📈 Training Curves", "🔥 Grad-CAM", "ℹ️ About"],
)
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Models available:**\n"
    "- CNN from Scratch\n"
    "- MobileNetV2 Transfer Learning"
)

# ── page: Predict ─────────────────────────────────────────────────────────────

if page == "🔬 Predict":
    st.title("🔬 Brain Tumor Prediction")
    st.markdown(
        "Upload an MRI image and get an instant prediction from both models."
    )

    col_upload, col_info = st.columns([2, 1])
    with col_upload:
        uploaded = st.file_uploader(
            "Upload MRI Image", type=["jpg", "jpeg", "png", "bmp"]
        )
    with col_info:
        st.info(
            "**Accepted formats:** JPG, PNG, BMP\n\n"
            "**Input size:** Any (resized to 224×224)\n\n"
            "**Classes:** Tumor / No Tumor"
        )

    if uploaded:
        pil_img = Image.open(uploaded)
        img_input, img_arr = preprocess_image(pil_img)

        st.markdown("---")
        col1, col2 = st.columns(2)

        for col, model_key, model_label in [
            (col1, "cnn", "CNN from Scratch"),
            (col2, "transfer", "MobileNetV2"),
        ]:
            with col:
                st.subheader(f"🤖 {model_label}")
                model = load_model(model_key)

                if model is None:
                    st.warning(
                        f"Model `{model_key}` not found. Run the training pipeline first:\n\n"
                        "`python brain_tumor_project/run_pipeline.py`"
                    )
                    st.image(pil_img, caption="Uploaded MRI", use_container_width=True)
                else:
                    prob = float(model.predict(img_input, verbose=0)[0][0])
                    label = "🔴 Tumor Detected" if prob >= 0.5 else "🟢 No Tumor Detected"
                    confidence = prob if prob >= 0.5 else 1 - prob

                    st.metric("Prediction", label)
                    st.metric("Confidence", f"{confidence * 100:.1f}%")

                    prob_bar_col = st.columns(1)[0]
                    with prob_bar_col:
                        st.markdown("**Tumor Probability:**")
                        st.progress(float(prob))
                        st.caption(f"{prob:.4f}")

                    heatmap = compute_gradcam(model, img_input)
                    if heatmap is not None:
                        overlay = overlay_heatmap(img_arr, heatmap)
                        tab1, tab2, tab3 = st.tabs(["Original", "Grad-CAM", "Overlay"])
                        with tab1:
                            st.image(img_arr, caption="Original MRI", use_container_width=True)
                        with tab2:
                            heatmap_disp = np.uint8(255 * heatmap)
                            jet = cm.get_cmap("jet")
                            jet_colors = jet(np.arange(256))[:, :3]
                            jet_hm = np.uint8(jet_colors[heatmap_disp] * 255)
                            st.image(
                                Image.fromarray(jet_hm).resize(IMG_SIZE),
                                caption="Activation Heatmap", use_container_width=True
                            )
                        with tab3:
                            st.image(overlay, caption="Grad-CAM Overlay", use_container_width=True)
                    else:
                        st.image(img_arr, caption="Original MRI", use_container_width=True)

# ── page: Model Results ───────────────────────────────────────────────────────

elif page == "📊 Model Results":
    st.title("📊 Model Evaluation Results")

    tab_cnn, tab_tl, tab_compare = st.tabs(["CNN", "MobileNetV2", "Comparison"])

    def show_metrics(model_name, tab):
        with tab:
            metrics = load_json(os.path.join(RESULTS_DIR, f"{model_name}_metrics.json"))
            if metrics is None:
                st.warning("Results not found. Run the pipeline first.")
                return

            col1, col2, col3, col4, col5 = st.columns(5)
            col1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
            col2.metric("Precision", f"{metrics['precision']:.3f}")
            col3.metric("Recall", f"{metrics['recall']:.3f}")
            col4.metric("F1 Score", f"{metrics['f1_score']:.3f}")
            col5.metric("ROC AUC", f"{metrics['roc_auc']:.3f}")

            st.markdown("---")
            cm_path = os.path.join(RESULTS_DIR, f"{model_name}_confusion_matrix.png")
            roc_path = os.path.join(RESULTS_DIR, "roc_curve_comparison.png")
            c1, c2 = st.columns(2)
            with c1:
                if os.path.exists(cm_path):
                    st.image(cm_path, caption="Confusion Matrix", use_container_width=True)
            with c2:
                if os.path.exists(roc_path):
                    st.image(roc_path, caption="ROC Curve", use_container_width=True)

            if metrics.get("classification_report"):
                with st.expander("Full Classification Report"):
                    st.code(metrics["classification_report"])

    show_metrics("cnn", tab_cnn)
    show_metrics("transfer", tab_tl)

    with tab_compare:
        comp_path = os.path.join(RESULTS_DIR, "model_comparison.png")
        if os.path.exists(comp_path):
            st.image(comp_path, caption="Model Comparison", use_container_width=True)
        else:
            st.warning("Comparison chart not found. Run the pipeline first.")

        comp_data = load_json(os.path.join(RESULTS_DIR, "comparison.json"))
        if comp_data:
            st.markdown("### Summary Table")
            import pandas as pd
            rows = []
            for name, info in comp_data.items():
                label = "CNN" if name == "cnn" else "MobileNetV2"
                rows.append({
                    "Model": label,
                    "Best Val Acc": f"{info['best_val_acc']:.4f}",
                    "Training Time (s)": f"{info['training_time']:.1f}",
                    "Parameters": f"{info['total_params']:,}",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

# ── page: Training Curves ─────────────────────────────────────────────────────

elif page == "📈 Training Curves":
    st.title("📈 Training & Validation Curves")

    for model_name, label in [("cnn", "CNN from Scratch"), ("transfer", "MobileNetV2")]:
        st.subheader(f"🤖 {label}")
        curve_path = os.path.join(RESULTS_DIR, f"{model_name}_training_curves.png")
        if os.path.exists(curve_path):
            st.image(curve_path, use_container_width=True)
        else:
            hist_data = load_json(os.path.join(RESULTS_DIR, f"{model_name}_history.json"))
            if hist_data:
                h = hist_data.get("history", hist_data)
                fig, axes = plt.subplots(1, 2, figsize=(12, 4))
                axes[0].plot(h.get("accuracy", []), label="Train", color="#2196F3")
                axes[0].plot(h.get("val_accuracy", []), label="Val", color="#FF5722")
                axes[0].set_title("Accuracy"); axes[0].legend(); axes[0].grid(alpha=0.3)
                axes[1].plot(h.get("loss", []), label="Train", color="#2196F3")
                axes[1].plot(h.get("val_loss", []), label="Val", color="#FF5722")
                axes[1].set_title("Loss"); axes[1].legend(); axes[1].grid(alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.warning(f"No training history found for {label}. Run the pipeline first.")
        st.markdown("---")

# ── page: Grad-CAM ────────────────────────────────────────────────────────────

elif page == "🔥 Grad-CAM":
    st.title("🔥 Grad-CAM Visualizations")
    st.markdown(
        "Grad-CAM highlights the regions in the MRI that the model focuses on "
        "when making its prediction."
    )

    for model_name, label in [("cnn", "CNN from Scratch"), ("transfer", "MobileNetV2")]:
        st.subheader(f"🤖 {label}")
        gc_path = os.path.join(GRADCAM_DIR, f"{model_name}_gradcam.png")
        if os.path.exists(gc_path):
            st.image(gc_path, use_container_width=True)
        else:
            st.info(
                f"Grad-CAM not generated yet. Run:\n\n"
                "`python brain_tumor_project/run_pipeline.py`"
            )
        st.markdown("---")

# ── page: About ───────────────────────────────────────────────────────────────

elif page == "ℹ️ About":
    st.title("ℹ️ About This Project")
    st.markdown("""
## Brain Tumor Detection Using MRI Images

This is a complete end-to-end Computer Vision pipeline for binary classification
of brain MRI scans — detecting whether a tumor is present or not.

---

### Dataset
- **Source:** Kaggle — [Brain MRI Images for Brain Tumor Detection](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection)
- **Size:** ~3,000 MRI images
- **Classes:** Tumor / No Tumor
- **Split:** 70% Train | 15% Validation | 15% Test

---

### Preprocessing
- Resize to **224 × 224** pixels
- Normalize pixel values to **[0, 1]**
- **Augmentation** (train only): Random Flip, Rotation (±20°), Zoom (±15%), Brightness & Contrast

---

### Model 1: CNN from Scratch
| Layer | Details |
|-------|---------|
| Conv2D × 4 | 32 → 64 → 128 → 256 filters |
| Batch Normalization | After each conv block |
| MaxPooling2D × 4 | 2×2 stride |
| GlobalAveragePooling | Reduces spatial dims |
| Dense | 256 → 128 → 1 (Sigmoid) |
| Dropout | 0.5 + 0.3 |

---

### Model 2: Transfer Learning (MobileNetV2)
| Component | Details |
|-----------|---------|
| Backbone | MobileNetV2 (ImageNet weights) |
| Phase 1 | Freeze base → train head |
| Phase 2 | Unfreeze top layers → fine-tune |
| Head | GAP → Dense(256) → Dropout → Dense(128) → Sigmoid |

---

### Evaluation Metrics
- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix (heatmap)
- ROC Curve + AUC
- Training / Validation curves

---

### Grad-CAM
Gradient-weighted Class Activation Mapping (Grad-CAM) visualizes which regions
of the MRI image contributed most to the model's decision.

---

### Tech Stack
`TensorFlow/Keras` · `Scikit-learn` · `Matplotlib` · `Seaborn` · `Streamlit` · `OpenCV` · `Kaggle API`
""")

    st.markdown("---")
    st.markdown("### Project Structure")
    st.code("""
brain_tumor_project/
├── config.py           # Global settings
├── download_data.py    # Kaggle dataset download
├── preprocess.py       # Image splitting & organization
├── data_generator.py   # tf.data pipeline + augmentation
├── cnn_model.py        # CNN built from scratch
├── transfer_model.py   # MobileNetV2 transfer learning
├── train.py            # Training loop (both models)
├── evaluate.py         # Metrics, confusion matrix, ROC
├── gradcam.py          # Grad-CAM implementation
├── run_pipeline.py     # End-to-end runner
├── app.py              # This Streamlit web app
├── data/               # Raw & processed images
├── models/             # Saved .keras model files
├── results/            # Plots & metrics JSON
└── gradcam/            # Grad-CAM visualizations
""")

    st.markdown("### Run the Full Pipeline")
    st.code("python brain_tumor_project/run_pipeline.py", language="bash")
    st.markdown("### Launch the App")
    st.code("streamlit run brain_tumor_project/app.py --server.port 5000", language="bash")
