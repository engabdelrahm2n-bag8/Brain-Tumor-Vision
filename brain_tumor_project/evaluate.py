import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, f1_score, precision_score, recall_score,
)
import tensorflow as tf
from config import MODELS_DIR, RESULTS_DIR
from data_generator import make_dataset

os.makedirs(RESULTS_DIR, exist_ok=True)


def get_predictions(model, ds):
    y_true, y_pred_prob = [], []
    for images, labels in ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy().flatten().tolist())
        y_pred_prob.extend(preds.flatten().tolist())
    y_true = np.array(y_true)
    y_pred_prob = np.array(y_pred_prob)
    y_pred = (y_pred_prob >= 0.5).astype(int)
    return y_true, y_pred, y_pred_prob


def compute_metrics(y_true, y_pred, y_pred_prob, model_name):
    acc = np.mean(y_true == y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
    roc_auc = auc(fpr, tpr)

    metrics = {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "classification_report": classification_report(
            y_true, y_pred, target_names=["No Tumor", "Tumor"]
        ),
    }
    path = os.path.join(RESULTS_DIR, f"{model_name}_metrics.json")
    serializable = {k: v for k, v in metrics.items() if k != "classification_report"}
    serializable["classification_report"] = metrics["classification_report"]
    with open(path, "w") as f:
        json.dump(serializable, f, indent=2)

    print(f"\n{model_name.upper()} Test Metrics:")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"  ROC AUC   : {roc_auc:.4f}")
    print(metrics["classification_report"])
    return metrics, fpr, tpr, roc_auc


def plot_confusion_matrix(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["No Tumor", "Tumor"],
        yticklabels=["No Tumor", "Tumor"],
        ax=ax, linewidths=0.5
    )
    ax.set_title(f"Confusion Matrix — {model_name.upper()}", fontsize=14, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_xlabel("Predicted Label", fontsize=12)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, f"{model_name}_confusion_matrix.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Confusion matrix saved: {path}")
    return path


def plot_roc_curve(fpr_cnn, tpr_cnn, auc_cnn, fpr_tl, tpr_tl, auc_tl):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr_cnn, tpr_cnn, color="#2196F3", lw=2,
            label=f"CNN (AUC = {auc_cnn:.3f})")
    ax.plot(fpr_tl, tpr_tl, color="#4CAF50", lw=2,
            label=f"MobileNetV2 (AUC = {auc_tl:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve Comparison", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "roc_curve_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"ROC curve saved: {path}")
    return path


def plot_training_curves(history_data, model_name):
    if isinstance(history_data, dict) and "history" in history_data:
        h = history_data["history"]
    else:
        h = history_data

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(h.get("accuracy", []), label="Train Acc", color="#2196F3")
    axes[0].plot(h.get("val_accuracy", []), label="Val Acc", color="#FF5722")
    axes[0].set_title(f"{model_name.upper()} — Accuracy", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(h.get("loss", []), label="Train Loss", color="#2196F3")
    axes[1].plot(h.get("val_loss", []), label="Val Loss", color="#FF5722")
    axes[1].set_title(f"{model_name.upper()} — Loss", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, f"{model_name}_training_curves.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Training curves saved: {path}")
    return path


def plot_model_comparison(cnn_metrics, tl_metrics, cnn_time, tl_time, cnn_params, tl_params):
    metric_names = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]
    cnn_vals = [
        cnn_metrics["accuracy"], cnn_metrics["precision"],
        cnn_metrics["recall"], cnn_metrics["f1_score"], cnn_metrics["roc_auc"],
    ]
    tl_vals = [
        tl_metrics["accuracy"], tl_metrics["precision"],
        tl_metrics["recall"], tl_metrics["f1_score"], tl_metrics["roc_auc"],
    ]

    x = np.arange(len(metric_names))
    width = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].bar(x - width / 2, cnn_vals, width, label="CNN", color="#2196F3", alpha=0.85)
    axes[0].bar(x + width / 2, tl_vals, width, label="MobileNetV2", color="#4CAF50", alpha=0.85)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metric_names, rotation=15, ha="right")
    axes[0].set_ylim(0, 1.1)
    axes[0].set_title("Performance Metrics", fontweight="bold")
    axes[0].legend()
    axes[0].grid(True, axis="y", alpha=0.3)
    for xi, (cv, tv) in enumerate(zip(cnn_vals, tl_vals)):
        axes[0].text(xi - width / 2, cv + 0.01, f"{cv:.3f}", ha="center", va="bottom", fontsize=8)
        axes[0].text(xi + width / 2, tv + 0.01, f"{tv:.3f}", ha="center", va="bottom", fontsize=8)

    models = ["CNN", "MobileNetV2"]
    times = [cnn_time, tl_time]
    colors = ["#2196F3", "#4CAF50"]
    bars = axes[1].bar(models, times, color=colors, alpha=0.85, width=0.5)
    axes[1].set_title("Training Time (seconds)", fontweight="bold")
    axes[1].set_ylabel("Seconds")
    axes[1].grid(True, axis="y", alpha=0.3)
    for bar, t in zip(bars, times):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                     f"{t:.1f}s", ha="center", va="bottom", fontsize=10)

    params = [cnn_params / 1e6, tl_params / 1e6]
    bars2 = axes[2].bar(models, params, color=colors, alpha=0.85, width=0.5)
    axes[2].set_title("Model Parameters (Millions)", fontweight="bold")
    axes[2].set_ylabel("Parameters (M)")
    axes[2].grid(True, axis="y", alpha=0.3)
    for bar, p in zip(bars2, params):
        axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f"{p:.2f}M", ha="center", va="bottom", fontsize=10)

    plt.suptitle("Model Comparison: CNN vs MobileNetV2", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "model_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Comparison plot saved: {path}")
    return path


def run_evaluation(cnn_model, transfer_model):
    print("\nRunning evaluation on test set...")
    test_ds = make_dataset("test", augment=False)

    y_true_cnn, y_pred_cnn, y_prob_cnn = get_predictions(cnn_model, test_ds)
    y_true_tl, y_pred_tl, y_prob_tl = get_predictions(transfer_model, test_ds)

    cnn_metrics, fpr_cnn, tpr_cnn, auc_cnn = compute_metrics(
        y_true_cnn, y_pred_cnn, y_prob_cnn, "cnn"
    )
    tl_metrics, fpr_tl, tpr_tl, auc_tl = compute_metrics(
        y_true_tl, y_pred_tl, y_prob_tl, "transfer"
    )

    plot_confusion_matrix(y_true_cnn, y_pred_cnn, "cnn")
    plot_confusion_matrix(y_true_tl, y_pred_tl, "transfer")
    plot_roc_curve(fpr_cnn, tpr_cnn, auc_cnn, fpr_tl, tpr_tl, auc_tl)

    for model_name in ("cnn", "transfer"):
        hist_path = os.path.join(RESULTS_DIR, f"{model_name}_history.json")
        if os.path.exists(hist_path):
            with open(hist_path) as f:
                data = json.load(f)
            plot_training_curves(data, model_name)

    comp_path = os.path.join(RESULTS_DIR, "comparison.json")
    if os.path.exists(comp_path):
        with open(comp_path) as f:
            comp = json.load(f)
        plot_model_comparison(
            cnn_metrics, tl_metrics,
            comp["cnn"]["training_time"], comp["transfer"]["training_time"],
            comp["cnn"]["total_params"], comp["transfer"]["total_params"],
        )

    return cnn_metrics, tl_metrics


if __name__ == "__main__":
    cnn_model = tf.keras.models.load_model(os.path.join(MODELS_DIR, "cnn_best.keras"))
    transfer_model = tf.keras.models.load_model(os.path.join(MODELS_DIR, "transfer_best.keras"))
    run_evaluation(cnn_model, transfer_model)
