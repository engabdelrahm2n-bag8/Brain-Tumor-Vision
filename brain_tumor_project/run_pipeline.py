"""
Main pipeline runner — downloads data, trains both models,
evaluates them, and generates Grad-CAM visualizations.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from download_data import download_dataset
from preprocess import split_and_organize, get_dataset_counts
from train import run_training
from evaluate import run_evaluation
from gradcam import generate_gradcam_for_sample
from config import PROCESSED_DIR, MODELS_DIR, RESULTS_DIR, GRADCAM_DIR


def check_data_ready():
    from config import CLASSES
    for split in ("train", "val", "test"):
        for cls in CLASSES:
            d = os.path.join(PROCESSED_DIR, split, cls)
            if not os.path.exists(d) or len(os.listdir(d)) == 0:
                return False
    return True


def main():
    print("=" * 60)
    print("  Brain Tumor Detection — Full ML Pipeline")
    print("=" * 60)

    if not check_data_ready():
        print("\n[Step 1] Downloading dataset from Kaggle...")
        download_dataset()
        print("\n[Step 2] Preprocessing & splitting dataset...")
        split_and_organize()
    else:
        print("\n[Step 1+2] Data already prepared — skipping download.")

    counts = get_dataset_counts()
    print("\nDataset Summary:")
    for split, cls_counts in counts.items():
        total = sum(cls_counts.values())
        print(f"  {split:6s}: {total} images {dict(cls_counts)}")

    print("\n[Step 3] Training models...")
    cnn_model, transfer_model = run_training()

    print("\n[Step 4] Evaluating models...")
    cnn_metrics, tl_metrics = run_evaluation(cnn_model, transfer_model)

    print("\n[Step 5] Generating Grad-CAM visualizations...")
    generate_gradcam_for_sample(cnn_model, "cnn", n_samples=4)
    generate_gradcam_for_sample(transfer_model, "transfer", n_samples=4)

    print("\n" + "=" * 60)
    print("Pipeline Complete!")
    print("=" * 60)
    print(f"  Models   : {MODELS_DIR}/")
    print(f"  Results  : {RESULTS_DIR}/")
    print(f"  Grad-CAM : {GRADCAM_DIR}/")
    print("\nTo launch the web app:")
    print("  streamlit run brain_tumor_project/app.py --server.port 5000")


if __name__ == "__main__":
    main()
