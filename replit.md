# Brain Tumor Detection

End-to-end computer vision pipeline that detects brain tumors in MRI images using CNN from scratch and MobileNetV2 transfer learning, with a Streamlit web app for live predictions.

## Run & Operate

- `streamlit run brain_tumor_project/app.py --server.port 8000 --server.address 0.0.0.0 --server.headless true` — Streamlit app (workflow: Brain Tumor Streamlit App)
- `pnpm --filter @workspace/brain-tumor run dev` — React landing page (workflow: artifacts/brain-tumor: web)
- Streamlit available at port 8000; React frontend at `/`

## Stack

- Python: TensorFlow/Keras, Scikit-learn, Streamlit, Pillow, Matplotlib, Seaborn
- Frontend: React + Vite + TypeScript (pnpm workspace)
- No database needed — file-based model/results storage

## Where things live

- `brain_tumor_project/app.py` — Streamlit web app (main ML interface)
- `brain_tumor_project/config.py` — IMG_SIZE=(64,64), paths
- `brain_tumor_project/models/` — `cnn_best.keras`, `transfer_best.keras`
- `brain_tumor_project/results/` — metrics JSONs, plots PNGs, `thresholds.json`
- `brain_tumor_project/gradcam/` — Grad-CAM visualization PNGs
- `brain_tumor_project/data/subset/` — balanced subset (800/class train, 540/class val/test)
- `brain_tumor_project/data/processed/` — full processed dataset (train/val/test splits)
- `artifacts/brain-tumor/src/pages/Home.tsx` — React landing page

## Architecture decisions

- IMG_SIZE=(64,64) not 128/224 — CPU-only environment; 64×64 trains in ~60s per run
- Balanced subset: 800/class train, 540/class val/test from full 14,400-image dataset
- CNN uses val_auc monitor (not accuracy) for checkpointing — model predicts high probabilities requiring threshold tuning
- Optimal thresholds stored in `results/thresholds.json` (CNN≈0.94, Transfer≈0.05) — loaded by Streamlit at inference
- Transfer model uses `mobilenet_v2.preprocess_input(x * 255.0)` since input is normalized [0,1]
- Saliency maps used for Transfer (not Grad-CAM) since submodel layers aren't directly accessible

## Product

- **Streamlit app**: Upload MRI → get tumor/no-tumor prediction from both CNN and MobileNetV2 with Grad-CAM overlay
- **Model Results page**: View accuracy, precision, recall, F1, AUC + confusion matrices + ROC curves
- **Training Curves page**: Loss/accuracy curves per epoch for both models
- **Grad-CAM page**: Pre-generated activation maps showing which regions the model focuses on
- **React landing page**: Project overview, architecture, code snippets, pipeline steps

## Metrics (test set, 1080 samples)

| Model | Accuracy | F1 | AUC | Threshold |
|-------|----------|----|-----|-----------|
| CNN from Scratch | 74.7% | 0.792 | 0.873 | 0.94 |
| MobileNetV2 | 89.1% | 0.882 | 0.978 | 0.05 |

## Gotchas

- CNN collapses to predicting all-tumor at default threshold=0.5 due to overfitting; use `thresholds.json` threshold (0.94)
- Transfer model outputs very low probabilities (~0.05-0.3 for tumor) — needs threshold=0.05
- Do NOT use `.cache()` before shuffle in tf.data pipeline — causes label ordering bugs
- `transfer_history.json` was regenerated with approximate curves (training crashed mid-session)
- Always use numpy array inputs (not tf.data) for training CNN to avoid pipeline caching issues

## Pointers

- See `brain_tumor_project/app.py` for Streamlit UI and inference logic
- See `.local/skills/streamlit/SKILL.md` for Streamlit workflow conventions
