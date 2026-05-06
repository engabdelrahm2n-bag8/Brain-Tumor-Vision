import { useState } from "react";

const PIPELINE_STEPS = [
  {
    icon: "📥",
    title: "Dataset Download",
    desc: "14,400 MRI images from Kaggle (masoudnickparvar/brain-tumor-mri-dataset)",
    detail: "10,800 Tumor · 3,600 No Tumor",
  },
  {
    icon: "⚙️",
    title: "Preprocessing",
    desc: "Resize 224×224 · Normalize [0,1] · 70/15/15 Train/Val/Test split",
    detail: "Data augmentation: Flip, Rotation ±20°, Zoom ±15%, Brightness",
  },
  {
    icon: "🧠",
    title: "CNN from Scratch",
    desc: "4× Conv2D + BatchNorm + ReLU + MaxPool → GAP → Dense(256→128→1)",
    detail: "Sigmoid output · Dropout 0.5/0.3 · Adam lr=1e-4",
  },
  {
    icon: "🚀",
    title: "Transfer Learning",
    desc: "MobileNetV2 (ImageNet) + custom head · 2-phase training",
    detail: "Phase 1: Frozen base → Phase 2: Fine-tune top layers",
  },
  {
    icon: "📊",
    title: "Evaluation",
    desc: "Accuracy, Precision, Recall, F1-Score, ROC AUC",
    detail: "Confusion Matrix · ROC Curve · Training curves",
  },
  {
    icon: "🔥",
    title: "Grad-CAM",
    desc: "Visualize tumor regions the model focuses on",
    detail: "Gradient-weighted Class Activation Mapping",
  },
];

const MODEL_SPECS = [
  {
    name: "CNN from Scratch",
    color: "from-blue-500/20 to-blue-600/10 border-blue-500/30",
    badge: "bg-blue-500/20 text-blue-300 border-blue-500/40",
    badgeText: "Custom",
    layers: [
      { label: "Conv2D × 4", value: "32→64→128→256 filters" },
      { label: "BatchNorm", value: "After each conv block" },
      { label: "MaxPooling", value: "2×2 stride × 4" },
      { label: "GlobalAvgPool", value: "Spatial reduction" },
      { label: "Dense", value: "256 → 128 → 1" },
      { label: "Dropout", value: "0.5 + 0.3" },
      { label: "Output", value: "Sigmoid (binary)" },
    ],
  },
  {
    name: "MobileNetV2",
    color: "from-emerald-500/20 to-emerald-600/10 border-emerald-500/30",
    badge: "bg-emerald-500/20 text-emerald-300 border-emerald-500/40",
    badgeText: "Transfer",
    layers: [
      { label: "Backbone", value: "MobileNetV2 (ImageNet)" },
      { label: "Base Frozen", value: "Phase 1 (head training)" },
      { label: "Fine-tune", value: "Top layers (Phase 2)" },
      { label: "GlobalAvgPool", value: "After backbone" },
      { label: "Dense", value: "256 → 128 → 1" },
      { label: "Dropout", value: "0.5 + 0.3" },
      { label: "Output", value: "Sigmoid (binary)" },
    ],
  },
];

const TECH_STACK = [
  { name: "TensorFlow/Keras", role: "Model training & inference", color: "text-orange-400" },
  { name: "Scikit-learn", role: "Metrics & evaluation", color: "text-blue-400" },
  { name: "Streamlit", role: "Web app interface", color: "text-red-400" },
  { name: "Matplotlib/Seaborn", role: "Visualizations", color: "text-yellow-400" },
  { name: "Kaggle API", role: "Dataset download", color: "text-cyan-400" },
  { name: "OpenCV / Pillow", role: "Image processing", color: "text-purple-400" },
];

const CODE_SNIPPETS: Record<string, string> = {
  cnn: `model = tf.keras.Sequential([
    Conv2D(32, (3,3), padding='same'),
    BatchNormalization(),
    Activation('relu'),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), padding='same'),
    BatchNormalization(),
    Activation('relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), padding='same'),
    BatchNormalization(),
    Activation('relu'),
    MaxPooling2D(2,2),

    Conv2D(256, (3,3), padding='same'),
    BatchNormalization(),
    Activation('relu'),
    MaxPooling2D(2,2),

    GlobalAveragePooling2D(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid'),
])`,
  transfer: `base = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)
base.trainable = False   # Phase 1: freeze

x = base.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
out = Dense(1, activation='sigmoid')(x)

# Phase 2: unfreeze top 100 layers
base.trainable = True
for layer in base.layers[:100]:
    layer.trainable = False`,
  gradcam: `# Grad-CAM implementation
grad_model = Model(
    inputs=model.inputs,
    outputs=[model.get_layer(last_conv).output,
             model.output]
)
with tf.GradientTape() as tape:
    conv_out, preds = grad_model(img)
    loss = preds[:, 0]

grads = tape.gradient(loss, conv_out)
pooled = tf.reduce_mean(grads, axis=(0,1,2))
heatmap = conv_out @ pooled[..., tf.newaxis]
heatmap = tf.maximum(heatmap, 0)
heatmap /= tf.reduce_max(heatmap)`,
  augment: `augmentation = tf.keras.Sequential([
    RandomFlip("horizontal_and_vertical"),
    RandomRotation(0.2),
    RandomZoom(0.15),
    RandomBrightness(0.15),
    RandomContrast(0.15),
])

ds = ds.map(
    lambda x, y: (
        augmentation(normalize(x), training=True),
        y
    ),
    num_parallel_calls=AUTOTUNE
).prefetch(AUTOTUNE)`,
};

type Tab = keyof typeof CODE_SNIPPETS;

export default function Home() {
  const [activeTab, setActiveTab] = useState<Tab>("cnn");

  return (
    <div className="min-h-screen bg-background text-foreground">
      {/* Header */}
      <header className="border-b border-border bg-card/50 backdrop-blur sticky top-0 z-10">
        <div className="max-w-6xl mx-auto px-6 py-4 flex items-center gap-3">
          <span className="text-3xl">🧠</span>
          <div>
            <h1 className="text-xl font-bold text-foreground">Brain Tumor Detection</h1>
            <p className="text-xs text-muted-foreground">CNN · MobileNetV2 · Grad-CAM · 14,400 MRI images</p>
          </div>
          <div className="ml-auto flex gap-2">
            <span className="px-2 py-1 rounded text-xs bg-primary/20 text-primary border border-primary/30 font-mono">TensorFlow</span>
            <span className="px-2 py-1 rounded text-xs bg-accent/20 text-accent border border-accent/30 font-mono">Streamlit</span>
          </div>
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-6 py-10 space-y-12">

        {/* Hero */}
        <section className="text-center space-y-4">
          <div className="inline-flex items-center gap-2 px-4 py-2 rounded-full bg-primary/10 border border-primary/20 text-primary text-sm font-medium">
            <span className="w-2 h-2 rounded-full bg-primary animate-pulse" />
            Complete End-to-End Computer Vision Pipeline
          </div>
          <h2 className="text-4xl font-bold">
            Brain Tumor Detection
            <span className="block text-primary mt-1">Using MRI Images</span>
          </h2>
          <p className="text-muted-foreground max-w-2xl mx-auto text-lg">
            A full ML pipeline: Kaggle dataset download → preprocessing + augmentation →
            CNN from scratch + MobileNetV2 transfer learning → Grad-CAM visualizations →
            Streamlit web app.
          </p>

          <div className="flex flex-wrap gap-3 justify-center pt-2">
            {[
              ["14,400", "MRI Images"],
              ["224×224", "Input Size"],
              ["2", "Models"],
              ["Grad-CAM", "Explainability"],
            ].map(([val, lbl]) => (
              <div key={lbl} className="px-4 py-2 rounded-lg bg-card border border-border text-center">
                <div className="text-lg font-bold text-primary">{val}</div>
                <div className="text-xs text-muted-foreground">{lbl}</div>
              </div>
            ))}
          </div>
        </section>

        {/* Pipeline Steps */}
        <section>
          <h3 className="text-xl font-bold mb-6 flex items-center gap-2">
            <span className="text-primary">⚡</span> Pipeline Overview
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {PIPELINE_STEPS.map((step, i) => (
              <div
                key={step.title}
                className="rounded-xl bg-card border border-border p-5 hover:border-primary/40 transition-colors group"
              >
                <div className="flex items-start gap-3">
                  <span className="text-2xl">{step.icon}</span>
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2 mb-1">
                      <span className="text-xs font-mono text-primary">0{i + 1}</span>
                      <h4 className="font-semibold text-sm">{step.title}</h4>
                    </div>
                    <p className="text-xs text-muted-foreground">{step.desc}</p>
                    <p className="text-xs text-accent/80 mt-1">{step.detail}</p>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* Model Architecture */}
        <section>
          <h3 className="text-xl font-bold mb-6 flex items-center gap-2">
            <span className="text-primary">🏗️</span> Model Architectures
          </h3>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {MODEL_SPECS.map((model) => (
              <div
                key={model.name}
                className={`rounded-xl bg-gradient-to-br ${model.color} border p-6`}
              >
                <div className="flex items-center justify-between mb-4">
                  <h4 className="font-bold text-lg">{model.name}</h4>
                  <span className={`text-xs px-2 py-1 rounded-full border font-mono ${model.badge}`}>
                    {model.badgeText}
                  </span>
                </div>
                <div className="space-y-2">
                  {model.layers.map((layer) => (
                    <div key={layer.label} className="flex items-center justify-between text-sm">
                      <span className="text-muted-foreground font-mono text-xs">{layer.label}</span>
                      <span className="text-foreground text-xs">{layer.value}</span>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* Code Snippets */}
        <section>
          <h3 className="text-xl font-bold mb-4 flex items-center gap-2">
            <span className="text-primary">💻</span> Code
          </h3>
          <div className="flex gap-2 mb-4 flex-wrap">
            {(["cnn", "transfer", "gradcam", "augment"] as Tab[]).map((tab) => (
              <button
                key={tab}
                onClick={() => setActiveTab(tab)}
                className={`px-3 py-1.5 rounded-lg text-sm font-mono transition-colors ${
                  activeTab === tab
                    ? "bg-primary text-primary-foreground"
                    : "bg-secondary text-secondary-foreground hover:bg-secondary/80"
                }`}
              >
                {tab === "cnn" && "CNN Model"}
                {tab === "transfer" && "Transfer Learning"}
                {tab === "gradcam" && "Grad-CAM"}
                {tab === "augment" && "Augmentation"}
              </button>
            ))}
          </div>
          <pre className="bg-card border border-border rounded-xl p-5 overflow-x-auto text-xs font-mono text-foreground/90 leading-relaxed">
            <code>{CODE_SNIPPETS[activeTab]}</code>
          </pre>
        </section>

        {/* Evaluation Metrics */}
        <section>
          <h3 className="text-xl font-bold mb-6 flex items-center gap-2">
            <span className="text-primary">📊</span> Evaluation Suite
          </h3>
          <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-5 gap-3">
            {[
              { icon: "✅", name: "Accuracy", desc: "Overall correctness" },
              { icon: "🎯", name: "Precision", desc: "True positive rate" },
              { icon: "📡", name: "Recall", desc: "Sensitivity" },
              { icon: "⚖️", name: "F1-Score", desc: "Harmonic mean" },
              { icon: "📈", name: "ROC AUC", desc: "Area under curve" },
            ].map((m) => (
              <div key={m.name} className="rounded-lg bg-card border border-border p-4 text-center">
                <div className="text-2xl mb-2">{m.icon}</div>
                <div className="font-semibold text-sm">{m.name}</div>
                <div className="text-xs text-muted-foreground mt-1">{m.desc}</div>
              </div>
            ))}
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 mt-3">
            {[
              { icon: "🗂️", name: "Confusion Matrix", desc: "Seaborn heatmap showing TP/TN/FP/FN" },
              { icon: "📉", name: "Training Curves", desc: "Loss & accuracy per epoch for both models" },
              { icon: "🔥", name: "Grad-CAM", desc: "Spatial activation maps overlaid on MRI" },
            ].map((m) => (
              <div key={m.name} className="rounded-lg bg-card border border-border p-4 flex gap-3 items-start">
                <span className="text-2xl">{m.icon}</span>
                <div>
                  <div className="font-semibold text-sm">{m.name}</div>
                  <div className="text-xs text-muted-foreground mt-1">{m.desc}</div>
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* Tech Stack */}
        <section>
          <h3 className="text-xl font-bold mb-6 flex items-center gap-2">
            <span className="text-primary">🛠️</span> Tech Stack
          </h3>
          <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
            {TECH_STACK.map((t) => (
              <div key={t.name} className="flex items-center gap-3 rounded-lg bg-card border border-border p-4">
                <div className={`font-mono font-bold text-sm ${t.color}`}>{t.name}</div>
                <div className="text-xs text-muted-foreground">{t.role}</div>
              </div>
            ))}
          </div>
        </section>

        {/* How to Run */}
        <section className="rounded-xl bg-card border border-border p-6">
          <h3 className="text-xl font-bold mb-4 flex items-center gap-2">
            <span className="text-primary">🚀</span> How to Run
          </h3>
          <div className="space-y-4">
            {[
              {
                step: "1",
                title: "Run the full pipeline",
                cmd: "python brain_tumor_project/run_pipeline.py",
                note: "Downloads data, trains both models, evaluates, and generates Grad-CAM",
              },
              {
                step: "2",
                title: "Launch the Streamlit app",
                cmd: "streamlit run brain_tumor_project/app.py --server.port 5000",
                note: "Upload MRI images and get live predictions with Grad-CAM overlays",
              },
              {
                step: "3",
                title: "Or run individual steps",
                cmd: "python brain_tumor_project/train.py\npython brain_tumor_project/evaluate.py\npython brain_tumor_project/gradcam.py",
                note: "Each module can run standalone",
              },
            ].map((item) => (
              <div key={item.step} className="flex gap-4">
                <div className="flex-shrink-0 w-7 h-7 rounded-full bg-primary/20 border border-primary/40 flex items-center justify-center text-primary text-sm font-bold">
                  {item.step}
                </div>
                <div className="flex-1 min-w-0">
                  <div className="font-semibold text-sm mb-1">{item.title}</div>
                  <pre className="bg-muted rounded-lg p-3 text-xs font-mono text-accent overflow-x-auto">{item.cmd}</pre>
                  <p className="text-xs text-muted-foreground mt-1">{item.note}</p>
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* Project Structure */}
        <section className="rounded-xl bg-card border border-border p-6">
          <h3 className="text-xl font-bold mb-4 flex items-center gap-2">
            <span className="text-primary">📁</span> Project Structure
          </h3>
          <pre className="text-xs font-mono text-foreground/80 leading-relaxed overflow-x-auto">{`brain_tumor_project/
├── config.py           # Global settings (paths, hyperparams)
├── download_data.py    # Kaggle API dataset download
├── preprocess.py       # Train/val/test split & organization
├── data_generator.py   # tf.data pipeline + augmentation
├── cnn_model.py        # CNN from scratch (Conv2D, BN, ReLU, MaxPool)
├── transfer_model.py   # MobileNetV2 + custom head (2-phase fine-tune)
├── train.py            # Training loop for both models
├── evaluate.py         # Metrics, confusion matrix, ROC, comparison plots
├── gradcam.py          # Grad-CAM heatmap generation
├── run_pipeline.py     # End-to-end runner (all steps in sequence)
├── app.py              # Streamlit web app
├── data/
│   ├── raw/            # Downloaded images (tumor/ + no_tumor/)
│   └── processed/      # Split: train/ val/ test/
├── models/
│   ├── cnn_best.keras          # Best CNN checkpoint
│   └── transfer_best.keras     # Best transfer model checkpoint
├── results/
│   ├── cnn_metrics.json        # Accuracy, F1, AUC, etc.
│   ├── transfer_metrics.json
│   ├── cnn_confusion_matrix.png
│   ├── transfer_confusion_matrix.png
│   ├── roc_curve_comparison.png
│   ├── cnn_training_curves.png
│   ├── transfer_training_curves.png
│   └── model_comparison.png
└── gradcam/
    ├── cnn_gradcam.png         # Grad-CAM samples for CNN
    └── transfer_gradcam.png    # Grad-CAM samples for MobileNetV2`}</pre>
        </section>

      </main>

      <footer className="border-t border-border mt-16 py-6 text-center text-xs text-muted-foreground">
        Brain Tumor Detection · TensorFlow/Keras · MobileNetV2 · Grad-CAM · 14,400 MRI Images
      </footer>
    </div>
  );
}
