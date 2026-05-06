import os

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(_PROJECT_ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
MODELS_DIR = os.path.join(_PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(_PROJECT_ROOT, "results")
GRADCAM_DIR = os.path.join(_PROJECT_ROOT, "gradcam")

IMG_SIZE = (128, 128)
BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 1e-3
SEED = 42

TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

CLASSES = ["no_tumor", "tumor"]
NUM_CLASSES = 1
