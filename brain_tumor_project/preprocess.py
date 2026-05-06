import os
import shutil
import random
import numpy as np
from PIL import Image
from config import (
    RAW_DIR, PROCESSED_DIR, IMG_SIZE, SEED,
    TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT, CLASSES
)


def load_and_resize_image(path, size=IMG_SIZE):
    img = Image.open(path).convert("RGB")
    img = img.resize(size)
    arr = np.array(img, dtype=np.float32)
    arr = arr / 255.0
    return arr


def split_and_organize():
    random.seed(SEED)
    np.random.seed(SEED)

    for split in ("train", "val", "test"):
        for cls in ("tumor", "no_tumor"):
            os.makedirs(os.path.join(PROCESSED_DIR, split, cls), exist_ok=True)

    for cls in CLASSES:
        src = os.path.join(RAW_DIR, cls)
        if not os.path.exists(src):
            raise FileNotFoundError(f"Missing source directory: {src}")

        valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
        files = [
            f for f in os.listdir(src)
            if os.path.splitext(f)[1].lower() in valid_ext
        ]
        random.shuffle(files)

        n = len(files)
        n_train = int(n * TRAIN_SPLIT)
        n_val = int(n * VAL_SPLIT)

        splits = {
            "train": files[:n_train],
            "val": files[n_train:n_train + n_val],
            "test": files[n_train + n_val:],
        }

        for split, fnames in splits.items():
            for fname in fnames:
                src_path = os.path.join(src, fname)
                dst_path = os.path.join(PROCESSED_DIR, split, cls, fname)
                shutil.copy2(src_path, dst_path)

        print(
            f"{cls:12s} → train:{len(splits['train'])} "
            f"val:{len(splits['val'])} test:{len(splits['test'])}"
        )

    print(f"\nData organized at: {PROCESSED_DIR}")
    return PROCESSED_DIR


def get_dataset_counts():
    counts = {}
    for split in ("train", "val", "test"):
        counts[split] = {}
        for cls in CLASSES:
            d = os.path.join(PROCESSED_DIR, split, cls)
            if os.path.exists(d):
                counts[split][cls] = len(os.listdir(d))
            else:
                counts[split][cls] = 0
    return counts


if __name__ == "__main__":
    split_and_organize()
    print("\nDataset counts:")
    for split, cls_counts in get_dataset_counts().items():
        for cls, n in cls_counts.items():
            print(f"  {split}/{cls}: {n}")
