import os
import shutil
from config import RAW_DIR, DATA_DIR


KAGGLE_DATASET = "masoudnickparvar/brain-tumor-mri-dataset"


def setup_kaggle_credentials():
    kaggle_dir = os.path.expanduser("~/.kaggle")
    os.makedirs(kaggle_dir, exist_ok=True)
    username = os.environ.get("KAGGLE_USERNAME", "")
    key = os.environ.get("KAGGLE_KEY", "")
    if not username or not key:
        raise EnvironmentError("KAGGLE_USERNAME and KAGGLE_KEY must be set.")
    path = os.path.join(kaggle_dir, "kaggle.json")
    with open(path, "w") as f:
        f.write(f'{{"username":"{username}","key":"{key}"}}')
    os.chmod(path, 0o600)


def find_class_dirs(base):
    """Walk base dir and find folders named 'yes'/'no' or 'tumor'/'notumor' etc."""
    tumor_dir = no_tumor_dir = None
    for root, dirs, _ in os.walk(base):
        for d in dirs:
            dl = d.lower().replace(" ", "").replace("_", "").replace("-", "")
            if dl in ("yes", "tumor", "positive", "glioma", "meningioma", "pituitary"):
                if tumor_dir is None:
                    tumor_dir = os.path.join(root, d)
            if dl in ("no", "notumor", "negative", "healthy", "normal"):
                if no_tumor_dir is None:
                    no_tumor_dir = os.path.join(root, d)
    return tumor_dir, no_tumor_dir


def download_dataset():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    setup_kaggle_credentials()

    print(f"Downloading dataset: {KAGGLE_DATASET}")
    ret = os.system(
        f"kaggle datasets download -d {KAGGLE_DATASET} -p {RAW_DIR} --unzip -q"
    )
    if ret != 0:
        raise RuntimeError("Kaggle download failed.")

    print("Scanning downloaded directories...")

    tumor_dest = os.path.join(RAW_DIR, "tumor")
    no_tumor_dest = os.path.join(RAW_DIR, "no_tumor")
    os.makedirs(tumor_dest, exist_ok=True)
    os.makedirs(no_tumor_dest, exist_ok=True)

    valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}

    # The masoudnickparvar dataset has Training/ and Testing/ subdirs
    # each containing: glioma, meningioma, notumor, pituitary
    for subset in ("Training", "Testing", "train", "test", ""):
        subset_path = os.path.join(RAW_DIR, subset) if subset else RAW_DIR
        if not os.path.isdir(subset_path):
            continue
        for d in os.listdir(subset_path):
            d_lower = d.lower().replace(" ", "").replace("_", "").replace("-", "")
            src = os.path.join(subset_path, d)
            if not os.path.isdir(src):
                continue
            if d_lower == "notumor":
                dest = no_tumor_dest
            elif d_lower in ("glioma", "meningioma", "pituitary", "yes", "tumor"):
                dest = tumor_dest
            else:
                continue
            for fname in os.listdir(src):
                if os.path.splitext(fname)[1].lower() in valid_ext:
                    dst = os.path.join(dest, f"{d}_{fname}")
                    if not os.path.exists(dst):
                        shutil.copy2(os.path.join(src, fname), dst)

    # fallback: try yes/no style
    if len(os.listdir(tumor_dest)) == 0:
        yes_dir, no_dir = find_class_dirs(RAW_DIR)
        if yes_dir:
            for fname in os.listdir(yes_dir):
                if os.path.splitext(fname)[1].lower() in valid_ext:
                    shutil.copy2(os.path.join(yes_dir, fname),
                                 os.path.join(tumor_dest, fname))
        if no_dir:
            for fname in os.listdir(no_dir):
                if os.path.splitext(fname)[1].lower() in valid_ext:
                    shutil.copy2(os.path.join(no_dir, fname),
                                 os.path.join(no_tumor_dest, fname))

    tumor_count = len(os.listdir(tumor_dest))
    no_tumor_count = len(os.listdir(no_tumor_dest))
    total = tumor_count + no_tumor_count

    if total == 0:
        # Print directory tree for debug
        print("DEBUG: downloaded files:")
        for root, dirs, files in os.walk(RAW_DIR):
            level = root.replace(RAW_DIR, "").count(os.sep)
            indent = "  " * level
            print(f"{indent}{os.path.basename(root)}/")
            if level < 3:
                for f in files[:3]:
                    print(f"{indent}  {f}")
        raise FileNotFoundError("No images found after processing dataset.")

    print(f"Tumor images    : {tumor_count}")
    print(f"No Tumor images : {no_tumor_count}")
    print(f"Total           : {total}")
    return tumor_dest, no_tumor_dest


if __name__ == "__main__":
    download_dataset()
