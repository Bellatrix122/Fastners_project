# dataset_pipeline.py
"""
Custom dataset pipeline for Fastener Detection (YOLOv7)
Author: [Your Name]
Steps:
1. Match images and labels from CVAT export
2. Assemble dataset_raw/
3. Clean corrupted or junk image files
4. Split into train/val sets
"""

from pathlib import Path
import shutil
import random
from PIL import Image

# Input folders you created manually
IMAGES_SRC = Path("images_source")      # 906 original images
LABELS_SRC = Path("labels_export")      # YOLO .txt label files from CVAT

# Output folders created by this script
DATASET_RAW = Path("dataset_raw")
DATASET_CLEAN = Path("dataset_clean")


# ---------------------------------------------------------
# STEP 1 — Match & assemble dataset_raw/
# ---------------------------------------------------------
def step1_match_and_assemble():
    (DATASET_RAW / "images").mkdir(parents=True, exist_ok=True)
    (DATASET_RAW / "labels").mkdir(parents=True, exist_ok=True)

    img_exts = {".jpg", ".jpeg", ".png"}

    images = {p.stem: p for p in IMAGES_SRC.iterdir() if p.suffix.lower() in img_exts}
    labels = {p.stem: p for p in LABELS_SRC.iterdir() if p.suffix.lower() == ".txt"}

    common = sorted(set(images.keys()) & set(labels.keys()))
    only_imgs = sorted(set(images.keys()) - set(labels.keys()))
    only_lbls = sorted(set(labels.keys()) - set(images.keys()))

    print("===== STEP 1: Matching Images & Labels =====")
    print(f"Total images found: {len(images)}")
    print(f"Total labels found: {len(labels)}")
    print(f"Paired (image+label): {len(common)}")
    print(f"Images WITHOUT labels: {len(only_imgs)}")
    print(f"Labels WITHOUT images: {len(only_lbls)}")

    for stem in common:
        shutil.copy(images[stem], DATASET_RAW / "images" / images[stem].name)
        shutil.copy(labels[stem], DATASET_RAW / "labels" / labels[stem].name)

    print("STEP 1 DONE: dataset_raw/ created.\n")


# ---------------------------------------------------------
# STEP 2 — Remove corrupted & junk files
# ---------------------------------------------------------
def is_valid_image(path: Path) -> bool:
    try:
        Image.open(path).verify()
        return True
    except Exception:
        return False


def step2_clean_bad_files():
    print("===== STEP 2: Cleaning corrupted/junk files =====")

    bad = []
    for img in (DATASET_RAW / "images").glob("*"):
        if img.name.startswith("._"):        # macOS junk files
            bad.append(img)
        elif not is_valid_image(img):        # corrupted image check
            bad.append(img)

    print(f"Bad / junk images found: {len(bad)}")
    for b in bad:
        print("Removing:", b.name)
        b.unlink()     # delete bad file

    # Remove labels without matching image
    for lbl in (DATASET_RAW / "labels").glob("*.txt"):
        stem = lbl.stem
        img_jpg = DATASET_RAW / "images" / f"{stem}.jpg"
        img_png = DATASET_RAW / "images" / f"{stem}.png"
        if not img_jpg.exists() and not img_png.exists():
            print("Removing orphan label:", lbl.name)
            lbl.unlink()

    print("STEP 2 DONE: dataset_raw is cleaned.\n")


# ---------------------------------------------------------
# STEP 3 — Split into train/val (test empty for now)
# ---------------------------------------------------------
def step3_split_train_val(train_ratio=0.8):
    print("===== STEP 3: Splitting Train/Val sets =====")

    # Create final folder structure
    for d in [
        "images/train", "images/val", "images/test",
        "labels/train", "labels/val", "labels/test"
    ]:
        (DATASET_CLEAN / d).mkdir(parents=True, exist_ok=True)

    img_files = sorted((DATASET_RAW / "images").glob("*"))
    random.seed(42)
    random.shuffle(img_files)

    n = len(img_files)
    train_end = int(n * train_ratio)

    train_files = img_files[:train_end]
    val_files = img_files[train_end:]

    def copy_split(files, split):
        for img in files:
            stem = img.stem
            lbl = DATASET_RAW / "labels" / f"{stem}.txt"

            if not lbl.exists():
                print(f"[WARN] Missing label for {img.name}, skipping.")
                continue

            shutil.copy(img, DATASET_CLEAN / f"images/{split}" / img.name)
            shutil.copy(lbl, DATASET_CLEAN / f"labels/{split}" / lbl.name)

    copy_split(train_files, "train")
    copy_split(val_files, "val")

    print(f"Total usable images: {n}")
    print(f"Train images: {len(train_files)}")
    print(f"Val images: {len(val_files)}")
    print("NOTE: dataset_clean/test is empty. Add your separate test dataset later.\n")
    print("STEP 3 DONE: dataset_clean/ is ready.\n")


# ---------------------------------------------------------
# RUN ALL STEPS
# ---------------------------------------------------------
if __name__ == "__main__":
    print("\n========== RUNNING DATASET PIPELINE ==========\n")
    step1_match_and_assemble()
    step2_clean_bad_files()
    step3_split_train_val()
    print("🎉 Dataset pipeline complete! Your training data is ready for YOLOv7.\n")
