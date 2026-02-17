print("Script started...")
import os
import random
import shutil
from pathlib import Path

random.seed(42)

# Paths (edit only if your folder names differ)
BASE = Path("data/mri")
AUG = BASE / "AugmentedAlzheimerDataset"
ORG = BASE / "OriginalDataset"
OUT = BASE / "processed_3class"

# Kaggle 4-class -> Your 3-class
MAP = {
    "NonDemented": "CN",
    "VeryMildDemented": "MCI",
    "MildDemented": "AD",
    "ModerateDemented": "AD",
}

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

def list_images(folder: Path):
    return [p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT]

def ensure_dirs():
    for split in ["train", "val", "test"]:
        for cls in ["CN", "MCI", "AD"]:
            (OUT / split / cls).mkdir(parents=True, exist_ok=True)

def safe_copy(src: Path, dst_dir: Path, prefix: str):
    dst = dst_dir / f"{prefix}_{src.name}"
    shutil.copy2(src, dst)

def copy_train_from_augmented():
    for src_cls, tgt_cls in MAP.items():
        src_folder = AUG / src_cls
        imgs = list_images(src_folder)
        for img in imgs:
            safe_copy(img, OUT / "train" / tgt_cls, prefix=f"aug_{src_cls}")

def split_original_to_val_test(val_ratio=0.5):
    # val_ratio=0.5 means original data is split 50/50 into val & test
    for src_cls, tgt_cls in MAP.items():
        src_folder = ORG / src_cls
        imgs = list_images(src_folder)
        random.shuffle(imgs)

        cut = int(len(imgs) * val_ratio)
        val_imgs = imgs[:cut]
        test_imgs = imgs[cut:]

        for img in val_imgs:
            safe_copy(img, OUT / "val" / tgt_cls, prefix=f"org_{src_cls}")

        for img in test_imgs:
            safe_copy(img, OUT / "test" / tgt_cls, prefix=f"org_{src_cls}")

def count_summary():
    print("\n✅ Final counts:")
    for split in ["train", "val", "test"]:
        for cls in ["CN", "MCI", "AD"]:
            n = len(list_images(OUT / split / cls))
            print(f"{split:5}  {cls:3}  {n}")

if __name__ == "__main__":
    ensure_dirs()
    print("Copying TRAIN from Augmented dataset...")
    copy_train_from_augmented()

    print("Splitting Original dataset into VAL and TEST...")
    split_original_to_val_test(val_ratio=0.5)

    count_summary()
    print("\nDone ✅ Dataset prepared at:", OUT)