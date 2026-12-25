import os
import cv2
import random
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FOLDER = str(PROJECT_ROOT / "3_augmented_data" / "train")
OUTPUT_FOLDER = str(PROJECT_ROOT / "4_balanced_data" / "train")

def augment_one(img):
    """Generates a random geometric variation for balancing underrepresented classes."""
    if random.random() > 0.5:
        img = cv2.flip(img, 1)
    angle = random.choice([-20, -10, 10, 20])
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

def balance_dataset():
    print("=" * 60)
    print("STEP 4: CLASS BALANCING")
    print("=" * 60)

    input_path = Path(INPUT_FOLDER)
    output_path = Path(OUTPUT_FOLDER)
    output_path.mkdir(parents=True, exist_ok=True)

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    class_dirs = [d for d in input_path.iterdir() if d.is_dir()]

    # Count images per class
    class_counts = {}
    for c_dir in class_dirs:
        imgs = [f for f in c_dir.iterdir() if f.suffix.lower() in valid_exts]
        class_counts[c_dir.name] = len(imgs)

    target_count = max(class_counts.values())
    print(f"[*] Target balance count per class: {target_count} images\n")

    for c_dir in class_dirs:
        c_name = c_dir.name
        dest_class_dir = output_path / c_name
        dest_class_dir.mkdir(parents=True, exist_ok=True)

        imgs = [f for f in c_dir.iterdir() if f.suffix.lower() in valid_exts]
        print(f"    - Balancing '{c_name}': {len(imgs)} -> {target_count}")

        # Copy existing images first
        for img_p in imgs:
            img = cv2.imread(str(img_p))
            cv2.imwrite(str(dest_class_dir / img_p.name), img)

        # Generate extra images for underrepresented classes
        needed = target_count - len(imgs)
        idx = 0
        while needed > 0:
            src_p = random.choice(imgs)
            img = cv2.imread(str(src_p))
            aug_img = augment_one(img)
            new_name = f"bal_{idx}_{src_p.name}"
            cv2.imwrite(str(dest_class_dir / new_name), aug_img)
            needed -= 1
            idx += 1

    print(f"\n[+] Data balancing complete! All classes balanced to {target_count} images.")
    print(f"[+] Output saved to '{OUTPUT_FOLDER}'\n")

if __name__ == "__main__":
    balance_dataset()