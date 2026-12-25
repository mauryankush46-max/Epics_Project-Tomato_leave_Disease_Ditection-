import os
import cv2
import random
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FOLDER = str(PROJECT_ROOT / "2_normalized_data" / "train")
OUTPUT_FOLDER = str(PROJECT_ROOT / "3_augmented_data" / "train")

def apply_flipping(img):
    # 0 = vertical, 1 = horizontal, -1 = both
    flip_code = random.choice([0, 1, -1])
    return cv2.flip(img, flip_code)

def apply_rotation(img):
    # Random angle between -30 and +30 degrees
    angle = random.choice([-30, -15, 15, 30, 90, 180])
    h, w = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(img, matrix, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

def apply_brightness(img):
    # Scale brightness by 0.8x to 1.2x
    factor = random.uniform(0.8, 1.2)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

def augment_dataset():
    print("=" * 60)
    print("STEP 3: DATA AUGMENTATION (FLIP, ROTATE, BRIGHTNESS)")
    print("=" * 60)

    input_path = Path(INPUT_FOLDER)
    output_path = Path(OUTPUT_FOLDER)
    output_path.mkdir(parents=True, exist_ok=True)

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = [p for p in input_path.rglob("*") if p.suffix.lower() in valid_exts]

    print(f"[*] Found {len(images)} base images in '{INPUT_FOLDER}'")
    total_saved = 0

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        rel_path = img_path.relative_to(input_path)
        class_dir = output_path / rel_path.parent
        class_dir.mkdir(parents=True, exist_ok=True)
        stem = img_path.stem

        # 1. Save original
        cv2.imwrite(str(class_dir / f"{stem}.png"), img)
        total_saved += 1

        # 2. Save flipped variation
        cv2.imwrite(str(class_dir / f"{stem}_flip.png"), apply_flipping(img))
        total_saved += 1

        # 3. Save rotated variation
        cv2.imwrite(str(class_dir / f"{stem}_rot.png"), apply_rotation(img))
        total_saved += 1

        # 4. Save brightness variation
        cv2.imwrite(str(class_dir / f"{stem}_bright.png"), apply_brightness(img))
        total_saved += 1

    print(f"[+] Augmentation complete: {total_saved} images saved to '{OUTPUT_FOLDER}'\n")

if __name__ == "__main__":
    augment_dataset()