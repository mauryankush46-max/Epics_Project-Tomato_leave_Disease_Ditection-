import os
import cv2
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

BASE_INPUT_DIR = str(PROJECT_ROOT / "1_resized_data")
BASE_OUTPUT_DIR = str(PROJECT_ROOT / "2_normalized_data")
SPLITS = ["train", "test", "test1"]

def normalize_leaf_pixels(img):
    """
    Normalizes the dynamic range across leaf pixels.
    Preserves the pure black SAM background [0, 0, 0].
    """
    # Create mask for non-background pixels
    mask = (img > 0).any(axis=2)
    if not mask.any():
        return img  # Entirely black image, return as-is
    
    norm_img = img.astype(np.float32)
    for c in range(3):
        channel = norm_img[:, :, c]
        leaf_pixels = channel[mask]
        if len(leaf_pixels) > 0 and leaf_pixels.max() > leaf_pixels.min():
            min_val = leaf_pixels.min()
            max_val = leaf_pixels.max()
            channel[mask] = (leaf_pixels - min_val) / (max_val - min_val) * 255.0
            norm_img[:, :, c] = channel

    return np.clip(norm_img, 0, 255).astype(np.uint8)


def normalize_split(split_name):
    input_path = Path(BASE_INPUT_DIR) / split_name
    output_path = Path(BASE_OUTPUT_DIR) / split_name

    if not input_path.exists():
        print(f"[-] Directory '{input_path}' not found, skipping.")
        return 0

    output_path.mkdir(parents=True, exist_ok=True)
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = [p for p in input_path.rglob("*") if p.suffix.lower() in valid_exts]

    print(f"[*] Normalizing '{split_name}': {len(images)} images in '{input_path}'")

    count = 0
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        normalized = normalize_leaf_pixels(img)

        # Preserve the exact class subfolder structure
        rel_path = img_path.relative_to(input_path)
        dest_path = output_path / rel_path
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(dest_path), normalized)
        count += 1

    print(f"[+] Completed '{split_name}': {count} images saved to '{output_path}'\n")
    return count


def main():
    print("=" * 65)
    print("STEP 2: NORMALIZING ALL SPLITS (train, test, test1)")
    print("=" * 65)
    print(f"Input base directory  : {BASE_INPUT_DIR}")
    print(f"Output base directory : {BASE_OUTPUT_DIR}\n")

    total_normalized = 0
    for split in SPLITS:
        total_normalized += normalize_split(split)

    print("=" * 65)
    print(f"[+] ALL NORMALIZATION COMPLETE! Total images processed: {total_normalized}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()