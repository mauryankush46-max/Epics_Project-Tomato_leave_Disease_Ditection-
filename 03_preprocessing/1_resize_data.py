import os
import cv2
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Base input folder (checks 'sam2_segmented_data' first, falls back to 'data')
_SAM2_DIR = PROJECT_ROOT / "sam2_segmented_data"
BASE_INPUT_DIR = str(_SAM2_DIR if _SAM2_DIR.exists() else PROJECT_ROOT / "data")
BASE_OUTPUT_DIR = str(PROJECT_ROOT / "1_resized_data")
SPLITS = ["train", "test", "test1"]
TARGET_SIZE = (224, 224)

def resize_split(split_name):
    input_path = Path(BASE_INPUT_DIR) / split_name
    output_path = Path(BASE_OUTPUT_DIR) / split_name
    
    if not input_path.exists():
        print(f"[-] Directory '{input_path}' not found, skipping.")
        return 0

    output_path.mkdir(parents=True, exist_ok=True)
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = [p for p in input_path.rglob("*") if p.suffix.lower() in valid_exts]
    
    print(f"[*] Processing '{split_name}': {len(images)} images found in '{input_path}'")

    count = 0
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        # Resize to fixed 224x224 resolution using INTER_AREA for optimal downsampling
        resized_img = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_AREA)

        # Preserve the exact class subfolder structure
        rel_path = img_path.relative_to(input_path)
        dest_path = output_path / rel_path
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(dest_path), resized_img)
        count += 1

    print(f"[+] Completed '{split_name}': {count} images saved to '{output_path}'\n")
    return count


def main():
    print("=" * 65)
    print("STEP 1: RESIZING ALL SPLITS (train, test, test1) TO 224x224 PIXELS")
    print("=" * 65)
    print(f"Input base directory  : {BASE_INPUT_DIR}")
    print(f"Output base directory : {BASE_OUTPUT_DIR}\n")

    total_resized = 0
    for split in SPLITS:
        total_resized += resize_split(split)

    print("=" * 65)
    print(f"[+] ALL RESIZING COMPLETE! Total images processed: {total_resized}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()