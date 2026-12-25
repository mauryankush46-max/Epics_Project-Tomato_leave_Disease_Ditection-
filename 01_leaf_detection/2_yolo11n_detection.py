import os
import cv2
import torch
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ==========================================
# 1. SETUP HARDWARE (RTX 4050 GPU)
# ==========================================
def setup_device():
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[GPU Active] Using {gpu_name} for high-speed inference.")
        torch.cuda.empty_cache()
        return 0
    else:
        print("[!] No GPU detected, running on CPU.")
        return "cpu"

DEVICE = setup_device()

# ==========================================
# 2. LOCATE TRAINED YOLO11n WEIGHTS
# ==========================================
def find_yolo11n_weights(specified_path=None):
    """
    Finds your trained YOLO11n weights automatically across common Ultralytics directories.
    """
    if specified_path and os.path.exists(specified_path):
        return specified_path

    # Common save locations from training scripts
    candidate_paths = [
        str(PROJECT_ROOT / "leaf_training_runs" / "yolo11n_leaf_detector" / "weights" / "best.pt"),
        str(PROJECT_ROOT / "runs" / "detect" / "yolo11n_leaf_detector" / "weights" / "best.pt"),
        str(PROJECT_ROOT / "runs" / "detect" / "train" / "weights" / "best.pt"),
        str(PROJECT_ROOT / "runs_leaf_detect" / "yolo11n_leaf_detector" / "weights" / "best.pt"),
        str(PROJECT_ROOT / "weights" / "best.pt"),
        str(PROJECT_ROOT / "best.pt")
    ]

    for path in candidate_paths:
        if os.path.exists(path):
            print(f"[+] Found trained YOLO11n weights at: '{path}'")
            return path

    # If not found in standard paths, search recursively for any best.pt
    print("[*] Searching for 'best.pt' in project folders...")
    for found in PROJECT_ROOT.rglob("best.pt"):
        print(f"[+] Found weights at: '{found}'")
        return str(found)

    raise FileNotFoundError(
        "Could not find your trained YOLO11n weights! "
        "Please ensure your model finished training and check the path to 'best.pt'."
    )


# ==========================================
# 3. LEAF BOUNDING BOX CROPPING LOGIC
# ==========================================
def crop_leaf_from_image(image, model, conf_threshold=0.25, padding=5):
    """
    Detects leaf bounding boxes and crops the most prominent leaf ROI.
    Adds a small safety padding to preserve leaf tips and margins.
    """
    img_h, img_w = image.shape[:2]

    # Run inference on GPU
    results = model(image, conf=conf_threshold, imgsz=640, device=DEVICE, verbose=False)[0]

    # If no leaf detected, return None (fallback will use original)
    if len(results.boxes) == 0:
        return None

    # Find the largest bounding box (main leaf)
    best_box = None
    max_area = 0

    for box in results.boxes.xyxy:
        x1, y1, x2, y2 = box.cpu().numpy().astype(int)
        area = (x2 - x1) * (y2 - y1)
        if area > max_area:
            max_area = area
            best_box = (x1, y1, x2, y2)

    x1, y1, x2, y2 = best_box

    # Apply padding while keeping coordinates inside image boundaries
    crop_x1 = max(0, x1 - padding)
    crop_y1 = max(0, y1 - padding)
    crop_x2 = min(img_w, x2 + padding)
    crop_y2 = min(img_h, y2 + padding)

    leaf_crop = image[crop_y1:crop_y2, crop_x1:crop_x2]
    return leaf_crop if leaf_crop.size > 0 else None


# ==========================================
# 4. DATASET PROCESSING CONTROLLER
# ==========================================
def process_data_folder(
    input_folder=None,
    output_folder=None,
    custom_model_path=None,
    conf_threshold=0.25
):
    if input_folder is None:
        input_folder = str(PROJECT_ROOT / "data")
    if output_folder is None:
        output_folder = str(PROJECT_ROOT / "data_cropped")
    print("\n" + "=" * 65)
    print("      AUTOMATIC LEAF DETECTION & CROPPING (YOLO11n)")
    print("=" * 65)

    input_path = Path(input_folder)
    if not input_path.exists():
        raise FileNotFoundError(f"Input directory '{input_folder}' does not exist!")

    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)

    # 1. Load trained YOLO11n detector
    model_weights = find_yolo11n_weights(custom_model_path)
    detector = YOLO(model_weights)

    # 2. Collect image files
    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_files = [f for f in input_path.rglob("*") if f.suffix.lower() in valid_extensions]
    total_images = len(image_files)

    print(f"[*] Found {total_images} images in '{input_folder}'")
    print(f"[*] Output destination: '{output_folder}'")
    print("-" * 65)

    cropped_count = 0
    fallback_count = 0

    for idx, img_file in enumerate(image_files, 1):
        img = cv2.imread(str(img_file))
        if img is None:
            continue

        # Recreate exact subfolder structure in output directory
        rel_path = img_file.relative_to(input_path)
        dest_file = output_path / rel_path
        dest_file.parent.mkdir(parents=True, exist_ok=True)

        # Detect and crop
        leaf_crop = crop_leaf_from_image(img, detector, conf_threshold=conf_threshold)

        if leaf_crop is not None:
            cv2.imwrite(str(dest_file), leaf_crop)
            cropped_count += 1
        else:
            # Fallback: Save original image if no leaf detected
            cv2.imwrite(str(dest_file), img)
            fallback_count += 1

        # Progress update every 100 images
        if idx % 100 == 0 or idx == total_images:
            print(f"[{idx:04d}/{total_images:04d}] Processed... ({cropped_count} cropped, {fallback_count} full fallback)")

    print("\n" + "=" * 65)
    print("[+] LEAF CROPPING COMPLETE!")
    print(f"    - Total images   : {total_images}")
    print(f"    - Clean crops    : {cropped_count}")
    print(f"    - Full fallbacks : {fallback_count}")
    print(f"    - Output folder  : '{output_folder}'")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    process_data_folder(
        input_folder=str(PROJECT_ROOT / "data"),
        output_folder=str(PROJECT_ROOT / "data_cropped"),
        custom_model_path=None,   # Auto-detects your trained weights
        conf_threshold=0.25       # Minimum detection confidence
    )