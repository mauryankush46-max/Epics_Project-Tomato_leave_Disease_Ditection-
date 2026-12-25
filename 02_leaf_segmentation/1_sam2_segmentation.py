import os
from pathlib import Path
import cv2
import numpy as np
from ultralytics import SAM
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def segment_leaves_with_sam2(
    input_folder=None, 
    output_folder=None, 
    model_name=None
):
    if input_folder is None:
        input_folder = str(PROJECT_ROOT / "data_cropped")
    if output_folder is None:
        output_folder = str(PROJECT_ROOT / "sam2_segmented_data")
    if model_name is None:
        model_name = str(PROJECT_ROOT / "sam2_b.pt")
    print(f"Loading SAM 2 ({model_name}) on GPU...\n")
    model = SAM(model_name)

    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif')
    target_splits = ["train", "test", "test1"]

    total_images = 0
    segmented_images = 0

    for split in target_splits:
        split_path = os.path.join(input_folder, split)
        if not os.path.isdir(split_path):
            continue

        print(f"Processing '{split}' folder...")

        for current_root, _, filenames in os.walk(split_path):
            images = [f for f in filenames if f.lower().endswith(valid_extensions)]
            if not images:
                continue

            rel_path = os.path.relpath(current_root, input_folder)
            save_directory = os.path.join(output_folder, rel_path)
            os.makedirs(save_directory, exist_ok=True)

            for filename in tqdm(images, desc=f"  -> {rel_path}"):
                image_path = os.path.join(current_root, filename)
                output_path = os.path.join(save_directory, filename)

                image = cv2.imread(image_path)
                if image is None:
                    continue

                h, w = image.shape[:2]
                total_images += 1

                # 1. Prompt SAM with center point as FOREGROUND (label=1)
                # Since YOLO cropped the leaf, the center (w/2, h/2) is always the leaf!
                center_point = [[w // 2, h // 2]]
                results = model.predict(
                    source=image_path,
                    device=0,
                    points=center_point,
                    labels=[1],  # 1 = Foreground leaf
                    verbose=False
                )

                if results[0].masks is not None and len(results[0].masks) > 0:
                    raw_masks = results[0].masks.data.cpu().numpy()
                    combined_mask = np.any(raw_masks, axis=0).astype(np.uint8) * 255
                    binary_mask = cv2.resize(combined_mask, (w, h), interpolation=cv2.INTER_NEAREST)

                    # 2. AUTO-INVERSION CHECK:
                    # In any cropped leaf, the 4 outer corners are ALWAYS background.
                    # If the corners are white (255), the mask is inverted, so we flip it!
                    corners = [binary_mask[0, 0], binary_mask[0, -1], binary_mask[-1, 0], binary_mask[-1, -1]]
                    if sum(corners) > 255 * 2:  # Majority of corners are white
                        binary_mask = cv2.bitwise_not(binary_mask)

                    # 3. Apply bitwise AND:
                    # Leaf gets 100% original color/texture, background becomes pure black [0, 0, 0]
                    clean_leaf = cv2.bitwise_and(image, image, mask=binary_mask)
                    cv2.imwrite(output_path, clean_leaf)
                    segmented_images += 1
                else:
                    cv2.imwrite(output_path, image)

        print()

    print("All done!")
    print(f"  - Saved to        : '{output_folder}'")
    print(f"  - Total processed : {total_images}")
    print(f"  - Cleanly masked  : {segmented_images}")


if __name__ == "__main__":
    segment_leaves_with_sam2(
        input_folder=str(PROJECT_ROOT / "data_cropped"),
        output_folder=str(PROJECT_ROOT / "sam2_segmented_data"),
        model_name=str(PROJECT_ROOT / "sam2_b.pt")
    )