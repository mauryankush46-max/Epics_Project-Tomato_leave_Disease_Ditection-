import os
from pathlib import Path
import torch
import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def setup_gpu():
    """
    Checks if an NVIDIA GPU is available and prepares it for training.
    """
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[GPU Found] Using: {gpu_name} ({vram:.1f} GB VRAM)")
        # Empty any lingering cached memory
        torch.cuda.empty_cache()
        return 0  # GPU device ID
    else:
        print("[!] No GPU found. Falling back to CPU (training will be slower).")
        return "cpu"


def get_dataset_config(data_folder=None):
    """
    Looks for data.yaml inside yolo11_data.
    If it's already there (e.g., from Roboflow), we use it directly.
    If missing, we create a clean one matching the 80% train / 20% val split.
    """
    if data_folder is None:
        data_folder = str(PROJECT_ROOT / "yolo11_data")
    yaml_file = os.path.join(data_folder, "data.yaml")
    
    if os.path.exists(yaml_file):
        print(f"[+] Dataset configuration found at: {yaml_file}")
        return yaml_file
    
    # If data.yaml does not exist, let's write a simple one
    print(f"[*] No data.yaml found in '{data_folder}', creating one automatically...")
    
    # Get absolute path with forward slashes for cross-platform compatibility
    abs_root = os.path.abspath(data_folder).replace("\\", "/")
    
    # Standard YOLO directory structure
    train_dir = "train/images" if os.path.isdir(os.path.join(data_folder, "train", "images")) else "train"
    val_dir = "valid/images" if os.path.isdir(os.path.join(data_folder, "valid", "images")) else "valid"
    
    config = {
        "path": abs_root,
        "train": train_dir,
        "val": val_dir,
        "names": {0: "leaf"}
    }
    
    with open(yaml_file, "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
        
    print(f"[+] Successfully generated: {yaml_file}")
    return yaml_file


def main():
    print("\n" + "=" * 60)
    print("      YOLO11n Leaf Detector Training (Paper Exact Setup)")
    print("=" * 60)
    
    # 1. Detect and setup the hardware
    device = setup_gpu()
    
    # 2. Verify dataset settings
    data_yaml = get_dataset_config(str(PROJECT_ROOT / "yolo11_data"))
    
    # 3. Load YOLO11 Nano base weights (from the paper)
    print("\n[*] Loading pretrained YOLO11n weights...")
    model = YOLO(str(PROJECT_ROOT / "yolo11n.pt"))
    
    # 4. Start training with the paper's exact hyperparameter settings
    print("\n[*] Launching training for 50 epochs...")
    print("    - Architecture  : YOLO11 Nano (2.6M params)")
    print("    - Resolution    : 640 x 640")
    print("    - Batch size    : 16")
    print("    - Optimizer     : SGD (momentum=0.937, weight_decay=0.0005)")
    print("    - Learning rate : 0.01 with Cosine Decay")
    print("    - Device        : GPU" if device == 0 else "    - Device : CPU")
    print("=" * 60 + "\n")
    
    model.train(
        data=data_yaml,
        epochs=50,                  # Exactly 50 epochs
        imgsz=640,                  # 640x640 resolution
        batch=8,                   # Batch size of 8
        cache=True,                 # Keeps images in RAM (fast loading)
        optimizer="SGD",            # Stochastic Gradient Descent
        momentum=0.937,             # Momentum 0.937
        weight_decay=0.0005,        # Weight decay 0.0005
        lr0=0.01,                   # Initial learning rate 0.01
        cos_lr=True,                # Cosine learning rate decay schedule
        device=device,              # Automatically uses your RTX 4050 GPU
        workers=2,                  # Safe number of background data workers for Windows
        project=str(PROJECT_ROOT / "leaf_training_runs"),
        name="yolo11n_leaf_detector",
        save=True,
        verbose=True
    )
    
    print("\n" + "=" * 60)
    print("[+] Training completed successfully!")
    print("[+] Your best trained model weights are saved at:")
    print(f"    {PROJECT_ROOT / 'leaf_training_runs' / 'yolo11n_leaf_detector' / 'weights' / 'best.pt'}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()