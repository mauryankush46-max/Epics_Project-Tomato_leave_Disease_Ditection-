# import os
# import time
# import torch
# import torch.nn as nn
# from torchvision import datasets, transforms, models
# from torch.utils.data import DataLoader

# # ==========================================
# # 1. SETUP HARDWARE WITH SPEED OPTIMIZATIONS
# # ==========================================
# def setup_device():
#     if torch.cuda.is_available():
#         gpu_name = torch.cuda.get_device_name(0)
#         vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
#         print(f"[GPU Active] Using {gpu_name} ({vram:.1f} GB VRAM)")
        
#         # Enable cuDNN benchmark for fastest hardware kernels on RTX 4050
#         torch.backends.cudnn.benchmark = True
#         torch.cuda.empty_cache()
#         return torch.device("cuda:0")
#     else:
#         print("[!] No GPU detected, running on CPU.")
#         return torch.device("cpu")

# DEVICE = setup_device()

# # ==========================================
# # 2. HYPERPARAMETERS
# # ==========================================
# TRAIN_DIR = "4_balanced_data/train"
# MODEL_SAVE_DIR = "model"
# MODEL_SAVE_PATH = os.path.join(MODEL_SAVE_DIR, "convnext_small_best.pth")
# CLASSES_SAVE_PATH = os.path.join(MODEL_SAVE_DIR, "convnext_class_names.txt")

# INPUT_SIZE = (64, 64)
# BATCH_SIZE = 64
# LEARNING_RATE = 3e-4
# WEIGHT_DECAY = 1e-4
# EPOCHS = 50
# WARMUP_EPOCHS = 5


# # ==========================================
# # 3. BUILD CONVNEXT-SMALL
# # ==========================================
# def build_custom_convnext_small(num_classes=9):
#     model = models.convnext_small(weights=models.ConvNeXt_Small_Weights.DEFAULT)
    
#     in_features = model.classifier[2].in_features
#     model.classifier[2] = nn.Sequential(
#         nn.Dropout(p=0.3),
#         nn.Linear(in_features, num_classes)
#     )
#     # Convert to channels_last for maximum RTX 40-series throughput
#     return model.to(DEVICE, memory_format=torch.channels_last)


# # ==========================================
# # 4. FAST DATA LOADING
# # ==========================================
# def load_training_data():
#     data_transform = transforms.Compose([
#         transforms.Resize(INPUT_SIZE),
#         transforms.ToTensor()
#     ])

#     if not os.path.exists(TRAIN_DIR):
#         raise FileNotFoundError(f"Training folder '{TRAIN_DIR}' not found!")

#     train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=data_transform)
#     class_names = train_dataset.classes
#     num_classes = len(class_names)

#     print(f"\n[*] Training data loaded from: '{TRAIN_DIR}'")
#     print(f"[*] Total training images    : {len(train_dataset)}")
#     print(f"[*] Detected {num_classes} classes       : {class_names}")

#     train_loader = DataLoader(
#         train_dataset,
#         batch_size=BATCH_SIZE,
#         shuffle=True,
#         num_workers=2,
#         pin_memory=True if torch.cuda.is_available() else False
#     )

#     return train_loader, class_names


# # ==========================================
# # 5. TURBO-CHARGED TRAINING LOOP (AMP FP16)
# # ==========================================
# def main():
#     print("\n" + "=" * 65)
#     print("   CONVNEXT-SMALL FAST TRAINING (TENSOR CORES + AMP ENABLED)")
#     print("=" * 65)
#     print(f"Architecture     : ConvNeXt-Small (50M params)")
#     print(f"Hardware Accel   : NVIDIA Tensor Cores (Automatic Mixed Precision FP16)")
#     print(f"Input size       : {INPUT_SIZE[0]} x {INPUT_SIZE[1]} RGB")
#     print(f"Batch size       : {BATCH_SIZE}")
#     print(f"Total epochs     : {EPOCHS}")
#     print(f"Save destination : {MODEL_SAVE_PATH}")
#     print("=" * 65)

#     os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
#     train_loader, class_names = load_training_data()

#     with open(CLASSES_SAVE_PATH, "w") as f:
#         for c in class_names:
#             f.write(f"{c}\n")

#     model = build_custom_convnext_small(num_classes=len(class_names))
#     criterion = nn.CrossEntropyLoss()

#     optimizer = torch.optim.AdamW(
#         model.parameters(),
#         lr=LEARNING_RATE,
#         weight_decay=WEIGHT_DECAY
#     )

#     # Gradient Scaler for Mixed Precision FP16
#     scaler = torch.amp.GradScaler('cuda') if torch.cuda.is_available() else None

#     # Warm-up + Cosine Decay
#     warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
#         optimizer, start_factor=0.1, total_iters=WARMUP_EPOCHS
#     )
#     cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
#         optimizer, T_max=EPOCHS - WARMUP_EPOCHS, eta_min=1e-6
#     )
#     scheduler = torch.optim.lr_scheduler.SequentialLR(
#         optimizer,
#         schedulers=[warmup_scheduler, cosine_scheduler],
#         milestones=[WARMUP_EPOCHS]
#     )

#     best_loss = float("inf")
#     best_acc = 0.0

#     for epoch in range(1, EPOCHS + 1):
#         epoch_start = time.time()
        
#         model.train()
#         running_loss, running_correct, total_samples = 0.0, 0, 0

#         for images, labels in train_loader:
#             images = images.to(DEVICE, memory_format=torch.channels_last, non_blocking=True)
#             labels = labels.to(DEVICE, non_blocking=True)

#             optimizer.zero_grad(set_to_none=True)

#             # --- TENSOR CORE MIXED PRECISION FORWARD & BACKWARD ---
#             if scaler is not None:
#                 with torch.amp.autocast('cuda'):
#                     outputs = model(images)
#                     loss = criterion(outputs, labels)

#                 scaler.scale(loss).backward()
#                 scaler.step(optimizer)
#                 scaler.update()
#             else:
#                 outputs = model(images)
#                 loss = criterion(outputs, labels)
#                 loss.backward()
#                 optimizer.step()

#             running_loss += loss.item() * images.size(0)
#             _, preds = torch.max(outputs, 1)
#             running_correct += (preds == labels).sum().item()
#             total_samples += labels.size(0)

#         scheduler.step()

#         epoch_loss = running_loss / total_samples
#         epoch_acc = (running_correct / total_samples) * 100.0
#         current_lr = optimizer.param_groups[0]["lr"]
#         epoch_time = time.time() - epoch_start

#         print(f"Epoch [{epoch:02d}/{EPOCHS}] ({epoch_time:.1f}s) | "
#               f"Loss: {epoch_loss:.4f} | "
#               f"Accuracy: {epoch_acc:.2f}% | "
#               f"LR: {current_lr:.6f}", end="")

#         if epoch_loss < best_loss or epoch_acc > best_acc:
#             if epoch_loss < best_loss:
#                 best_loss = epoch_loss
#             if epoch_acc > best_acc:
#                 best_acc = epoch_acc

#             torch.save({
#                 "epoch": epoch,
#                 "arch": "convnext_small",
#                 "model_state_dict": model.state_dict(),
#                 "train_acc": epoch_acc,
#                 "train_loss": epoch_loss,
#                 "class_names": class_names
#             }, MODEL_SAVE_PATH)
#             print(" -> [BEST MODEL SAVED]")
#         else:
#             print()

#     print("\n" + "=" * 65)
#     print("[+] FULL TRAINING COMPLETE!")
#     print(f"[+] Final Training Accuracy  : {best_acc:.2f}%")
#     print(f"[+] Lowest Training Loss     : {best_loss:.4f}")
#     print(f"[+] Saved Weights Location   : {MODEL_SAVE_PATH}")
#     print("=" * 65 + "\n")


# if __name__ == "__main__":
#     main()


# import os
# import time
# import torch
# import torch.nn as nn
# from torchvision import datasets, transforms, models
# from torch.utils.data import DataLoader

# # ==========================================
# # 1. HARDWARE SETUP
# # ==========================================
# def setup_hardware():
#     if torch.cuda.is_available():
#         torch.backends.cudnn.benchmark = True
#         return torch.device("cuda:0")
#     else:
#         return torch.device("cpu")

# DEVICE = setup_hardware()

# # ==========================================
# # 2. DEDICATED SAVE PATHS (PROTECTS RESNET)
# # ==========================================
# TRAIN_DIR = "4_balanced_data/train"
# MODEL_SAVE_DIR = "model"

# MODEL_SAVE_PATH = os.path.join(MODEL_SAVE_DIR, "convnext_small_224_best.pth")
# CLASS_NAMES_FILE = os.path.join(MODEL_SAVE_DIR, "convnext_small_class_names.txt")

# INPUT_SIZE = (224, 224)
# BATCH_SIZE = 32         # 32 cuts batches in half (Safe for 6GB VRAM with AMP)
# LEARNING_RATE = 3e-4
# WEIGHT_DECAY = 1e-4
# EPOCHS = 20
# WARMUP_EPOCHS = 3


# # ==========================================
# # 3. BUILD CONVNEXT-SMALL ARCHITECTURE
# # ==========================================
# def build_convnext_small(num_classes=9):
#     model = models.convnext_small(weights=models.ConvNeXt_Small_Weights.DEFAULT)
#     in_features = model.classifier[2].in_features
#     model.classifier[2] = nn.Sequential(
#         nn.Dropout(p=0.3),
#         nn.Linear(in_features, num_classes)
#     )
#     return model.to(DEVICE)


# # ==========================================
# # 4. FAST DATA LOADING
# # ==========================================
# def load_data():
#     transform = transforms.Compose([
#         transforms.Resize(INPUT_SIZE),
#         transforms.ToTensor()
#     ])

#     if not os.path.exists(TRAIN_DIR):
#         raise FileNotFoundError(f"Training directory '{TRAIN_DIR}' not found!")

#     dataset = datasets.ImageFolder(TRAIN_DIR, transform=transform)
#     class_names = dataset.classes
#     print(f"[*] Loaded {len(dataset)} training images across {len(class_names)} classes.")

#     loader = DataLoader(
#         dataset,
#         batch_size=BATCH_SIZE,
#         shuffle=True,
#         num_workers=2,
#         pin_memory=True if torch.cuda.is_available() else False,
#         persistent_workers=True if torch.cuda.is_available() else False
#     )
#     return loader, class_names


# # ==========================================
# # 5. TURBO-CHARGED TRAINING LOOP (AMP FP16 + AUTO-RESUME)
# # ==========================================
# def main():
#     print("\n" + "=" * 65)
#     print("      CONVNEXT-SMALL FAST TRAINING (TENSOR CORES + RESUME)")
#     print("=" * 65)

#     if torch.cuda.is_available():
#         gpu_name = torch.cuda.get_device_name(0)
#         vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
#         print(f"[GPU Active]     : {gpu_name} ({vram:.1f} GB VRAM)")
#     else:
#         print("[!] Hardware     : Running on CPU")

#     print(f"Architecture     : ConvNeXt-Small")
#     print(f"Resolution       : {INPUT_SIZE[0]} x {INPUT_SIZE[1]}")
#     print(f"Batch size       : {BATCH_SIZE}")
#     print(f"Mixed Precision  : FP16 AMP Enabled")
#     print(f"Target epochs    : {EPOCHS}")
#     print(f"Save destination : {MODEL_SAVE_PATH}")
#     print("=" * 65)

#     os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
#     train_loader, class_names = load_data()

#     # Save class names under separate file
#     with open(CLASS_NAMES_FILE, "w") as f:
#         for c in class_names:
#             f.write(f"{c}\n")

#     model = build_convnext_small(num_classes=len(class_names))
#     criterion = nn.CrossEntropyLoss()

#     optimizer = torch.optim.AdamW(
#         model.parameters(),
#         lr=LEARNING_RATE,
#         weight_decay=WEIGHT_DECAY
#     )

#     scaler = torch.amp.GradScaler('cuda') if torch.cuda.is_available() else None

#     warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=WARMUP_EPOCHS)
#     cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS - WARMUP_EPOCHS, eta_min=1e-6)
#     scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], [WARMUP_EPOCHS])

#     # ==========================================
#     # AUTO-RESUME ENGINE
#     # ==========================================
#     start_epoch = 1
#     best_loss = float("inf")
#     best_acc = 0.0

#     if os.path.exists(MODEL_SAVE_PATH):
#         print(f"\n[*] Found existing checkpoint: '{MODEL_SAVE_PATH}'")
#         try:
#             checkpoint = torch.load(MODEL_SAVE_PATH, map_location=DEVICE)
            
#             # 1. Restore Model Weights
#             if "model_state_dict" in checkpoint:
#                 model.load_state_dict(checkpoint["model_state_dict"])
#             else:
#                 model.load_state_dict(checkpoint)

#             # 2. Restore Optimizer State
#             if "optimizer_state_dict" in checkpoint:
#                 optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

#             # 3. Restore Scheduler State
#             if "scheduler_state_dict" in checkpoint:
#                 scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

#             # 4. Restore Scaler State
#             if scaler is not None and "scaler_state_dict" in checkpoint and checkpoint["scaler_state_dict"] is not None:
#                 scaler.load_state_dict(checkpoint["scaler_state_dict"])

#             saved_epoch = checkpoint.get("epoch", 0)
#             best_acc = checkpoint.get("train_acc", 0.0)
#             best_loss = checkpoint.get("train_loss", float("inf"))
#             start_epoch = saved_epoch + 1

#             print(f"[+] Successfully loaded checkpoint from completed Epoch {saved_epoch}!")
#             print(f"[+] Record so far -> Best Acc: {best_acc:.2f}% | Lowest Loss: {best_loss:.4f}")
#             print(f"[+] Resuming training directly from Epoch {start_epoch} of {EPOCHS}...\n")
#         except Exception as e:
#             print(f"[!] Warning: Could not restore checkpoint ({e}). Starting fresh from Epoch 1.\n")
#             start_epoch = 1
#     else:
#         print("[*] No existing checkpoint found. Starting fresh from Epoch 1.\n")

#     if start_epoch > EPOCHS:
#         print(f"[+] Model has already completed all {EPOCHS} epochs! Training is done.")
#         return

#     total_batches = len(train_loader)
#     print(f"[*] Launching training loop from Epoch {start_epoch} to {EPOCHS}...\n")

#     for epoch in range(start_epoch, EPOCHS + 1):
#         epoch_start = time.time()
#         model.train()
#         running_loss, running_correct, total = 0.0, 0, 0

#         for batch_idx, (images, labels) in enumerate(train_loader, 1):
#             images = images.to(DEVICE, non_blocking=True)
#             labels = labels.to(DEVICE, non_blocking=True)

#             optimizer.zero_grad(set_to_none=True)

#             # --- TENSOR CORE FP16 FORWARD & BACKWARD ---
#             if scaler is not None:
#                 with torch.amp.autocast('cuda'):
#                     outputs = model(images)
#                     loss = criterion(outputs, labels)

#                 scaler.scale(loss).backward()
#                 scaler.step(optimizer)
#                 scaler.update()
#             else:
#                 outputs = model(images)
#                 loss = criterion(outputs, labels)
#                 loss.backward()
#                 optimizer.step()

#             running_loss += loss.item() * images.size(0)
#             _, preds = torch.max(outputs, 1)
#             running_correct += (preds == labels).sum().item()
#             total += labels.size(0)

#             # Heartbeat print every 1000 batches so you know it is actively working
#             if batch_idx % 1000 == 0 or batch_idx == total_batches:
#                 current_batch_acc = (running_correct / total) * 100.0
#                 print(f"  [Epoch {epoch:02d} | Batch {batch_idx:04d}/{total_batches}] "
#                       f"Batch Loss: {loss.item():.4f} | Running Acc: {current_batch_acc:.2f}%")

#         scheduler.step()

#         epoch_loss = running_loss / total
#         epoch_acc = (running_correct / total) * 100.0
#         current_lr = optimizer.param_groups[0]["lr"]
#         epoch_time = time.time() - epoch_start

#         print(f"\n>> Epoch [{epoch:02d}/{EPOCHS}] ({epoch_time:.1f}s) | "
#               f"Loss: {epoch_loss:.4f} | "
#               f"Acc: {epoch_acc:.2f}% | "
#               f"LR: {current_lr:.6f}", end="")

#         # Save checkpoint if accuracy improves or loss drops
#         if epoch_loss < best_loss or epoch_acc > best_acc:
#             if epoch_loss < best_loss:
#                 best_loss = epoch_loss
#             if epoch_acc > best_acc:
#                 best_acc = epoch_acc

#             torch.save({
#                 "epoch": epoch,
#                 "arch": "convnext_small",
#                 "model_state_dict": model.state_dict(),
#                 "optimizer_state_dict": optimizer.state_dict(),
#                 "scheduler_state_dict": scheduler.state_dict(),
#                 "scaler_state_dict": scaler.state_dict() if scaler else None,
#                 "train_acc": epoch_acc,
#                 "train_loss": epoch_loss,
#                 "class_names": class_names
#             }, MODEL_SAVE_PATH)
#             print(" -> [BEST MODEL SAVED]\n")
#         else:
#             print("\n")

#     print("\n" + "=" * 65)
#     print(f"[+] CONVNEXT-SMALL TRAINING COMPLETE!")
#     print(f"[+] Final Accuracy  : {best_acc:.2f}%")
#     print(f"[+] Lowest Loss     : {best_loss:.4f}")
#     print(f"[+] Saved To        : {MODEL_SAVE_PATH}")
#     print("=" * 65 + "\n")


# if __name__ == "__main__":
#     main()


import os
import time
import json
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ==========================================
# 1. HARDWARE SETUP
# ==========================================
def setup_hardware():
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda:0")
    else:
        return torch.device("cpu")

DEVICE = setup_hardware()

# ==========================================
# 2. DEDICATED SAVE PATHS & CONFIGURATION
# ==========================================
TRAIN_DIR = str(PROJECT_ROOT / "4_balanced_data" / "train")
VAL_DIR = str(PROJECT_ROOT / "2_normalized_data" / "test")          # Used for validation & fitting curve
MODEL_SAVE_DIR = str(PROJECT_ROOT / "model")

MODEL_SAVE_PATH = os.path.join(MODEL_SAVE_DIR, "convnext_small_224_best.pth")
CLASS_NAMES_FILE = os.path.join(MODEL_SAVE_DIR, "convnext_small_class_names.txt")
HISTORY_JSON_PATH = os.path.join(MODEL_SAVE_DIR, "convnext_training_history.json")
FITTING_GRAPH_PATH = os.path.join(MODEL_SAVE_DIR, "convnext_fitting_curves.png")

INPUT_SIZE = (224, 224)
BATCH_SIZE = 32         # 32 cuts batches in half (Safe for 6GB VRAM with AMP)
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
EPOCHS = 21
WARMUP_EPOCHS = 3


# ==========================================
# 3. BUILD CONVNEXT-SMALL ARCHITECTURE
# ==========================================
def build_convnext_small(num_classes=9):
    model = models.convnext_small(weights=models.ConvNeXt_Small_Weights.DEFAULT)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes)
    )
    return model.to(DEVICE)


# ==========================================
# 4. FAST DATA LOADING (TRAIN + VALIDATION)
# ==========================================
def load_data():
    transform = transforms.Compose([
        transforms.Resize(INPUT_SIZE),
        transforms.ToTensor()
    ])

    if not os.path.exists(TRAIN_DIR):
        raise FileNotFoundError(f"Training directory '{TRAIN_DIR}' not found!")

    train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=transform)
    class_names = train_dataset.classes
    print(f"[*] Loaded {len(train_dataset)} training images across {len(class_names)} classes.")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True if torch.cuda.is_available() else False,
        persistent_workers=True if torch.cuda.is_available() else False
    )

    val_loader = None
    if os.path.exists(VAL_DIR):
        val_dataset = datasets.ImageFolder(VAL_DIR, transform=transform)
        print(f"[*] Loaded {len(val_dataset)} validation images from '{VAL_DIR}'.")
        val_loader = DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=2,
            pin_memory=True if torch.cuda.is_available() else False,
            persistent_workers=True if torch.cuda.is_available() else False
        )
    else:
        print(f"[!] Warning: Validation folder '{VAL_DIR}' not found. Curves will show training metrics only.")

    return train_loader, val_loader, class_names


# ==========================================
# 5. FITTING GRAPH GENERATOR
# ==========================================
def plot_fitting_curves(history, save_path):
    epochs_range = range(1, len(history["train_loss"]) + 1)
    if len(epochs_range) == 0:
        return

    has_val = len(history.get("val_loss", [])) == len(epochs_range)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # 1. Loss Fitting Curve
    ax1.plot(epochs_range, history["train_loss"], "b-o", label="Training Loss", linewidth=2, markersize=4)
    if has_val:
        ax1.plot(epochs_range, history["val_loss"], "r--s", label="Validation Loss", linewidth=2, markersize=4)
    ax1.set_title("Loss Curve (Fitting Diagnostic)", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Loss", fontsize=11, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=10)

    # 2. Accuracy Fitting Curve
    ax2.plot(epochs_range, history["train_acc"], "b-o", label="Training Accuracy", linewidth=2, markersize=4)
    if has_val:
        ax2.plot(epochs_range, history["val_acc"], "g--s", label="Validation Accuracy", linewidth=2, markersize=4)
    ax2.set_title("Accuracy Curve", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
    ax2.set_ylim([0, 105])
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="lower right", fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


# ==========================================
# 6. TURBO-CHARGED TRAINING & VALIDATION LOOP
# ==========================================
def main():
    print("\n" + "=" * 65)
    print("   CONVNEXT-SMALL TRAINING WITH FITTING GRAPH ENGINE")
    print("=" * 65)

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[GPU Active]     : {gpu_name} ({vram:.1f} GB VRAM)")
    else:
        print("[!] Hardware     : Running on CPU")

    print(f"Architecture     : ConvNeXt-Small")
    print(f"Resolution       : {INPUT_SIZE[0]} x {INPUT_SIZE[1]}")
    print(f"Batch size       : {BATCH_SIZE}")
    print(f"Mixed Precision  : FP16 AMP Enabled")
    print(f"Target epochs    : {EPOCHS}")
    print(f"Fitting Graph    : {FITTING_GRAPH_PATH}")
    print("=" * 65)

    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    train_loader, val_loader, class_names = load_data()

    # Save class names
    with open(CLASS_NAMES_FILE, "w") as f:
        for c in class_names:
            f.write(f"{c}\n")

    model = build_convnext_small(num_classes=len(class_names))
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scaler = torch.amp.GradScaler('cuda') if torch.cuda.is_available() else None

    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=WARMUP_EPOCHS)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS - WARMUP_EPOCHS, eta_min=1e-6)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], [WARMUP_EPOCHS])

    # ==========================================
    # AUTO-RESUME ENGINE & HISTORY
    # ==========================================
    start_epoch = 1
    best_loss = float("inf")
    best_acc = 0.0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    if os.path.exists(MODEL_SAVE_PATH):
        print(f"\n[*] Found existing checkpoint: '{MODEL_SAVE_PATH}'")
        try:
            checkpoint = torch.load(MODEL_SAVE_PATH, map_location=DEVICE)
            
            # 1. Restore Model Weights
            if "model_state_dict" in checkpoint:
                model.load_state_dict(checkpoint["model_state_dict"])
            else:
                model.load_state_dict(checkpoint)

            # 2. Restore Optimizer, Scheduler, Scaler
            if "optimizer_state_dict" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if "scheduler_state_dict" in checkpoint:
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            if scaler is not None and "scaler_state_dict" in checkpoint and checkpoint["scaler_state_dict"] is not None:
                scaler.load_state_dict(checkpoint["scaler_state_dict"])

            # 3. Restore History & Epoch State
            saved_epoch = checkpoint.get("epoch", 0)
            best_acc = checkpoint.get("val_acc", checkpoint.get("train_acc", 0.0))
            best_loss = checkpoint.get("val_loss", checkpoint.get("train_loss", float("inf")))
            start_epoch = saved_epoch + 1

            if "history" in checkpoint and isinstance(checkpoint["history"], dict):
                history = checkpoint["history"]
            elif os.path.exists(HISTORY_JSON_PATH):
                with open(HISTORY_JSON_PATH, "r") as f:
                    history = json.load(f)

            print(f"[+] Loaded checkpoint from completed Epoch {saved_epoch}!")
            print(f"[+] Record so far -> Best Acc: {best_acc:.2f}% | Lowest Loss: {best_loss:.4f}")
            print(f"[+] Resuming training directly from Epoch {start_epoch} of {EPOCHS}...\n")
        except Exception as e:
            print(f"[!] Warning: Could not restore checkpoint ({e}). Starting fresh from Epoch 1.\n")
            start_epoch = 1
    else:
        print("[*] No existing checkpoint found. Starting fresh from Epoch 1.\n")

    if start_epoch > EPOCHS:
        print(f"[+] Model has already completed all {EPOCHS} epochs! Training is finished.")
        return

    total_batches = len(train_loader)
    print(f"[*] Launching training loop from Epoch {start_epoch} to {EPOCHS}...\n")

    for epoch in range(start_epoch, EPOCHS + 1):
        epoch_start = time.time()
        
        # ------------------------------------------
        # 1. TRAINING PHASE
        # ------------------------------------------
        model.train()
        running_loss, running_correct, total = 0.0, 0, 0

        for batch_idx, (images, labels) in enumerate(train_loader, 1):
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            if scaler is not None:
                with torch.amp.autocast('cuda'):
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            running_correct += (preds == labels).sum().item()
            total += labels.size(0)

            # Heartbeat print every 1000 batches
            if batch_idx % 1000 == 0 or batch_idx == total_batches:
                curr_acc = (running_correct / total) * 100.0
                print(f"  [Epoch {epoch:02d} | Batch {batch_idx:04d}/{total_batches}] Loss: {loss.item():.4f} | Running Acc: {curr_acc:.2f}%")

        scheduler.step()

        train_loss = running_loss / total
        train_acc = (running_correct / total) * 100.0
        current_lr = optimizer.param_groups[0]["lr"]

        # ------------------------------------------
        # 2. VALIDATION PHASE (FOR FITTING GRAPH)
        # ------------------------------------------
        val_loss, val_acc = 0.0, 0.0
        if val_loader is not None:
            model.eval()
            v_loss, v_correct, v_total = 0.0, 0, 0
            with torch.no_grad():
                for v_images, v_labels in val_loader:
                    v_images = v_images.to(DEVICE, non_blocking=True)
                    v_labels = v_labels.to(DEVICE, non_blocking=True)

                    if scaler is not None:
                        with torch.amp.autocast('cuda'):
                            v_outputs = model(v_images)
                            vl = criterion(v_outputs, v_labels)
                    else:
                        v_outputs = model(v_images)
                        vl = criterion(v_outputs, v_labels)

                    v_loss += vl.item() * v_images.size(0)
                    _, v_preds = torch.max(v_outputs, 1)
                    v_correct += (v_preds == v_labels).sum().item()
                    v_total += v_labels.size(0)

            val_loss = v_loss / v_total
            val_acc = (v_correct / v_total) * 100.0

        # Update History
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        if val_loader is not None:
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

        # ------------------------------------------
        # 3. UPDATE FITTING GRAPH & JSON LOGS
        # ------------------------------------------
        plot_fitting_curves(history, FITTING_GRAPH_PATH)
        with open(HISTORY_JSON_PATH, "w") as f:
            json.dump(history, f, indent=4)

        epoch_time = time.time() - epoch_start
        print(f"\n>> Epoch [{epoch:02d}/{EPOCHS}] ({epoch_time:.1f}s)")
        print(f"   Train -> Loss: {train_loss:.4f} | Acc: {train_acc:.2f}%")
        if val_loader is not None:
            print(f"   Val   -> Loss: {val_loss:.4f} | Acc: {val_acc:.2f}%")
        print(f"   LR: {current_lr:.6f}", end="")

        # Benchmark criteria: save when validation accuracy improves (or train accuracy if no val)
        metric_acc = val_acc if val_loader else train_acc
        metric_loss = val_loss if val_loader else train_loss

        if metric_loss < best_loss or metric_acc > best_acc:
            if metric_loss < best_loss:
                best_loss = metric_loss
            if metric_acc > best_acc:
                best_acc = metric_acc

            torch.save({
                "epoch": epoch,
                "arch": "convnext_small",
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler else None,
                "train_acc": train_acc,
                "train_loss": train_loss,
                "val_acc": val_acc,
                "val_loss": val_loss,
                "history": history,
                "class_names": class_names
            }, MODEL_SAVE_PATH)
            print(" -> [BEST MODEL SAVED]")
        else:
            print()
        print(f"   [+] Fitting curves updated: '{FITTING_GRAPH_PATH}'\n")

    print("\n" + "=" * 65)
    print(f"[+] CONVNEXT-SMALL TRAINING COMPLETE!")
    print(f"[+] Best Accuracy  : {best_acc:.2f}%")
    print(f"[+] Lowest Loss    : {best_loss:.4f}")
    print(f"[+] Best Checkpoint: {MODEL_SAVE_PATH}")
    print(f"[+] Fitting Graph  : {FITTING_GRAPH_PATH}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()