import os
import time
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ==========================================
# 1. SETUP HARDWARE (RTX 4050 GPU / CUDA)
# ==========================================
def setup_device():
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[GPU Active] Using {gpu_name} ({vram:.1f} GB VRAM)")
        torch.cuda.empty_cache()
        return torch.device("cuda:0")
    else:
        print("[!] No GPU detected, running on CPU.")
        return torch.device("cpu")

DEVICE = setup_device()

# ==========================================
# 2. HYPERPARAMETERS (EXACT TABLE 3 SETTINGS)
# ==========================================
TRAIN_DIR = str(PROJECT_ROOT / "4_balanced_data" / "train")
MODEL_SAVE_DIR = str(PROJECT_ROOT / "model")
MODEL_SAVE_PATH = os.path.join(MODEL_SAVE_DIR, "resnet50_best.pth")

INPUT_SIZE = (224, 224)       # 224x224 RGB
BATCH_SIZE = 32             # Batch size 32 for training
LEARNING_RATE = 3e-4        # 3 x 10^-4
WEIGHT_DECAY = 1e-4         # 1 x 10^-4
EPOCHS = 50                 # 50 Epochs
WARMUP_EPOCHS = 5           # Initial warm-up phase


# ==========================================
# 3. BUILD CUSTOMIZED RESNET-50 ARCHITECTURE
# ==========================================
def build_custom_resnet50(num_classes=9):
    """
    Builds customized ResNet-50 initialized with pretrained weights,
    adapting the final layer for the tomato disease classes.
    """
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes)
    )
    return model


# ==========================================
# 4. DATA PREPARATION (100% TRAINING DATA)
# ==========================================
def load_training_data():
    # ToTensor() automatically normalizes all pixel values into range [0.0, 1.0]
    data_transform = transforms.Compose([
        transforms.Resize(INPUT_SIZE),
        transforms.ToTensor()
    ])

    if not os.path.exists(TRAIN_DIR):
        raise FileNotFoundError(f"Training folder '{TRAIN_DIR}' not found!")

    # 100% of data used for training (no splits, no test data touched)
    train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=data_transform)
    class_names = train_dataset.classes
    num_classes = len(class_names)

    print(f"\n[*] Training data loaded from: '{TRAIN_DIR}'")
    print(f"[*] Total training images    : {len(train_dataset)}")
    print(f"[*] Detected {num_classes} classes       : {class_names}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True if torch.cuda.is_available() else False
    )

    return train_loader, class_names


# ==========================================
# 5. MAIN TRAINING LOOP
# ==========================================
def main():
    print("\n" + "=" * 65)
    print("      RESNET-50 100% FULL TRAINING (NO VALIDATION / TEST)")
    print("=" * 65)
    print(f"Input size       : {INPUT_SIZE[0]} x {INPUT_SIZE[1]} RGB ([0, 1] Normalized)")
    print(f"Batch size       : {BATCH_SIZE}")
    print(f"Optimizer        : AdamW (lr={LEARNING_RATE}, weight_decay={WEIGHT_DECAY})")
    print(f"Scheduler        : Warmup ({WARMUP_EPOCHS} epochs) + Cosine Decay ({EPOCHS - WARMUP_EPOCHS} epochs)")
    print(f"Total epochs     : {EPOCHS}")
    print(f"Save destination : {MODEL_SAVE_PATH}")
    print("=" * 65)

    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    train_loader, class_names = load_training_data()

    # Save class names for testing scripts later
    classes_file = os.path.join(MODEL_SAVE_DIR, "class_names.txt")
    with open(classes_file, "w") as f:
        for c in class_names:
            f.write(f"{c}\n")
    print(f"[*] Saved class indexing to: '{classes_file}'\n")

    # Instantiate model and send to GPU
    model = build_custom_resnet50(num_classes=len(class_names)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    # AdamW optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # Warm-up + Cosine Annealing Learning Rate Schedule
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, total_iters=WARMUP_EPOCHS
    )
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS - WARMUP_EPOCHS, eta_min=1e-6
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[WARMUP_EPOCHS]
    )

    best_loss = float("inf")
    best_acc = 0.0

    # 50 Epochs Training Loop
    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()
        
        model.train()
        running_loss, running_correct, total_samples = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            running_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)

        # Step the learning rate scheduler
        scheduler.step()

        epoch_loss = running_loss / total_samples
        epoch_acc = (running_correct / total_samples) * 100.0
        current_lr = optimizer.param_groups[0]["lr"]
        epoch_time = time.time() - epoch_start

        # Display progress
        print(f"Epoch [{epoch:02d}/{EPOCHS}] ({epoch_time:.1f}s) | "
              f"Loss: {epoch_loss:.4f} | "
              f"Accuracy: {epoch_acc:.2f}% | "
              f"LR: {current_lr:.6f}", end="")

        # Save checkpoint if loss improves or accuracy increases
        if epoch_loss < best_loss or epoch_acc > best_acc:
            if epoch_loss < best_loss:
                best_loss = epoch_loss
            if epoch_acc > best_acc:
                best_acc = epoch_acc

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_acc": epoch_acc,
                "train_loss": epoch_loss,
                "class_names": class_names
            }, MODEL_SAVE_PATH)
            print(" -> [BEST MODEL SAVED]")
        else:
            print()

    print("\n" + "=" * 65)
    print("[+] FULL TRAINING COMPLETE!")
    print(f"[+] Final Training Accuracy  : {best_acc:.2f}%")
    print(f"[+] Lowest Training Loss     : {best_loss:.4f}")
    print(f"[+] Saved Weights Location   : {MODEL_SAVE_PATH}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()