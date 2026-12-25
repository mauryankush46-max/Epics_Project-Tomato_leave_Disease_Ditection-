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
# 2. DEDICATED SAVE PATHS (PROTECTS ALL OTHER MODELS)
# ==========================================
TRAIN_DIR = str(PROJECT_ROOT / "4_balanced_data" / "train")
VAL_DIR = str(PROJECT_ROOT / "2_normalized_data" / "test")          # Evaluates generalization every epoch
MODEL_SAVE_DIR = str(PROJECT_ROOT / "model")

# Dedicated safe filenames:
MODEL_SAVE_PATH = os.path.join(MODEL_SAVE_DIR, "convnext_small_80pct_best.pth")
CLASS_NAMES_FILE = os.path.join(MODEL_SAVE_DIR, "convnext_small_80pct_class_names.txt")
HISTORY_JSON_PATH = os.path.join(MODEL_SAVE_DIR, "convnext_80pct_training_history.json")
FITTING_GRAPH_PATH = os.path.join(MODEL_SAVE_DIR, "convnext_80pct_fitting_curves.png")

INPUT_SIZE = (224, 224)
BATCH_SIZE = 32         # Safe for 6GB VRAM with AMP
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
EPOCHS = 20
WARMUP_EPOCHS = 3


# ==========================================
# 3. BUILD CONVNEXT & FREEZE FIRST 20% OF LAYERS
# ==========================================
def build_convnext_80pct(num_classes=9):
    print("\n[*] Initializing ConvNeXt-Small backbone...")
    model = models.convnext_small(weights=models.ConvNeXt_Small_Weights.DEFAULT)

    # Reconstruct classifier head
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes)
    )

    # ----------------------------------------------------
    # FREEZE FIRST 20% OF LAYERS, ACTIVATE TOP 80%
    # ----------------------------------------------------
    named_params = list(model.named_parameters())
    total_layers = len(named_params)
    freeze_limit = int(0.20 * total_layers)   # First 20% frozen

    frozen_layers, trainable_layers = 0, 0
    frozen_param_count, trainable_param_count = 0, 0

    for idx, (name, param) in enumerate(named_params):
        if idx < freeze_limit:
            param.requires_grad = False
            frozen_layers += 1
            frozen_param_count += param.numel()
        else:
            param.requires_grad = True
            trainable_layers += 1
            trainable_param_count += param.numel()

    print("=" * 65)
    print("      CONVNEXT-SMALL 80% LAYER TRAINING CONFIGURATION")
    print("=" * 65)
    print(f"Total Parameter Tensors : {total_layers}")
    print(f"Frozen Layers (Bottom 20%): {frozen_layers} tensors ({frozen_param_count:,} params)")
    print(f"Active Layers (Top 80%)   : {trainable_layers} tensors ({trainable_param_count:,} params)")
    print(f"Active Percentage        : {(trainable_layers / total_layers) * 100.0:.1f}%")
    print("=" * 65 + "\n")

    return model.to(DEVICE)


# ==========================================
# 4. FAST DATA LOADING (TRAIN + VAL)
# ==========================================
def load_data():
    transform = transforms.Compose([
        transforms.Resize(INPUT_SIZE),
        transforms.ToTensor()
    ])

    if not os.path.exists(TRAIN_DIR):
        raise FileNotFoundError(f"Training folder '{TRAIN_DIR}' not found!")

    train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=transform)
    class_names = train_dataset.classes
    print(f"[*] Training images   : {len(train_dataset)} across {len(class_names)} classes.")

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
        print(f"[*] Validation images : {len(val_dataset)} from '{VAL_DIR}'.")
        val_loader = DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=2,
            pin_memory=True if torch.cuda.is_available() else False,
            persistent_workers=True if torch.cuda.is_available() else False
        )
    else:
        print(f"[!] Warning: Validation directory '{VAL_DIR}' not found. Curves will track training metrics only.")

    return train_loader, val_loader, class_names


# ==========================================
# 5. DIAGNOSTIC FITTING GRAPH GENERATOR
# ==========================================
def plot_fitting_curves(history, save_path):
    epochs = list(range(1, len(history["train_loss"]) + 1))
    if len(epochs) == 0:
        return

    has_val = len(history.get("val_loss", [])) == len(epochs)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # 1. Loss Fitting Curve
    ax1.plot(epochs, history["train_loss"], "b-o", label="Training Loss", linewidth=2.5, markersize=5)
    if has_val:
        ax1.plot(epochs, history["val_loss"], "r--s", label="Validation Loss", linewidth=2.5, markersize=5)
        ax1.fill_between(epochs, history["train_loss"], history["val_loss"], color="gray", alpha=0.15, label="Generalization Gap")

    ax1.set_title("Loss Fitting Curve", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Loss", fontsize=11, fontweight="bold")
    ax1.set_xticks(epochs)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=10)

    # 2. Accuracy Fitting Curve
    ax2.plot(epochs, history["train_acc"], "b-o", label="Training Accuracy", linewidth=2.5, markersize=5)
    if has_val:
        ax2.plot(epochs, history["val_acc"], "g--s", label="Validation Accuracy", linewidth=2.5, markersize=5)

    ax2.set_title("Accuracy Fitting Curve", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
    ax2.set_ylim([0, 105])
    ax2.set_xticks(epochs)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="lower right", fontsize=10)

    # 3. Automated Diagnostic Verdict
    latest_train_loss = history["train_loss"][-1]
    latest_val_loss = history["val_loss"][-1] if has_val else latest_train_loss
    latest_train_acc = history["train_acc"][-1]
    latest_val_acc = history["val_acc"][-1] if has_val else latest_train_acc
    loss_gap = latest_val_loss - latest_train_loss

    if latest_val_acc < 70.0 and latest_train_loss > 1.0:
        verdict = "DIAGNOSTIC STATUS: UNDERFITTING (Model needs more training or higher capacity)"
        verdict_color = "#c0392b"
    elif loss_gap > 0.6 or (latest_train_acc - latest_val_acc) > 12.0:
        verdict = f"DIAGNOSTIC STATUS: OVERFITTING (Val Loss diverging; Gap: {loss_gap:.2f})"
        verdict_color = "#d35400"
    else:
        verdict = f"DIAGNOSTIC STATUS: BEST FITTED (Optimal Generalization | Val Acc: {latest_val_acc:.1f}%)"
        verdict_color = "#27ae60"

    fig.suptitle(f"ConvNeXt-Small (80% Layers Active) Training Diagnostics\n{verdict}",
                 fontsize=13, fontweight="bold", color=verdict_color, y=1.02)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ==========================================
# 6. TURBO-CHARGED TRAINING LOOP
# ==========================================
def main():
    print("\n" + "=" * 65)
    print("   CONVNEXT-SMALL 80% LAYER TRAINING (AMP + FITTING DIAGNOSTIC)")
    print("=" * 65)

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[GPU Active]     : {gpu_name} ({vram:.1f} GB VRAM)")
    else:
        print("[!] Running on CPU")

    print(f"Architecture     : ConvNeXt-Small (80% Layers Active)")
    print(f"Resolution       : {INPUT_SIZE[0]} x {INPUT_SIZE[1]}")
    print(f"Batch size       : {BATCH_SIZE}")
    print(f"Mixed Precision  : FP16 AMP Enabled")
    print(f"Target epochs    : {EPOCHS}")
    print(f"Model save path  : {MODEL_SAVE_PATH}")
    print(f"Fitting graph    : {FITTING_GRAPH_PATH}")
    print("=" * 65)

    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    train_loader, val_loader, class_names = load_data()

    with open(CLASS_NAMES_FILE, "w") as f:
        for c in class_names:
            f.write(f"{c}\n")

    # Build model with 80% layers active
    model = build_convnext_80pct(num_classes=len(class_names))
    criterion = nn.CrossEntropyLoss()

    # Pass ONLY trainable parameters (80%) to optimizer
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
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
            model.load_state_dict(checkpoint["model_state_dict"])
            if "optimizer_state_dict" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if "scheduler_state_dict" in checkpoint:
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            if scaler is not None and "scaler_state_dict" in checkpoint and checkpoint["scaler_state_dict"] is not None:
                scaler.load_state_dict(checkpoint["scaler_state_dict"])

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
            print(f"[+] Resuming directly from Epoch {start_epoch} of {EPOCHS}...\n")
        except Exception as e:
            print(f"[!] Warning: Could not restore checkpoint ({e}). Starting fresh from Epoch 1.\n")
            start_epoch = 1
    else:
        print("[*] No existing 80%-layer checkpoint found. Starting fresh from Epoch 1.\n")

    if start_epoch > EPOCHS:
        print(f"[+] Training already complete for all {EPOCHS} epochs!")
        return

    total_batches = len(train_loader)
    print(f"[*] Launching training loop from Epoch {start_epoch} to {EPOCHS}...\n")

    for epoch in range(start_epoch, EPOCHS + 1):
        epoch_start = time.time()

        # ------------------------------------------
        # 1. TRAINING PHASE (80% Active Layers)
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
        # 2. VALIDATION PHASE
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

        # Update History Lists
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        if val_loader is not None:
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

        # ------------------------------------------
        # 3. SAVE FITTING CURVES & RAW DATA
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

        # Benchmark criteria: save when validation accuracy improves
        metric_acc = val_acc if val_loader else train_acc
        metric_loss = val_loss if val_loader else train_loss

        if metric_loss < best_loss or metric_acc > best_acc:
            if metric_loss < best_loss:
                best_loss = metric_loss
            if metric_acc > best_acc:
                best_acc = metric_acc

            torch.save({
                "epoch": epoch,
                "arch": "convnext_small_80pct",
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
            print(" -> [BEST 80% MODEL SAVED]")
        else:
            print()
        print(f"   [+] Fitting curves updated: '{FITTING_GRAPH_PATH}'\n")

    print("\n" + "=" * 65)
    print(f"[+] CONVNEXT-SMALL (80% LAYERS) TRAINING COMPLETE!")
    print(f"[+] Best Accuracy  : {best_acc:.2f}%")
    print(f"[+] Lowest Loss    : {best_loss:.4f}")
    print(f"[+] Saved Checkpoint: {MODEL_SAVE_PATH}")
    print(f"[+] Fitting Graph  : {FITTING_GRAPH_PATH}")
    print(f"[+] Raw Data JSON  : {HISTORY_JSON_PATH}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()