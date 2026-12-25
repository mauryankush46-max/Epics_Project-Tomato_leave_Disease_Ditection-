import os
import copy
import csv
import torch
import torch.nn as nn
from torchvision import transforms, models
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. HARDWARE SETUP
# ==========================================
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ==========================================
# 2. DEDICATED SEPARATE PATHS (SWIN-T)
# ==========================================
MODEL_PATH = str(PROJECT_ROOT / "model" / "swin_t_best.pth")
CLASS_NAMES_FILE = str(PROJECT_ROOT / "model" / "swin_t_class_names.txt")

BASE_TEST_DIR = str(PROJECT_ROOT / "2_normalized_data")
TEST_FOLDERS = ["test", "test1"]             # Evaluates both folders sequentially

# Dedicated separate directory for Swin-T results:
OUTPUT_BASE_DIR = str(PROJECT_ROOT / "results" / "swin_t")

BATCH_SIZE = 16
INPUT_SIZE = (224, 224)
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}


# ==========================================
# 3. STRICT DATASET LOADER (ANCHORED TO TRAINED CLASSES)
# ==========================================
class StrictImageDataset(Dataset):
    """
    Loads test images strictly preserving the trained class index order.
    Eliminates any index-shifting between training and testing.
    """
    def __init__(self, root_dir, trained_classes, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples = []

        if not self.root_dir.exists():
            raise FileNotFoundError(f"Folder not found: {self.root_dir}")

        # Anchor to trained_classes to preserve exact logit order
        self.classes = []
        for cls_name in trained_classes:
            folder = self.root_dir / cls_name
            if folder.is_dir():
                imgs = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS]
                if len(imgs) > 0:
                    self.classes.append(cls_name)

        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}

        for cls_name in self.classes:
            cls_idx = self.class_to_idx[cls_name]
            folder = self.root_dir / cls_name
            for p in sorted(folder.iterdir()):
                if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS:
                    self.samples.append((str(p), cls_idx, p.name))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, filename = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label, path, filename


# ==========================================
# 4. SWIN-T MODEL LOADER & DYNAMIC SLICING
# ==========================================
def build_custom_swin_t(num_classes=9):
    """Reconstructs the Swin-T architecture with custom head."""
    model = models.swin_t(weights=None)
    in_features = model.head.in_features
    model.head = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes)
    )
    return model


def load_trained_swin_t(model_path, class_names_file):
    """Loads weights and class names for Swin-T."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Swin-T checkpoint not found at '{model_path}'! Please ensure training has saved at least one epoch.")
    if not os.path.exists(class_names_file):
        raise FileNotFoundError(f"Class names file '{class_names_file}' not found!")

    with open(class_names_file, "r") as f:
        trained_classes = [line.strip() for line in f if line.strip()]

    model = build_custom_swin_t(num_classes=len(trained_classes))
    checkpoint = torch.load(model_path, map_location=DEVICE)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(DEVICE)
    model.eval()
    return model, trained_classes


def slice_swin_t_for_test_classes(full_model, trained_classes, test_classes):
    """
    Slices the Swin-T head to match only active test classes (e.g. 7 classes in test1).
    """
    active_indices = [trained_classes.index(c) for c in test_classes if c in trained_classes]

    if len(active_indices) == len(trained_classes):
        print(f"[*] All {len(trained_classes)} classes present. No slicing needed.")
        return full_model

    absent_classes = [c for c in trained_classes if c not in test_classes]
    print(f"[*] Slicing output layer: {len(test_classes)} active classes (Excluded: {absent_classes})")

    sliced_model = copy.deepcopy(full_model)

    # Locate linear layer in Swin-T head (Sequential(Dropout, Linear))
    if isinstance(sliced_model.head, nn.Sequential):
        orig_linear = sliced_model.head[1]
    else:
        orig_linear = sliced_model.head

    in_features = orig_linear.in_features
    new_linear = nn.Linear(in_features, len(active_indices), bias=(orig_linear.bias is not None))

    with torch.no_grad():
        new_linear.weight.copy_(orig_linear.weight[active_indices, :])
        if orig_linear.bias is not None:
            new_linear.bias.copy_(orig_linear.bias[active_indices])

    if isinstance(sliced_model.head, nn.Sequential):
        sliced_model.head[1] = new_linear
    else:
        sliced_model.head = new_linear

    sliced_model.to(DEVICE)
    sliced_model.eval()
    return sliced_model


# ==========================================
# 5. METRICS COMPUTATION (PURE NUMPY)
# ==========================================
def compute_all_metrics(y_true, y_pred, y_probs, class_names):
    num_classes = len(class_names)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    total_samples = len(y_true)
    overall_acc = (np.trace(cm) / total_samples * 100.0) if total_samples > 0 else 0.0

    per_class = []
    for i in range(num_classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        support = cm[i, :].sum()

        prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
        rec = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        per_class.append({
            "class": class_names[i],
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "support": int(support)
        })

    supports = np.array([m["support"] for m in per_class])
    total_supp = supports.sum()

    macro_prec = float(np.mean([m["precision"] for m in per_class]))
    macro_rec = float(np.mean([m["recall"] for m in per_class]))
    macro_f1 = float(np.mean([m["f1"] for m in per_class]))

    weighted_prec = float(np.sum([m["precision"] * m["support"] for m in per_class]) / total_supp) if total_supp > 0 else 0.0
    weighted_rec = float(np.sum([m["recall"] * m["support"] for m in per_class]) / total_supp) if total_supp > 0 else 0.0
    weighted_f1 = float(np.sum([m["f1"] * m["support"] for m in per_class]) / total_supp) if total_supp > 0 else 0.0

    return {
        "confusion_matrix": cm,
        "accuracy": overall_acc,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_prec,
        "weighted_recall": weighted_rec,
        "weighted_f1": weighted_f1,
        "per_class": per_class
    }


# ==========================================
# 6. PLOT GENERATION ENGINE
# ==========================================
def save_evaluation_plots(metrics, y_true, y_pred, confidences, class_names, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    cm = metrics["confusion_matrix"]
    num_classes = len(class_names)

    # 1. Confusion Matrix (Raw Counts)
    fig, ax = plt.subplots(figsize=(max(8, num_classes * 0.9), max(7, num_classes * 0.8)))
    cax = ax.matshow(cm, cmap=plt.cm.Blues, alpha=0.85)
    fig.colorbar(cax)
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(class_names, rotation=45, ha="left", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylabel("True Class", fontsize=11, fontweight="bold")
    ax.set_title("Swin-T Confusion Matrix (Raw Counts)", fontsize=13, fontweight="bold", pad=20)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 1
    for i in range(num_classes):
        for j in range(num_classes):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=300)
    plt.close(fig)

    # 2. Normalized Confusion Matrix (%)
    cm_norm = cm.astype(float) / (cm.sum(axis=1)[:, np.newaxis] + 1e-9) * 100.0
    fig, ax = plt.subplots(figsize=(max(8, num_classes * 0.9), max(7, num_classes * 0.8)))
    cax = ax.matshow(cm_norm, cmap=plt.cm.YlGnBu, alpha=0.85)
    fig.colorbar(cax, label="Percentage (%)")
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(class_names, rotation=45, ha="left", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylabel("True Class", fontsize=11, fontweight="bold")
    ax.set_title("Swin-T Normalized Confusion Matrix (%)", fontsize=13, fontweight="bold", pad=20)

    for i in range(num_classes):
        for j in range(num_classes):
            ax.text(j, i, f"{cm_norm[i, j]:.1f}%", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 50 else "black", fontsize=8, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix_normalized.png"), dpi=300)
    plt.close(fig)

    # 3. Per-Class Precision, Recall, F1 Grouped Bar Chart
    fig, ax = plt.subplots(figsize=(max(10, num_classes * 1.1), 6))
    x = np.arange(num_classes)
    width = 0.26
    precs = [m["precision"] for m in metrics["per_class"]]
    recs = [m["recall"] for m in metrics["per_class"]]
    f1s = [m["f1"] for m in metrics["per_class"]]

    ax.bar(x - width, precs, width, label="Precision", color="#2980b9")
    ax.bar(x, recs, width, label="Recall", color="#27ae60")
    ax.bar(x + width, f1s, width, label="F1-Score", color="#c0392b")
    ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold")
    ax.set_title("Swin-T Per-Class Precision, Recall, and F1-Score", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=35, ha="right", fontsize=9)
    ax.set_ylim([0, 115])
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "per_class_metrics.png"), dpi=300)
    plt.close(fig)

    # 4. Per-Class Accuracy & Support Horizontal Bar Chart
    fig, ax = plt.subplots(figsize=(10, max(5, num_classes * 0.5)))
    supports = [m["support"] for m in metrics["per_class"]]
    accs = [((cm[i, i] / supports[i]) * 100.0) if supports[i] > 0 else 0.0 for i in range(num_classes)]
    y_pos = np.arange(num_classes)
    bars = ax.barh(y_pos, accs, color="#16a085", alpha=0.85, edgecolor="black")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_xlim([0, 120])
    ax.set_title("Swin-T Per-Class Accuracy & Sample Count (Support)", fontsize=13, fontweight="bold")

    for i, bar in enumerate(bars):
        ax.text(accs[i] + 1.5, bar.get_y() + bar.get_height() / 2,
                f"{accs[i]:.1f}% (n={supports[i]})", va="center", ha="left", fontsize=9, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "class_accuracy_and_support.png"), dpi=300)
    plt.close(fig)

    # 5. Prediction Confidence Distribution Histogram
    correct_mask = (np.array(y_true) == np.array(y_pred))
    correct_confs = np.array(confidences)[correct_mask]
    incorrect_confs = np.array(confidences)[~correct_mask]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(correct_confs, bins=25, alpha=0.7, label=f"Correct (n={len(correct_confs)})", color="#27ae60", edgecolor="black")
    if len(incorrect_confs) > 0:
        ax.hist(incorrect_confs, bins=25, alpha=0.7, label=f"Incorrect (n={len(incorrect_confs)})", color="#c0392b", edgecolor="black")
    ax.set_title("Swin-T Prediction Confidence Distribution", fontsize=13, fontweight="bold")
    ax.set_xlabel("Confidence Score (Softmax Probability)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Number of Test Images", fontsize=11, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "confidence_distribution.png"), dpi=300)
    plt.close(fig)

    # 6. High-Res Summary Table Image
    fig, ax = plt.subplots(figsize=(11, num_classes * 0.45 + 3.0))
    ax.axis("off")
    table_data = []
    for m in metrics["per_class"]:
        table_data.append([m["class"], f"{m['precision']:.2f}%", f"{m['recall']:.2f}%", f"{m['f1']:.2f}%", str(m["support"])])

    table_data.append(["---", "---", "---", "---", "---"])
    table_data.append(["Overall Accuracy", "", "", f"{metrics['accuracy']:.2f}%", str(len(y_true))])
    table_data.append(["Macro Average", f"{metrics['macro_precision']:.2f}%", f"{metrics['macro_recall']:.2f}%", f"{metrics['macro_f1']:.2f}%", str(len(y_true))])
    table_data.append(["Weighted Average", f"{metrics['weighted_precision']:.2f}%", f"{metrics['weighted_recall']:.2f}%", f"{metrics['weighted_f1']:.2f}%", str(len(y_true))])

    table = ax.table(cellText=table_data, colLabels=["Class Name", "Precision", "Recall", "F1-Score", "Support"], cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.4)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "metrics_summary_table.png"), dpi=300)
    plt.close(fig)

    # 7. Plain-Text Report
    with open(os.path.join(out_dir, "classification_report.txt"), "w") as f:
        f.write("=" * 65 + "\n")
        f.write("         SWIN TRANSFORMER (SWIN-T) EVALUATION REPORT\n")
        f.write("=" * 65 + "\n")
        f.write(f"{'Class Name':<32} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<8}\n")
        f.write("-" * 65 + "\n")
        for m in metrics["per_class"]:
            f.write(f"{m['class']:<32} {m['precision']:>8.2f}% {m['recall']:>8.2f}% {m['f1']:>8.2f}% {m['support']:>8}\n")
        f.write("-" * 65 + "\n")
        f.write(f"{'Overall Accuracy':<32} {'':<10} {'':<10} {metrics['accuracy']:>8.2f}% {len(y_true):>8}\n")
        f.write(f"{'Macro Average':<32} {metrics['macro_precision']:>8.2f}% {metrics['macro_recall']:>8.2f}% {metrics['macro_f1']:>8.2f}% {len(y_true):>8}\n")
        f.write(f"{'Weighted Average':<32} {metrics['weighted_precision']:>8.2f}% {metrics['weighted_recall']:>8.2f}% {metrics['weighted_f1']:>8.2f}% {len(y_true):>8}\n")
        f.write("=" * 65 + "\n")


# ==========================================
# 7. MAIN EVALUATION CONTROLLER
# ==========================================
def evaluate_folder(folder_name, full_model, trained_classes):
    test_dir = os.path.join(BASE_TEST_DIR, folder_name)
    out_dir = os.path.join(OUTPUT_BASE_DIR, folder_name)

    if not os.path.exists(test_dir):
        print(f"[!] Folder '{test_dir}' not found, skipping.")
        return

    print("\n" + "=" * 65)
    print(f"      TESTING SWIN-T ON: '{test_dir}'")
    print("=" * 65)

    data_transform = transforms.Compose([
        transforms.Resize(INPUT_SIZE),
        transforms.ToTensor()
    ])

    # Pass trained_classes so class indices match 100%
    test_dataset = StrictImageDataset(test_dir, trained_classes, transform=data_transform)
    test_classes = test_dataset.classes
    print(f"[*] Total test images : {len(test_dataset)}")
    print(f"[*] Classes detected  : {len(test_classes)} {test_classes}")

    # Slice output layer dynamically if classes are missing (e.g. test1)
    model = slice_swin_t_for_test_classes(full_model, trained_classes, test_classes)

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True if torch.cuda.is_available() else False
    )

    y_true, y_pred, y_probs, confidences, file_records = [], [], [], [], []

    print("[*] Running inference on GPU...")
    with torch.no_grad():
        for images, labels, paths, filenames in test_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            confs, preds = torch.max(probs, dim=1)

            labels_np = labels.numpy()
            preds_np = preds.cpu().numpy()
            confs_np = confs.cpu().numpy()

            y_true.extend(labels_np)
            y_pred.extend(preds_np)
            y_probs.extend(probs.cpu().numpy())
            confidences.extend(confs_np)

            for p, fn, true_idx, pred_idx, conf in zip(paths, filenames, labels_np, preds_np, confs_np):
                file_records.append({
                    "Filename": fn,
                    "FilePath": p,
                    "True_Class": test_classes[true_idx],
                    "Predicted_Class": test_classes[pred_idx],
                    "Confidence_%": f"{conf * 100.0:.2f}",
                    "Is_Correct": "YES" if true_idx == pred_idx else "NO"
                })

    # Compute complete metrics
    metrics = compute_all_metrics(y_true, y_pred, y_probs, test_classes)

    # Generate and save all 7 visual plots and summary table
    save_evaluation_plots(metrics, y_true, y_pred, confidences, test_classes, out_dir)

    # Save detailed CSV spreadsheet of every test image
    csv_path = os.path.join(out_dir, "predictions_detailed.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Filename", "FilePath", "True_Class", "Predicted_Class", "Confidence_%", "Is_Correct"])
        writer.writeheader()
        writer.writerows(file_records)

    print(f"\n[+] RESULTS FOR SWIN-T ON '{folder_name}':")
    print(f"    - Overall Accuracy  : {metrics['accuracy']:.2f}%")
    print(f"    - Macro F1-Score    : {metrics['macro_f1']:.2f}%")
    print(f"    - Weighted F1-Score : {metrics['weighted_f1']:.2f}%")
    print(f"    - Detailed CSV      : '{csv_path}'")
    print(f"[+] All 7 plots & reports saved in: '{out_dir}/'")


def main():
    print("\n" + "=" * 65)
    print("      SWIN-TRANSFORMER (SWIN-T) COMPREHENSIVE EVALUATION")
    print("=" * 65)
    print(f"Model checkpoint : {MODEL_PATH}")
    print(f"Class names file : {CLASS_NAMES_FILE}")
    print(f"Output directory : {OUTPUT_BASE_DIR}")
    print(f"Device           : {DEVICE}")

    full_model, trained_classes = load_trained_swin_t(MODEL_PATH, CLASS_NAMES_FILE)
    print(f"[*] Model trained on {len(trained_classes)} classes: {trained_classes}")

    for folder in TEST_FOLDERS:
        evaluate_folder(folder, full_model, trained_classes)

    print("\n" + "=" * 65)
    print("[+] ALL SWIN-T EVALUATIONS COMPLETE!")
    print(f"[+] Results saved in:\n    - {OUTPUT_BASE_DIR}/test/\n    - {OUTPUT_BASE_DIR}/test1/")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()