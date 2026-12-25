import os
import copy
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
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
# 2. CONFIGURATION & PATHS
# ==========================================
MODEL_PATH = str(PROJECT_ROOT / "model" / "resnet50_best.pth")
CLASS_NAMES_FILE = str(PROJECT_ROOT / "model" / "class_names.txt")
BASE_TEST_DIR = str(PROJECT_ROOT / "2_normalized_data")
TEST_FOLDERS = ["test", "test1"]  # Evaluates both folders sequentially
OUTPUT_BASE_DIR = str(PROJECT_ROOT / "results" / "resnet50")
BATCH_SIZE = 16                  # Exact batch size from paper Table 3
INPUT_SIZE = (224, 224)


# ==========================================
# 3. ROBUST DATASET (IGNORES EMPTY/DELETED FOLDERS)
# ==========================================
class StrictImageDataset(Dataset):
    """
    Only includes classes that ACTUALLY contain real images.
    Completely filters out empty directories or deleted folders.
    """
    def __init__(self, root_dir, trained_classes, transform=None):
        self.transform = transform
        self.samples = []
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

        # 1. Find subfolders that actually have at least 1 real image
        found_classes = []
        for entry in sorted(os.scandir(root_dir), key=lambda e: e.name):
            if entry.is_dir():
                img_files = [f for f in os.scandir(entry.path) if Path(f.name).suffix.lower() in valid_exts]
                if len(img_files) > 0:
                    found_classes.append(entry.name)
                else:
                    print(f"    [!] Skipping empty folder: '{entry.name}' (0 images)")

        # 2. Match with trained classes
        self.classes = [c for c in found_classes if c in trained_classes]
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}

        # 3. Collect only valid samples
        for cls_name in self.classes:
            cls_folder = os.path.join(root_dir, cls_name)
            target_idx = self.class_to_idx[cls_name]
            for f in os.scandir(cls_folder):
                if Path(f.name).suffix.lower() in valid_exts:
                    self.samples.append((f.path, target_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, target = self.samples[idx]
        with open(path, "rb") as f:
            img = Image.open(f).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, target


# ==========================================
# 4. MODEL BUILDER & LOADER
# ==========================================
def build_custom_resnet50(num_classes=9):
    model = models.resnet50(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes)
    )
    return model


def load_trained_model(model_path, class_names_file):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained model not found at '{model_path}'!")

    if os.path.exists(class_names_file):
        with open(class_names_file, "r") as f:
            trained_classes = [line.strip() for line in f if line.strip()]
    else:
        raise FileNotFoundError(f"Class names file '{class_names_file}' not found!")

    model = build_custom_resnet50(num_classes=len(trained_classes))
    checkpoint = torch.load(model_path, map_location=DEVICE)
    
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(DEVICE)
    model.eval()
    return model, trained_classes


# ==========================================
# 5. PHYSICAL WEIGHT SLICING FOR ABSENT CLASSES
# ==========================================
def slice_model_for_test_classes(full_model, trained_classes, test_classes):
    active_indices = [trained_classes.index(cls_name) for cls_name in test_classes]
    
    if len(active_indices) == len(trained_classes):
        print(f"[*] All {len(trained_classes)} classes present. No slicing needed.")
        return full_model

    absent_classes = [c for c in trained_classes if c not in test_classes]
    print(f"[*] Present classes ({len(test_classes)}): {test_classes}")
    print(f"[*] Completely excluded absent classes ({len(absent_classes)}): {absent_classes}")
    print(f"[*] Slicing output layer from {len(trained_classes)} -> {len(test_classes)} classes.")

    sliced_model = copy.deepcopy(full_model)
    original_linear = sliced_model.fc[1]
    in_features = original_linear.in_features
    num_active = len(active_indices)

    new_linear = nn.Linear(in_features, num_active).to(DEVICE)
    new_linear.weight.data = original_linear.weight.data[active_indices].clone()
    if original_linear.bias is not None:
        new_linear.bias.data = original_linear.bias.data[active_indices].clone()

    sliced_model.fc[1] = new_linear
    sliced_model.eval()
    return sliced_model


# ==========================================
# 6. METRICS COMPUTATION (PURE NUMPY)
# ==========================================
def compute_all_metrics(y_true, y_pred, y_probs, class_names):
    num_classes = len(class_names)
    cm = np.zeros((num_classes, num_classes), dtype=np.int32)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    total_samples = len(y_true)
    overall_accuracy = (np.diag(cm).sum() / total_samples) * 100.0

    per_class_metrics = []
    total_weighted_precision = 0.0
    total_weighted_recall = 0.0
    total_weighted_f1 = 0.0

    for i in range(num_classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        support = cm[i, :].sum()

        precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        per_class_metrics.append({
            "class": class_names[i],
            "precision": precision * 100.0,
            "recall": recall * 100.0,
            "f1": f1 * 100.0,
            "support": int(support)
        })

        total_weighted_precision += precision * support
        total_weighted_recall += recall * support
        total_weighted_f1 += f1 * support

    macro_precision = np.mean([m["precision"] for m in per_class_metrics])
    macro_recall = np.mean([m["recall"] for m in per_class_metrics])
    macro_f1 = np.mean([m["f1"] for m in per_class_metrics])

    weighted_precision = (total_weighted_precision / total_samples) * 100.0
    weighted_recall = (total_weighted_recall / total_samples) * 100.0
    weighted_f1 = (total_weighted_f1 / total_samples) * 100.0

    return {
        "accuracy": overall_accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "confusion_matrix": cm,
        "per_class": per_class_metrics
    }


# ==========================================
# 7. PLOT GENERATION (PURE MATPLOTLIB)
# ==========================================
def save_evaluation_plots(metrics, y_true, y_pred, confidences, class_names, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    num_classes = len(class_names)
    cm = metrics["confusion_matrix"]

    # 1. Confusion Matrix Heatmap
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(num_classes),
        yticks=np.arange(num_classes),
        xticklabels=class_names,
        yticklabels=class_names,
        title=f"Confusion Matrix (Accuracy: {metrics['accuracy']:.2f}%)",
        ylabel="True Class",
        xlabel="Predicted Class"
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(num_classes):
        for j in range(num_classes):
            ax.text(j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=300)
    plt.close(fig)

    # 2. Per-Class Precision, Recall, F1 Bar Chart
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(num_classes)
    width = 0.25
    precisions = [m["precision"] for m in metrics["per_class"]]
    recalls = [m["recall"] for m in metrics["per_class"]]
    f1s = [m["f1"] for m in metrics["per_class"]]

    ax.bar(x - width, precisions, width, label="Precision", color="#3498db")
    ax.bar(x, recalls, width, label="Recall", color="#2ecc71")
    ax.bar(x + width, f1s, width, label="F1-Score", color="#e74c3c")

    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_title("Per-Class Precision, Recall, and F1-Score", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=40, ha="right")
    ax.set_ylim([0, 110])
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "per_class_metrics.png"), dpi=300)
    plt.close(fig)

    # 3. Prediction Confidence Distribution
    correct_mask = (np.array(y_true) == np.array(y_pred))
    correct_confs = np.array(confidences)[correct_mask]
    incorrect_confs = np.array(confidences)[~correct_mask]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(correct_confs, bins=25, alpha=0.7, label=f"Correct ({len(correct_confs)})", color="#2ecc71", edgecolor="black")
    if len(incorrect_confs) > 0:
        ax.hist(incorrect_confs, bins=25, alpha=0.7, label=f"Incorrect ({len(incorrect_confs)})", color="#e74c3c", edgecolor="black")
    ax.set_title("Prediction Confidence Distribution", fontsize=13, fontweight="bold")
    ax.set_xlabel("Confidence Score (Softmax Probability)")
    ax.set_ylabel("Number of Samples")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "confidence_distribution.png"), dpi=300)
    plt.close(fig)

    # 4. Support and Per-Class Accuracy Horizontal Bar Chart
    supports = [m["support"] for m in metrics["per_class"]]
    accuracies = [((cm[i, i] / supports[i]) * 100.0) if supports[i] > 0 else 0.0 for i in range(num_classes)]

    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = np.arange(num_classes)
    bars = ax.barh(y_pos, accuracies, color="#9b59b6", alpha=0.85, edgecolor="black")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(class_names)
    ax.invert_yaxis()
    ax.set_xlabel("Accuracy (%)")
    ax.set_xlim([0, 115])
    ax.set_title("Per-Class Accuracy & Test Image Count (Support)", fontsize=13, fontweight="bold")

    for i, bar in enumerate(bars):
        acc = accuracies[i]
        supp = supports[i]
        ax.text(acc + 1.5, bar.get_y() + bar.get_height() / 2, f"{acc:.1f}% (n={supp})",
                va="center", ha="left", fontsize=9, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "class_accuracy_and_support.png"), dpi=300)
    plt.close(fig)

    # 5. Visual Metrics Summary Table
    fig, ax = plt.subplots(figsize=(11, num_classes * 0.45 + 2.5))
    ax.axis("tight")
    ax.axis("off")

    table_data = []
    for m in metrics["per_class"]:
        table_data.append([m["class"], f"{m['precision']:.2f}%", f"{m['recall']:.2f}%", f"{m['f1']:.2f}%", str(m["support"])])

    table_data.append(["---", "---", "---", "---", "---"])
    table_data.append(["Accuracy", "", "", f"{metrics['accuracy']:.2f}%", str(len(y_true))])
    table_data.append(["Macro Avg", f"{metrics['macro_precision']:.2f}%", f"{metrics['macro_recall']:.2f}%", f"{metrics['macro_f1']:.2f}%", str(len(y_true))])
    table_data.append(["Weighted Avg", f"{metrics['weighted_precision']:.2f}%", f"{metrics['weighted_recall']:.2f}%", f"{metrics['weighted_f1']:.2f}%", str(len(y_true))])

    col_labels = ["Class Name", "Precision", "Recall", "F1-Score", "Support"]
    table = ax.table(cellText=table_data, colLabels=col_labels, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.4)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "metrics_summary_table.png"), dpi=300)
    plt.close(fig)

    # 6. Save Plain-Text Classification Report
    txt_path = os.path.join(out_dir, "classification_report.txt")
    with open(txt_path, "w") as f:
        f.write("=" * 65 + "\n")
        f.write(f"           EVALUATION CLASSIFICATION REPORT\n")
        f.write("=" * 65 + "\n")
        f.write(f"{'Class Name':<35} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<8}\n")
        f.write("-" * 65 + "\n")
        for m in metrics["per_class"]:
            f.write(f"{m['class']:<35} {m['precision']:>8.2f}% {m['recall']:>8.2f}% {m['f1']:>8.2f}% {m['support']:>8}\n")
        f.write("-" * 65 + "\n")
        f.write(f"{'Overall Accuracy':<35} {'':<10} {'':<10} {metrics['accuracy']:>8.2f}% {len(y_true):>8}\n")
        f.write(f"{'Macro Average':<35} {metrics['macro_precision']:>8.2f}% {metrics['macro_recall']:>8.2f}% {metrics['macro_f1']:>8.2f}% {len(y_true):>8}\n")
        f.write(f"{'Weighted Average':<35} {metrics['weighted_precision']:>8.2f}% {metrics['weighted_recall']:>8.2f}% {metrics['weighted_f1']:>8.2f}% {len(y_true):>8}\n")
        f.write("=" * 65 + "\n")


# ==========================================
# 8. MAIN EVALUATION CONTROLLER
# ==========================================
def evaluate_folder(folder_name, full_model, trained_classes):
    test_dir = os.path.join(BASE_TEST_DIR, folder_name)
    out_dir = os.path.join(OUTPUT_BASE_DIR, folder_name)
    
    if not os.path.exists(test_dir):
        print(f"[!] Directory '{test_dir}' not found, skipping.")
        return

    print("\n" + "=" * 65)
    print(f"      TESTING ON: '{test_dir}'")
    print("=" * 65)

    data_transform = transforms.Compose([
        transforms.Resize(INPUT_SIZE),
        transforms.ToTensor()
    ])

    # Uses the StrictImageDataset that checks for actual images
    test_dataset = StrictImageDataset(test_dir, trained_classes, transform=data_transform)
    test_classes = test_dataset.classes
    
    print(f"[*] Total test images found : {len(test_dataset)}")
    print(f"[*] Active classes with images : {len(test_classes)}")

    if len(test_dataset) == 0:
        print("[!] No valid images found in folder, skipping evaluation.")
        return

    # Slices output layer strictly to the active classes
    model = slice_model_for_test_classes(full_model, trained_classes, test_classes)

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True if torch.cuda.is_available() else False
    )

    y_true, y_pred, y_probs, confidences = [], [], [], []

    print("[*] Running inference...")
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            confs, preds = torch.max(probs, dim=1)

            y_true.extend(labels.numpy())
            y_pred.extend(preds.cpu().numpy())
            y_probs.extend(probs.cpu().numpy())
            confidences.extend(confs.cpu().numpy())

    metrics = compute_all_metrics(y_true, y_pred, y_probs, test_classes)
    save_evaluation_plots(metrics, y_true, y_pred, confidences, test_classes, out_dir)

    print(f"\n[+] RESULTS FOR '{folder_name}':")
    print(f"    - Overall Accuracy  : {metrics['accuracy']:.2f}%")
    print(f"    - Macro F1-Score    : {metrics['macro_f1']:.2f}%")
    print(f"    - Weighted F1-Score : {metrics['weighted_f1']:.2f}%")
    print(f"[+] All plots and reports saved in: '{out_dir}'")


def main():
    print("\n" + "=" * 65)
    print("      RESNET-50 INDEPENDENT DATASET EVALUATION")
    print("=" * 65)
    print(f"Model path       : {MODEL_PATH}")
    print(f"Base data path   : {BASE_TEST_DIR}")
    print(f"Test batch size  : {BATCH_SIZE}")
    print(f"Device           : {DEVICE}")

    full_model, trained_classes = load_trained_model(MODEL_PATH, CLASS_NAMES_FILE)
    print(f"[*] Model trained on {len(trained_classes)} classes: {trained_classes}")

    for folder in TEST_FOLDERS:
        evaluate_folder(folder, full_model, trained_classes)

    print("\n" + "=" * 65)
    print("[+] ALL EVALUATIONS COMPLETE!")
    print(f"[+] View results in: '{OUTPUT_BASE_DIR}/test/' and '{OUTPUT_BASE_DIR}/test1/'")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()