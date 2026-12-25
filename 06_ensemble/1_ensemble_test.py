import os
import csv
from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchvision import transforms, models
from torch.utils.data import DataLoader, Dataset

# ==========================================
# 1. HARDWARE & CONFIGURATION
# ==========================================
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
PROJECT_ROOT = Path(__file__).resolve().parent.parent

BASE_TEST_DIR = str(PROJECT_ROOT / "2_normalized_data")
TEST_FOLDERS = ["test1"]                 # Change to ["test", "test1"] to test both
OUTPUT_BASE_DIR = str(PROJECT_ROOT / "results" / "ensemble")

BATCH_SIZE = 16
INPUT_SIZE = (224, 224)
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}

# 3 trained models in your model/ folder with ensemble weights (sum = 1.0)
ENSEMBLE_MODELS = [
    {
        "name": "ResNet-50",
        "arch": "resnet50",
        "model_path": str(PROJECT_ROOT / "model" / "resnet50_best.pth"),
        "class_file": str(PROJECT_ROOT / "model" / "class_names.txt"),
        "weight": 0.20,
    },
    {
        "name": "ConvNeXt-Small",
        "arch": "convnext_small",
        "model_path": str(PROJECT_ROOT / "model" / "convnext_small_224_best.pth"),
        "class_file": str(PROJECT_ROOT / "model" / "convnext_small_class_names.txt"),
        "weight": 0.40,
    },
    {
        "name": "Swin-T",
        "arch": "swin_t",
        "model_path": str(PROJECT_ROOT / "model" / "swin_t_best.pth"),
        "class_file": str(PROJECT_ROOT / "model" / "swin_t_class_names.txt"),
        "weight": 0.40,
    },
]


# ==========================================
# 2. STRICT DATASET LOADER (NO INDEX SHIFT)
# ==========================================
class StrictImageDataset(Dataset):
    """Loads test images strictly following the reference class order."""
    def __init__(self, root_dir, reference_classes, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples = []

        if not self.root_dir.exists():
            raise FileNotFoundError(f"Test folder not found: '{self.root_dir}'")

        self.classes = []
        for cls_name in reference_classes:
            folder = self.root_dir / cls_name
            if folder.is_dir():
                imgs = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS]
                if len(imgs) > 0:
                    self.classes.append(cls_name)

        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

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
# 3. ARCHITECTURE BUILDER & HEAD SLICING
# ==========================================
def build_architecture(arch, num_classes):
    if arch == "resnet50":
        model = models.resnet50(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(in_features, num_classes))
        return model
    elif arch == "convnext_small":
        model = models.convnext_small(weights=None)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(in_features, num_classes))
        return model
    elif arch == "swin_t":
        model = models.swin_t(weights=None)
        in_features = model.head.in_features
        model.head = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(in_features, num_classes))
        return model
    else:
        raise ValueError(f"Unknown architecture: {arch}")


def get_linear_layer(model, arch):
    if arch == "resnet50":
        return model.fc[1] if isinstance(model.fc, nn.Sequential) else model.fc
    elif arch == "convnext_small":
        return model.classifier[2][1] if isinstance(model.classifier[2], nn.Sequential) else model.classifier[2]
    elif arch == "swin_t":
        return model.head[1] if isinstance(model.head, nn.Sequential) else model.head


def set_linear_layer(model, arch, new_linear):
    if arch == "resnet50":
        if isinstance(model.fc, nn.Sequential):
            model.fc[1] = new_linear
        else:
            model.fc = new_linear
    elif arch == "convnext_small":
        if isinstance(model.classifier[2], nn.Sequential):
            model.classifier[2][1] = new_linear
        else:
            model.classifier[2] = new_linear
    elif arch == "swin_t":
        if isinstance(model.head, nn.Sequential):
            model.head[1] = new_linear
        else:
            model.head = new_linear


def load_and_slice_model(cfg, test_classes):
    with open(cfg["class_file"], "r") as f:
        trained_classes = [line.strip() for line in f if line.strip()]

    model = build_architecture(cfg["arch"], len(trained_classes))
    checkpoint = torch.load(cfg["model_path"], map_location=DEVICE)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    # Slice final linear layer to match active test_classes in exact order
    active_indices = [trained_classes.index(c) for c in test_classes]
    if active_indices != list(range(len(trained_classes))):
        orig_linear = get_linear_layer(model, cfg["arch"])
        new_linear = nn.Linear(orig_linear.in_features, len(active_indices), bias=(orig_linear.bias is not None))
        with torch.no_grad():
            new_linear.weight.copy_(orig_linear.weight[active_indices, :])
            if orig_linear.bias is not None:
                new_linear.bias.copy_(orig_linear.bias[active_indices])
        set_linear_layer(model, cfg["arch"], new_linear)

    model.to(DEVICE)
    model.eval()
    return model


# ==========================================
# 4. METRICS & VISUALIZATION
# ==========================================
def compute_all_metrics(y_true, y_pred, class_names):
    num_classes = len(class_names)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    total = len(y_true)
    acc = (np.trace(cm) / total * 100.0) if total > 0 else 0.0

    per_class = []
    for i in range(num_classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        support = int(cm[i, :].sum())
        prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
        rec = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class.append({
            "class": class_names[i],
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "support": support
        })

    supports = np.array([m["support"] for m in per_class])
    total_supp = supports.sum()

    return {
        "confusion_matrix": cm,
        "accuracy": acc,
        "macro_precision": float(np.mean([m["precision"] for m in per_class])),
        "macro_recall": float(np.mean([m["recall"] for m in per_class])),
        "macro_f1": float(np.mean([m["f1"] for m in per_class])),
        "weighted_precision": float(np.sum([m["precision"] * m["support"] for m in per_class]) / total_supp) if total_supp > 0 else 0.0,
        "weighted_recall": float(np.sum([m["recall"] * m["support"] for m in per_class]) / total_supp) if total_supp > 0 else 0.0,
        "weighted_f1": float(np.sum([m["f1"] * m["support"] for m in per_class]) / total_supp) if total_supp > 0 else 0.0,
        "per_class": per_class
    }


def save_plots_and_reports(metrics, y_true, y_pred, confidences, comparison_scores, class_names, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    cm = metrics["confusion_matrix"]
    num_classes = len(class_names)

    # 1. Confusion Matrix (Raw)
    fig, ax = plt.subplots(figsize=(max(8, num_classes * 0.9), max(7, num_classes * 0.8)))
    cax = ax.matshow(cm, cmap=plt.cm.Blues, alpha=0.85)
    fig.colorbar(cax)
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(class_names, rotation=45, ha="left", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylabel("True Class", fontsize=11, fontweight="bold")
    ax.set_title("Ensemble Confusion Matrix (Raw Counts)", fontsize=13, fontweight="bold", pad=20)
    thresh = cm.max() / 2.0 if cm.max() > 0 else 1
    for i in range(num_classes):
        for j in range(num_classes):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=300)
    plt.close(fig)

    # 2. Confusion Matrix (Normalized %)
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
    ax.set_title("Ensemble Normalized Confusion Matrix (%)", fontsize=13, fontweight="bold", pad=20)
    for i in range(num_classes):
        for j in range(num_classes):
            ax.text(j, i, f"{cm_norm[i, j]:.1f}%", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 50 else "black", fontsize=8, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix_normalized.png"), dpi=300)
    plt.close(fig)

    # 3. Per-Class Precision, Recall, F1
    fig, ax = plt.subplots(figsize=(max(10, num_classes * 1.1), 6))
    x = np.arange(num_classes)
    width = 0.26
    ax.bar(x - width, [m["precision"] for m in metrics["per_class"]], width, label="Precision", color="#2980b9")
    ax.bar(x, [m["recall"] for m in metrics["per_class"]], width, label="Recall", color="#27ae60")
    ax.bar(x + width, [m["f1"] for m in metrics["per_class"]], width, label="F1-Score", color="#c0392b")
    ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold")
    ax.set_title("Ensemble Per-Class Precision, Recall, and F1-Score", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=35, ha="right", fontsize=9)
    ax.set_ylim([0, 115])
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "per_class_metrics.png"), dpi=300)
    plt.close(fig)

    # 4. Individual vs Ensemble Accuracy Comparison Chart
    names = list(comparison_scores.keys())
    accs = list(comparison_scores.values())
    colors = ["#7f8c8d"] * (len(names) - 1) + ["#27ae60"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.bar(names, accs, color=colors, edgecolor="black", alpha=0.9)
    ax.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_ylim([0, 105])
    ax.set_title("Individual Models vs. Combined Ensemble Accuracy", fontsize=13, fontweight="bold")
    ax.tick_params(axis="x", rotation=20)
    for bar, val in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.2f}%", ha="center", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "model_vs_ensemble_comparison.png"), dpi=300)
    plt.close(fig)

    # 5. Confidence Distribution
    correct_mask = (np.array(y_true) == np.array(y_pred))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(np.array(confidences)[correct_mask], bins=25, alpha=0.7, label=f"Correct (n={correct_mask.sum()})", color="#27ae60", edgecolor="black")
    if (~correct_mask).any():
        ax.hist(np.array(confidences)[~correct_mask], bins=25, alpha=0.7, label=f"Incorrect (n={(~correct_mask).sum()})", color="#c0392b", edgecolor="black")
    ax.set_title("Ensemble Prediction Confidence Distribution", fontsize=13, fontweight="bold")
    ax.set_xlabel("Confidence Score", fontsize=11, fontweight="bold")
    ax.set_ylabel("Samples", fontsize=11, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "confidence_distribution.png"), dpi=300)
    plt.close(fig)

    # 6. Summary Table Image
    fig, ax = plt.subplots(figsize=(11, num_classes * 0.45 + 3.0))
    ax.axis("off")
    table_data = [
        [m["class"], f"{m['precision']:.2f}%", f"{m['recall']:.2f}%", f"{m['f1']:.2f}%", str(m["support"])]
        for m in metrics["per_class"]
    ]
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
        f.write("   3-MODEL ENSEMBLE EVALUATION REPORT\n")
        f.write("=" * 65 + "\n")
        for m_name, m_acc in comparison_scores.items():
            f.write(f"  {m_name:<30}: {m_acc:.2f}%\n")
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
# 5. ENSEMBLE EVALUATION CONTROLLER
# ==========================================
def evaluate_ensemble_on_folder(folder_name, active_configs):
    test_dir = os.path.join(BASE_TEST_DIR, folder_name)
    out_dir = os.path.join(OUTPUT_BASE_DIR, folder_name)

    if not os.path.exists(test_dir):
        print(f"[!] Folder '{test_dir}' not found, skipping.")
        return

    print("\n" + "=" * 65)
    print(f"   RUNNING 3-MODEL ENSEMBLE ON: '{test_dir}'")
    print("=" * 65)

    with open(active_configs[0]["class_file"], "r") as f:
        ref_classes = [line.strip() for line in f if line.strip()]

    data_transform = transforms.Compose([
        transforms.Resize(INPUT_SIZE),
        transforms.ToTensor()
    ])

    test_dataset = StrictImageDataset(test_dir, ref_classes, transform=data_transform)
    test_classes = test_dataset.classes
    print(f"[*] Total test images : {len(test_dataset)}")
    print(f"[*] Active classes    : {len(test_classes)} {test_classes}\n")

    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    y_true, all_paths, all_filenames = [], [], []
    for _, labels, paths, filenames in test_loader:
        y_true.extend(labels.numpy())
        all_paths.extend(paths)
        all_filenames.extend(filenames)
    y_true = np.array(y_true)

    model_probs_list = []
    model_weights = []
    comparison_scores = {}

    for cfg in active_configs:
        print(f"[*] Evaluating {cfg['name']} (weight={cfg['weight']})...")
        model = load_and_slice_model(cfg, test_classes)

        probs_chunks = []
        with torch.no_grad():
            for images, _, _, _ in test_loader:
                images = images.to(DEVICE)
                outputs = model(images)
                probs = torch.softmax(outputs, dim=1)
                probs_chunks.append(probs.cpu().numpy())

        probs_mat = np.concatenate(probs_chunks, axis=0)
        indiv_preds = np.argmax(probs_mat, axis=1)
        indiv_acc = float((indiv_preds == y_true).mean() * 100.0)
        print(f"    -> {cfg['name']} Accuracy: {indiv_acc:.2f}%")

        comparison_scores[cfg["name"]] = indiv_acc
        model_probs_list.append(probs_mat)
        model_weights.append(cfg["weight"])

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 1. Equal-Weight Soft Voting
    equal_probs = np.mean(model_probs_list, axis=0)
    equal_preds = np.argmax(equal_probs, axis=1)
    equal_acc = float((equal_preds == y_true).mean() * 100.0)

    # 2. Weighted Soft Voting
    norm_weights = np.array(model_weights) / np.sum(model_weights)
    weighted_probs = sum(w * p for w, p in zip(norm_weights, model_probs_list))
    weighted_preds = np.argmax(weighted_probs, axis=1)
    weighted_confs = np.max(weighted_probs, axis=1)
    weighted_acc = float((weighted_preds == y_true).mean() * 100.0)

    # 3. Hard Majority Voting (ties broken by weighted soft vote)
    all_indiv_preds = np.stack([np.argmax(p, axis=1) for p in model_probs_list], axis=0)
    hard_preds = []
    for i in range(len(y_true)):
        counts = np.bincount(all_indiv_preds[:, i], minlength=len(test_classes))
        max_votes = counts.max()
        if (counts == max_votes).sum() == 1:
            hard_preds.append(int(np.argmax(counts)))
        else:
            hard_preds.append(int(weighted_preds[i]))
    hard_preds = np.array(hard_preds)
    hard_acc = float((hard_preds == y_true).mean() * 100.0)

    comparison_scores["Hard Voting"] = hard_acc
    comparison_scores["Equal Soft Voting"] = equal_acc
    comparison_scores["Weighted Ensemble"] = weighted_acc

    print("\n" + "-" * 65)
    print(f"[+] COMPARISON SUMMARY ON '{folder_name}':")
    for k, v in comparison_scores.items():
        print(f"    - {k:<25}: {v:.2f}%")
    print("-" * 65)

    metrics = compute_all_metrics(y_true, weighted_preds, test_classes)
    save_plots_and_reports(metrics, y_true, weighted_preds, weighted_confs, comparison_scores, test_classes, out_dir)

    csv_path = os.path.join(out_dir, "predictions_detailed.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Filename", "FilePath", "True_Class", "Predicted_Class", "Confidence_%", "Is_Correct"])
        writer.writeheader()
        for p, fn, t_idx, p_idx, conf in zip(all_paths, all_filenames, y_true, weighted_preds, weighted_confs):
            writer.writerow({
                "Filename": fn,
                "FilePath": p,
                "True_Class": test_classes[t_idx],
                "Predicted_Class": test_classes[p_idx],
                "Confidence_%": f"{conf * 100.0:.2f}",
                "Is_Correct": "YES" if t_idx == p_idx else "NO"
            })

    print(f"\n[+] All ensemble charts, comparison plot & CSV saved in: '{out_dir}/'")


def main():
    active_configs = [
        cfg for cfg in ENSEMBLE_MODELS
        if os.path.exists(cfg["model_path"]) and os.path.exists(cfg["class_file"])
    ]
    if not active_configs:
        raise FileNotFoundError(f"No valid model checkpoints found in '{PROJECT_ROOT / 'model'}'!")

    print(f"[*] Found {len(active_configs)} trained models for ensemble:")
    for cfg in active_configs:
        print(f"    - {cfg['name']}: {cfg['model_path']}")

    for folder in TEST_FOLDERS:
        evaluate_ensemble_on_folder(folder, active_configs)


if __name__ == "__main__":
    main()