import csv
import os
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc as sk_auc
from sklearn.metrics import roc_curve

try:
    import swanlab
except ImportError:
    swanlab = None


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _to_swanlab_image(image_path: str):
    if swanlab is None:
        return None
    try:
        return swanlab.Image(image_path)
    except Exception:
        return None


def _safe_log(payload: Dict, step: Optional[int] = None) -> None:
    if swanlab is None:
        return
    try:
        if step is None:
            swanlab.log(payload)
        else:
            swanlab.log(payload, step=step)
    except Exception:
        pass


def build_swanlab_project(config_module) -> str:
    custom_project = getattr(config_module, "swanlab_project", "")
    if custom_project:
        return custom_project
    return f"classification_{config_module.task_name}_cv"


def build_swanlab_run_name(config_module, fold_idx: int) -> str:
    return f"{config_module.model_name}_{config_module.task_name}_fold{fold_idx}"


def build_run_config(config_module, fold_idx: int) -> Dict:
    scheduler_name = "cosine_warm_restarts" if getattr(config_module, "cosineLR", False) else "none"
    return {
        "task_name": config_module.task_name,
        "dataset_name": config_module.dataset_name,
        "model_name": config_module.model_name,
        "fold": fold_idx,
        "kfold": config_module.kfold,
        "seed": config_module.seed,
        "learning_rate": config_module.learning_rate,
        "batch_size": config_module.batch_size,
        "epochs": config_module.epochs,
        "image_size": list(config_module.image_size) if isinstance(config_module.image_size, tuple) else config_module.image_size,
        "modalities": config_module.modalities,
        "num_classes": config_module.num_classes,
        "optimizer": getattr(config_module, "optimizer", "adam"),
        "scheduler": getattr(config_module, "scheduler", scheduler_name),
        "weight_decay": config_module.weight_decay,
        "pretrained": config_module.pretrained,
        "dropout": config_module.dropout,
    }


def init_swanlab_run(config_module, fold_idx: int):
    if not getattr(config_module, "use_swanlab", False) or swanlab is None:
        return None
    run = swanlab.init(
        project=build_swanlab_project(config_module),
        workspace=getattr(config_module, "swanlab_workspace", None),
        experiment_name=build_swanlab_run_name(config_module, fold_idx),
        mode=getattr(config_module, "swanlab_mode", "cloud"),
        config=build_run_config(config_module, fold_idx),
    )
    return run


def log_epoch_metrics(metrics: Dict, step: Optional[int] = None) -> None:
    _safe_log(metrics, step=step)


def log_best_metrics(best_metrics: Dict) -> None:
    _safe_log(best_metrics)


def save_error_samples_csv(rows: List[Dict], output_path: str) -> Optional[str]:
    if not rows:
        return None
    _ensure_dir(os.path.dirname(output_path))
    fieldnames = ["patient_id", "true_label", "pred_label", "pred_score"]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return output_path


def plot_and_log_confusion_matrix(conf_mat: np.ndarray, fold_idx: int, output_dir: str, class_names: Optional[Sequence[str]] = None) -> Optional[str]:
    if conf_mat is None:
        return None
    _ensure_dir(output_dir)
    fig, ax = plt.subplots(figsize=(5, 4), dpi=150)
    im = ax.imshow(conf_mat, cmap="Blues")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    n = conf_mat.shape[0]
    if class_names is None:
        class_names = [str(i) for i in range(n)]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Fold {fold_idx} Confusion Matrix")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, int(conf_mat[i, j]), ha="center", va="center", color="black", fontsize=8)
    fig.tight_layout()
    output_path = os.path.join(output_dir, f"fold{fold_idx}_confusion_matrix.png")
    fig.savefig(output_path)
    plt.close(fig)
    image = _to_swanlab_image(output_path)
    if image is not None:
        _safe_log({f"best/confusion_matrix_fold{fold_idx}": image})
    return output_path


def plot_and_log_roc_curve(targets: np.ndarray, probs: np.ndarray, fold_idx: int, output_dir: str) -> Optional[float]:
    if probs is None or targets is None:
        return None
    if probs.ndim != 2 or probs.shape[1] < 2:
        return None
    _ensure_dir(output_dir)
    try:
        fpr, tpr, _ = roc_curve(targets, probs[:, 1])
        roc_auc = sk_auc(fpr, tpr)
    except Exception:
        return None

    fig, ax = plt.subplots(figsize=(5, 4), dpi=150)
    ax.plot(fpr, tpr, label=f"AUC={roc_auc:.4f}", linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"Fold {fold_idx} ROC")
    ax.legend(loc="lower right")
    fig.tight_layout()
    output_path = os.path.join(output_dir, f"fold{fold_idx}_roc.png")
    fig.savefig(output_path)
    plt.close(fig)

    image = _to_swanlab_image(output_path)
    if image is not None:
        _safe_log({f"best/roc_curve_fold{fold_idx}": image, f"best/roc_auc_fold{fold_idx}": float(roc_auc)})
    else:
        _safe_log({f"best/roc_auc_fold{fold_idx}": float(roc_auc)})
    return float(roc_auc)


def plot_and_log_cv_summary(fold_accs: List[float], fold_aucs: List[float], fold_f1s: List[float], output_dir: str) -> Optional[str]:
    if not fold_accs:
        return None
    _ensure_dir(output_dir)
    x = np.arange(len(fold_accs))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    ax.bar(x - width, fold_accs, width=width, label="ACC")
    ax.bar(x, fold_f1s, width=width, label="F1")
    if len(fold_aucs) == len(fold_accs):
        ax.bar(x + width, fold_aucs, width=width, label="AUC")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold{i}" for i in range(len(fold_accs))])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("5-Fold CV Summary")
    ax.legend()
    fig.tight_layout()
    output_path = os.path.join(output_dir, "cv_summary_bar.png")
    fig.savefig(output_path)
    plt.close(fig)

    image = _to_swanlab_image(output_path)
    if image is not None:
        _safe_log({"cv/summary_bar": image})
    return output_path


def log_cv_summary(summary: Dict, fold_lists: Dict[str, List[float]]) -> None:
    payload = {}
    payload.update(summary)
    payload.update(fold_lists)
    _safe_log(payload)
