# import logging
# import os
# import random
# import warnings

# import numpy as np
# import torch
# import torch.optim
# from sklearn.metrics import confusion_matrix
# from sklearn.model_selection import StratifiedKFold
# from torch.backends import cudnn
# from torch.utils.data import DataLoader

# import Config as config
# from Load_Dataset import build_dataset_from_config
# from swanlab_utils import (
#     build_run_config,
#     build_swanlab_project,
#     build_swanlab_run_name,
#     init_swanlab_run,
#     log_best_metrics,
#     log_cv_summary,
#     log_epoch_metrics,
#     plot_and_log_confusion_matrix,
#     plot_and_log_cv_summary,
#     plot_and_log_roc_curve,
#     save_error_samples_csv,
# )
# from train_one_epoch import train_one_epoch
# from utils import ClassificationLoss, CosineAnnealingWarmRestarts, build_model

# warnings.filterwarnings("ignore")
# try:
#     import swanlab
# except ImportError:
#     swanlab = None


# def logger_config(log_path):
#     loggerr = logging.getLogger()
#     loggerr.handlers = []
#     loggerr.setLevel(level=logging.INFO)
#     handler = logging.FileHandler(log_path, encoding="UTF-8")
#     handler.setLevel(logging.INFO)
#     formatter = logging.Formatter("%(message)s")
#     handler.setFormatter(formatter)
#     console = logging.StreamHandler()
#     console.setLevel(logging.INFO)
#     loggerr.addHandler(handler)
#     loggerr.addHandler(console)
#     return loggerr


# def save_checkpoint(state, save_path):
#     logger.info("\t Saving to {}".format(save_path))
#     if not os.path.isdir(save_path):
#         os.makedirs(save_path)
#     model = state["model"]
#     if state["best_model"]:
#         filename = save_path + "/" + "best_model-{}.pth.tar".format(model)
#     else:
#         filename = save_path + "/" + "model-{}-{:02d}.pth.tar".format(model, state["epoch"])
#     torch.save(state, filename)


# def worker_init_fn(worker_id):
#     random.seed(config.seed + worker_id)


# def build_dataset(split_patients):
#     return build_dataset_from_config(config_module=config, split_patients=split_patients, is_test=False)


# def _to_float(value, default=np.nan):
#     try:
#         return float(value)
#     except (TypeError, ValueError):
#         return float(default)


# def _safe_mean(values):
#     if len(values) == 0:
#         return float("nan")
#     arr = np.asarray(values, dtype=float)
#     return float(np.nanmean(arr))


# def _safe_std(values):
#     if len(values) == 0:
#         return float("nan")
#     arr = np.asarray(values, dtype=float)
#     return float(np.nanstd(arr))


# def _build_error_rows(patient_ids, targets, preds, probs):
#     if not patient_ids or len(patient_ids) != len(targets):
#         return []
#     error_rows = []
#     for i in range(len(targets)):
#         true_label = int(targets[i])
#         pred_label = int(preds[i])
#         if true_label == pred_label:
#             continue
#         if probs.ndim == 2 and probs.shape[1] > pred_label:
#             pred_score = float(probs[i, pred_label])
#         else:
#             pred_score = float("nan")
#         error_rows.append(
#             {
#                 "patient_id": str(patient_ids[i]),
#                 "true_label": true_label,
#                 "pred_label": pred_label,
#                 "pred_score": pred_score,
#             }
#         )
#     return error_rows


# def _is_finite_number(value):
#     try:
#         return np.isfinite(float(value))
#     except (TypeError, ValueError):
#         return False


# def _select_metric_name():
#     metric_name = getattr(config, "best_model_metric", None)
#     if metric_name:
#         return str(metric_name).lower()
#     if int(getattr(config, "num_classes", 2)) == 2:
#         return "auc"
#     return "acc"


# def _selection_score(val_metrics):
#     metric_name = _select_metric_name()
#     if metric_name == "auc":
#         auc_value = val_metrics.get("auc", np.nan)
#         if _is_finite_number(auc_value):
#             return float(auc_value)
#         # AUC 无法计算时自动回退到 F1，保证训练不中断且逻辑稳定
#         return float(val_metrics.get("f1", 0.0))
#     if metric_name == "f1":
#         return float(val_metrics.get("f1", 0.0))
#     if metric_name == "loss":
#         return -float(val_metrics.get("loss_proxy", 0.0))
#     return float(val_metrics.get("acc", 0.0))


# def _init_summary_run():
#     if not config.use_swanlab or swanlab is None:
#         return None
#     return swanlab.init(
#         project=build_swanlab_project(config),
#         workspace=getattr(config, "swanlab_workspace", None),
#         experiment_name=f"{config.model_name}_{config.task_name}_cv_summary",
#         mode=getattr(config, "swanlab_mode", "cloud"),
#         config=build_run_config(config, fold_idx=-1),
#     )


# def _build_binary_diagnosis(targets, preds, probs):
#     if targets is None or preds is None or len(targets) == 0:
#         return None
#     targets = np.asarray(targets).astype(int)
#     preds = np.asarray(preds).astype(int)
#     cm = confusion_matrix(targets, preds, labels=[0, 1])
#     tn, fp, fn, tp = cm.ravel()
#     diag = {
#         "val/diag_pred_pos_rate": float(np.mean(preds == 1)),
#         "val/diag_true_pos_rate": float(np.mean(targets == 1)),
#         "val/diag_tp": int(tp),
#         "val/diag_fp": int(fp),
#         "val/diag_fn": int(fn),
#         "val/diag_tn": int(tn),
#     }
#     # 额外提供阈值扫描结果，帮助解释“为什么f1低”
#     if probs is not None and np.asarray(probs).ndim == 2 and np.asarray(probs).shape[1] >= 2:
#         p1 = np.asarray(probs)[:, 1]
#         best_thr = 0.5
#         best_f1 = 0.0
#         for thr in np.linspace(0.05, 0.95, 19):
#             pred_thr = (p1 >= thr).astype(int)
#             tp_t = np.sum((pred_thr == 1) & (targets == 1))
#             fp_t = np.sum((pred_thr == 1) & (targets == 0))
#             fn_t = np.sum((pred_thr == 0) & (targets == 1))
#             precision = tp_t / (tp_t + fp_t + 1e-8)
#             recall = tp_t / (tp_t + fn_t + 1e-8)
#             f1 = 2 * precision * recall / (precision + recall + 1e-8)
#             if f1 > best_f1:
#                 best_f1 = float(f1)
#                 best_thr = float(thr)
#         diag["val/diag_best_f1_by_threshold"] = best_f1
#         diag["val/diag_best_threshold"] = best_thr
#     return diag


# def main_loop(train_loader, val_loader, batch_size=config.batch_size, model_type="", fold_idx=0, fold_id=1, use_swanlab=False, kfold=0):
#     lr = config.learning_rate
#     logger.info(model_type)
#     model = build_model(
#         model_name=model_type,
#         spatial_dims=config.spatial_dims,
#         in_channels=config.in_channels,
#         num_classes=config.num_classes,
#         pretrained=config.pretrained,
#         dropout=config.dropout,
#     )
#     model = model.cuda()

#     criterion = ClassificationLoss()
#     optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=config.weight_decay)

#     if config.cosineLR:
#         lr_scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=2, T_mult=2, eta_min=0)
#     else:
#         lr_scheduler = None

#     run = init_swanlab_run(config, fold_idx=fold_idx) if use_swanlab else None
#     swanlab_ema_state = {}

#     best_score = float("-inf")
#     best_epoch = 1
#     best_val_loss = float("inf")
#     best_val_metrics = {"acc": 0.0, "auc": float("nan"), "f1": 0.0, "precision": 0.0, "recall": 0.0}
#     best_val_outputs = {"targets": np.array([]), "preds": np.array([]), "probs": np.array([]), "patient_ids": []}
#     early_stopping_count = 0

#     for epoch in range(config.epochs):
#         logger.info(
#             "\n========= {} | Fold [{}/{}] | Epoch [{}/{}] =========".format(
#                 config.model_name, fold_id, kfold, epoch + 1, config.epochs
#             )
#         )
#         logger.info(config.session_name)

#         model.train(True)
#         logger.info("Training with batch size : {}".format(batch_size))
#         train_loss, train_metrics, _ = train_one_epoch(
#             train_loader, model, criterion, optimizer, run, epoch, None, fold_id, kfold, logger, swanlab_ema_state
#         )

#         logger.info("Validation")
#         with torch.no_grad():
#             model.eval()
#             val_loss, val_metrics, val_outputs = train_one_epoch(
#                 val_loader, model, criterion, optimizer, run, epoch, lr_scheduler, fold_id, kfold, logger, swanlab_ema_state
#             )

#         current_lr = min(g["lr"] for g in optimizer.param_groups)
#         epoch_payload = {
#             "epoch": epoch + 1,
#             "train/loss": _to_float(train_loss, default=0.0),
#             "val/loss": _to_float(val_loss, default=0.0),
#             "val/acc": _to_float(val_metrics.get("acc"), default=0.0),
#             "val/auc": _to_float(val_metrics.get("auc"), default=np.nan),
#             "val/f1": _to_float(val_metrics.get("f1"), default=0.0),
#             "val/precision": _to_float(val_metrics.get("precision"), default=0.0),
#             "val/recall": _to_float(val_metrics.get("recall"), default=0.0),
#             "lr": _to_float(current_lr, default=0.0),
#         }
#         if run is not None:
#             log_epoch_metrics(epoch_payload, step=epoch + 1)

#         if config.num_classes == 2:
#             diag = _build_binary_diagnosis(
#                 targets=val_outputs.get("targets"),
#                 preds=val_outputs.get("preds"),
#                 probs=val_outputs.get("probs"),
#             )
#             if diag is not None:
#                 logger.info(
#                     "ValDiag | pos_pred_rate={:.4f} pos_true_rate={:.4f} TP={} FP={} FN={} TN={} bestF1@thr={:.4f}@{:.2f}".format(
#                         diag["val/diag_pred_pos_rate"],
#                         diag["val/diag_true_pos_rate"],
#                         diag["val/diag_tp"],
#                         diag["val/diag_fp"],
#                         diag["val/diag_fn"],
#                         diag["val/diag_tn"],
#                         diag.get("val/diag_best_f1_by_threshold", 0.0),
#                         diag.get("val/diag_best_threshold", 0.5),
#                     )
#                 )
#                 if run is not None:
#                     log_epoch_metrics(diag, step=epoch + 1)

#         logger.info(
#             "Train Loss: {:.4f} | Val Loss: {:.4f} | Val Acc: {:.4f} | Val AUC: {:.4f} | Val F1: {:.4f}".format(
#                 train_loss,
#                 val_loss,
#                 val_metrics["acc"],
#                 val_metrics["auc"],
#                 val_metrics["f1"],
#             )
#         )

#         val_acc = _to_float(val_metrics["acc"], default=0.0)
#         val_metrics["loss_proxy"] = float(val_loss)
#         current_score = _selection_score(val_metrics)
#         if current_score > best_score:
#             logger.info(
#                 "\t Saving best model, selection metric improved from: {:.4f} to {:.4f} (metric={})".format(
#                     best_score if np.isfinite(best_score) else 0.0,
#                     current_score,
#                     _select_metric_name(),
#                 )
#             )
#             best_score = current_score
#             best_epoch = epoch + 1
#             best_val_loss = float(val_loss)
#             best_val_metrics = {
#                 "acc": _to_float(val_metrics.get("acc"), default=0.0),
#                 "auc": _to_float(val_metrics.get("auc"), default=np.nan),
#                 "f1": _to_float(val_metrics.get("f1"), default=0.0),
#                 "precision": _to_float(val_metrics.get("precision"), default=0.0),
#                 "recall": _to_float(val_metrics.get("recall"), default=0.0),
#                 "confusion_matrix": val_metrics.get("confusion_matrix"),
#             }
#             best_val_outputs = {
#                 "targets": np.array(val_outputs["targets"]).copy(),
#                 "preds": np.array(val_outputs["preds"]).copy(),
#                 "probs": np.array(val_outputs["probs"]).copy(),
#                 "patient_ids": list(val_outputs["patient_ids"]),
#             }
#             early_stopping_count = 0
#             save_checkpoint(
#                 {
#                     "epoch": epoch,
#                     "best_model": True,
#                     "model": model_type,
#                     "state_dict": model.state_dict(),
#                     "val_loss": val_loss,
#                     "val_metrics": val_metrics,
#                     "optimizer": optimizer.state_dict(),
#                 },
#                 config.model_path + "fold_" + str(fold_id) + "/",
#             )
#         else:
#             early_stopping_count += 1
#             logger.info(
#                 "\t Val {0}:{1:.4f} does not improve, best {0}:{2:.4f} @ epoch {3}".format(
#                     _select_metric_name(), current_score, best_score, best_epoch
#                 )
#             )
#         logger.info("\t early_stopping_count: {}/{}".format(early_stopping_count, config.early_stopping_patience))

#         if early_stopping_count > config.early_stopping_patience:
#             logger.info("\t early_stopping!")
#             break

#     best_payload = {
#         "best/epoch": int(best_epoch),
#         "best/val_acc": _to_float(best_val_metrics.get("acc"), default=0.0),
#         "best/val_auc": _to_float(best_val_metrics.get("auc"), default=np.nan),
#         "best/val_f1": _to_float(best_val_metrics.get("f1"), default=0.0),
#         "best/val_precision": _to_float(best_val_metrics.get("precision"), default=0.0),
#         "best/val_recall": _to_float(best_val_metrics.get("recall"), default=0.0),
#     }
#     if run is not None:
#         log_best_metrics(best_payload)

#     vis_dir = os.path.join(config.save_path, "swanlab_artifacts", f"fold_{fold_id}")
#     cm_path = plot_and_log_confusion_matrix(
#         conf_mat=best_val_metrics.get("confusion_matrix"),
#         fold_idx=fold_idx,
#         output_dir=vis_dir,
#     )
#     roc_auc_from_curve = None
#     if config.num_classes == 2 and len(best_val_outputs["targets"]) > 0:
#         roc_auc_from_curve = plot_and_log_roc_curve(
#             targets=best_val_outputs["targets"],
#             probs=best_val_outputs["probs"],
#             fold_idx=fold_idx,
#             output_dir=vis_dir,
#         )
#     if roc_auc_from_curve is not None:
#         best_payload["best/val_auc"] = float(roc_auc_from_curve)

#     error_rows = _build_error_rows(
#         patient_ids=best_val_outputs["patient_ids"],
#         targets=best_val_outputs["targets"],
#         preds=best_val_outputs["preds"],
#         probs=best_val_outputs["probs"],
#     )
#     error_csv_path = save_error_samples_csv(
#         rows=error_rows,
#         output_path=os.path.join(vis_dir, f"fold{fold_id}_error_samples.csv"),
#     )
#     if run is not None and error_csv_path is not None:
#         if swanlab is not None:
#             try:
#                 table = swanlab.Table(columns=["patient_id", "true_label", "pred_label", "pred_score"], data=[
#                     [r["patient_id"], r["true_label"], r["pred_label"], r["pred_score"]] for r in error_rows
#                 ])
#                 swanlab.log({f"best/error_samples_fold{fold_idx}": table})
#             except Exception:
#                 swanlab.log({f"best/error_samples_csv_fold{fold_idx}": error_csv_path})

#     if run is not None:
#         swanlab.finish()

#     logger.info(
#         "Fold {} best @ epoch {} | Loss: {:.4f} Acc: {:.4f} F1: {:.4f} AUC: {:.4f} | CM: {} | ErrorCSV: {}".format(
#             fold_id,
#             best_epoch,
#             best_val_loss,
#             best_payload["best/val_acc"],
#             best_payload["best/val_f1"],
#             best_payload["best/val_auc"],
#             cm_path if cm_path else "None",
#             error_csv_path if error_csv_path else "None",
#         )
#     )

#     return {
#         "epoch": best_epoch,
#         "val_loss": best_val_loss,
#         "acc": best_payload["best/val_acc"],
#         "auc": best_payload["best/val_auc"],
#         "f1": best_payload["best/val_f1"],
#         "precision": best_payload["best/val_precision"],
#         "recall": best_payload["best/val_recall"],
#     }


# if __name__ == "__main__":
#     deterministic = False
#     if not deterministic:
#         cudnn.benchmark = True
#         cudnn.deterministic = False
#     else:
#         cudnn.benchmark = False
#         cudnn.deterministic = True

#     random.seed(config.seed)
#     np.random.seed(config.seed)
#     torch.manual_seed(config.seed)
#     torch.cuda.manual_seed(config.seed)
#     torch.cuda.manual_seed_all(config.seed)

#     if not os.path.isdir(config.save_path):
#         os.makedirs(config.save_path)

#     logger = logger_config(log_path=config.logger_path)
#     logger.info(
#         "[ConfigCheck] config_file={} task_name={} num_classes={} best_model_metric={}".format(
#             getattr(config, "__file__", "unknown"),
#             getattr(config, "task_name", "unknown"),
#             getattr(config, "num_classes", "unknown"),
#             _select_metric_name(),
#         )
#     )

#     full_dataset = build_dataset(split_patients=None)
#     patient_ids = np.array(full_dataset.patient_list)
#     kfold = config.kfold
#     full_labels = np.array([int(full_dataset.label_dict[str(pid)]) for pid in patient_ids])
#     kf = StratifiedKFold(n_splits=kfold, shuffle=True, random_state=config.seed)
#     fold_best_results = []

#     for fold_idx, (train_index, val_index) in enumerate(kf.split(patient_ids, full_labels)):
#         fold_id = fold_idx + 1
#         train_patients = patient_ids[train_index]
#         val_patients = patient_ids[val_index]
#         np.savetxt(config.save_path + "val_fold_" + str(fold_id) + ".txt", val_patients, "%s")
#         logger.info(
#             "Total Nums: {}, train: {}, val: {}".format(len(patient_ids), len(train_patients), len(val_patients))
#         )

#         train_dataset = build_dataset(split_patients=train_patients)
#         val_dataset = build_dataset(split_patients=val_patients)
#         train_loader = DataLoader(
#             train_dataset,
#             batch_size=config.batch_size,
#             shuffle=True,
#             worker_init_fn=worker_init_fn,
#             num_workers=config.num_workers,
#             pin_memory=True,
#         )
#         val_loader = DataLoader(
#             val_dataset,
#             batch_size=config.batch_size,
#             shuffle=False,
#             worker_init_fn=worker_init_fn,
#             num_workers=config.num_workers,
#             pin_memory=True,
#         )

#         fold_best = main_loop(
#             train_loader=train_loader,
#             val_loader=val_loader,
#             model_type=config.model_name,
#             fold_idx=fold_idx,
#             fold_id=fold_id,
#             use_swanlab=config.use_swanlab,
#             kfold=kfold,
#         )
#         fold_best_results.append(fold_best)

#     fold_accs = [x["acc"] for x in fold_best_results]
#     fold_aucs = [x["auc"] for x in fold_best_results]
#     fold_f1s = [x["f1"] for x in fold_best_results]
#     fold_precisions = [x["precision"] for x in fold_best_results]
#     fold_recalls = [x["recall"] for x in fold_best_results]

#     for j, fold_best in enumerate(fold_best_results, 1):
#         logging.info(
#             "fold {0}: epoch {1}, loss {2:.4f}, acc {3:.4f}, auc {4:.4f}, f1 {5:.4f}, precision {6:.4f}, recall {7:.4f}".format(
#                 j,
#                 fold_best["epoch"],
#                 fold_best["val_loss"],
#                 fold_best["acc"],
#                 fold_best["auc"],
#                 fold_best["f1"],
#                 fold_best["precision"],
#                 fold_best["recall"],
#             )
#         )

#     cv_summary = {
#         "cv/acc_mean": _safe_mean(fold_accs),
#         "cv/acc_std": _safe_std(fold_accs),
#         "cv/auc_mean": _safe_mean(fold_aucs),
#         "cv/auc_std": _safe_std(fold_aucs),
#         "cv/f1_mean": _safe_mean(fold_f1s),
#         "cv/f1_std": _safe_std(fold_f1s),
#         "cv/precision_mean": _safe_mean(fold_precisions),
#         "cv/precision_std": _safe_std(fold_precisions),
#         "cv/recall_mean": _safe_mean(fold_recalls),
#         "cv/recall_std": _safe_std(fold_recalls),
#     }
#     fold_lists = {
#         "fold_accs": fold_accs,
#         "fold_aucs": fold_aucs,
#         "fold_f1s": fold_f1s,
#     }

#     logging.info(
#         "CV summary | acc {:.4f}+/-{:.4f} | auc {:.4f}+/-{:.4f} | f1 {:.4f}+/-{:.4f} | precision {:.4f}+/-{:.4f} | recall {:.4f}+/-{:.4f}".format(
#             cv_summary["cv/acc_mean"],
#             cv_summary["cv/acc_std"],
#             cv_summary["cv/auc_mean"],
#             cv_summary["cv/auc_std"],
#             cv_summary["cv/f1_mean"],
#             cv_summary["cv/f1_std"],
#             cv_summary["cv/precision_mean"],
#             cv_summary["cv/precision_std"],
#             cv_summary["cv/recall_mean"],
#             cv_summary["cv/recall_std"],
#         )
#     )

#     summary_run = _init_summary_run()
#     if summary_run is not None:
#         log_cv_summary(summary=cv_summary, fold_lists=fold_lists)
#         plot_and_log_cv_summary(
#             fold_accs=fold_accs,
#             fold_aucs=fold_aucs,
#             fold_f1s=fold_f1s,
#             output_dir=os.path.join(config.save_path, "swanlab_artifacts"),
#         )
#         swanlab.finish()

import logging
import os
import random
import warnings

import numpy as np
import torch
import torch.optim
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from torch.backends import cudnn
from torch.utils.data import DataLoader

import Config as config
from Load_Dataset import build_dataset_from_config
from swanlab_utils import (
    build_run_config,
    build_swanlab_project,
    build_swanlab_run_name,
    init_swanlab_run,
    log_best_metrics,
    log_cv_summary,
    log_epoch_metrics,
    plot_and_log_confusion_matrix,
    plot_and_log_cv_summary,
    plot_and_log_roc_curve,
    save_error_samples_csv,
)
from train_one_epoch import train_one_epoch
from utils import ClassificationLoss, CosineAnnealingWarmRestarts, build_model

warnings.filterwarnings("ignore")
try:
    import swanlab
except ImportError:
    swanlab = None


def logger_config(log_path):
    loggerr = logging.getLogger()
    loggerr.handlers = []
    loggerr.setLevel(level=logging.INFO)
    handler = logging.FileHandler(log_path, encoding="UTF-8")
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter("%(message)s")
    handler.setFormatter(formatter)
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    loggerr.addHandler(handler)
    loggerr.addHandler(console)
    return loggerr


def save_checkpoint(state, save_path):
    logger.info("\t Saving to {}".format(save_path))
    if not os.path.isdir(save_path):
        os.makedirs(save_path)
    model = state["model"]
    if state["best_model"]:
        filename = save_path + "/" + "best_model-{}.pth.tar".format(model)
    else:
        filename = save_path + "/" + "model-{}-{:02d}.pth.tar".format(model, state["epoch"])
    torch.save(state, filename)


def worker_init_fn(worker_id):
    random.seed(config.seed + worker_id)


def build_dataset(split_patients):
    return build_dataset_from_config(config_module=config, split_patients=split_patients, is_test=False)


def _to_float(value, default=np.nan):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _safe_mean(values):
    if len(values) == 0:
        return float("nan")
    arr = np.asarray(values, dtype=float)
    return float(np.nanmean(arr))


def _safe_std(values):
    if len(values) == 0:
        return float("nan")
    arr = np.asarray(values, dtype=float)
    return float(np.nanstd(arr))


def _build_error_rows(patient_ids, targets, preds, probs):
    if not patient_ids or len(patient_ids) != len(targets):
        return []
    error_rows = []
    for i in range(len(targets)):
        true_label = int(targets[i])
        pred_label = int(preds[i])
        if true_label == pred_label:
            continue
        if probs.ndim == 2 and probs.shape[1] > pred_label:
            pred_score = float(probs[i, pred_label])
        else:
            pred_score = float("nan")
        error_rows.append(
            {
                "patient_id": str(patient_ids[i]),
                "true_label": true_label,
                "pred_label": pred_label,
                "pred_score": pred_score,
            }
        )
    return error_rows


def _is_finite_number(value):
    try:
        return np.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _select_metric_name():
    metric_name = getattr(config, "best_model_metric", None)
    if metric_name:
        return str(metric_name).lower()
    if int(getattr(config, "num_classes", 2)) == 2:
        return "auc"
    return "acc"


def _selection_score(val_metrics):
    metric_name = _select_metric_name()
    if metric_name == "auc":
        auc_value = val_metrics.get("auc", np.nan)
        if _is_finite_number(auc_value):
            return float(auc_value)
        # AUC 无法计算时自动回退到 F1，保证训练不中断且逻辑稳定
        return float(val_metrics.get("f1", 0.0))
    if metric_name == "f1":
        return float(val_metrics.get("f1", 0.0))
    if metric_name == "loss":
        return -float(val_metrics.get("loss_proxy", 0.0))
    return float(val_metrics.get("acc", 0.0))


def _init_summary_run():
    if not config.use_swanlab or swanlab is None:
        return None
    return swanlab.init(
        project=build_swanlab_project(config),
        workspace=getattr(config, "swanlab_workspace", None),
        experiment_name=f"{config.model_name}_{config.task_name}_cv_summary",
        mode=getattr(config, "swanlab_mode", "cloud"),
        config=build_run_config(config, fold_idx=-1),
    )


def _build_binary_diagnosis(targets, preds, probs):
    if targets is None or preds is None or len(targets) == 0:
        return None
    targets = np.asarray(targets).astype(int)
    preds = np.asarray(preds).astype(int)
    cm = confusion_matrix(targets, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    diag = {
        "val/diag_pred_pos_rate": float(np.mean(preds == 1)),
        "val/diag_true_pos_rate": float(np.mean(targets == 1)),
        "val/diag_tp": int(tp),
        "val/diag_fp": int(fp),
        "val/diag_fn": int(fn),
        "val/diag_tn": int(tn),
    }
    # 额外提供阈值扫描结果，帮助解释“为什么f1低”
    if probs is not None and np.asarray(probs).ndim == 2 and np.asarray(probs).shape[1] >= 2:
        p1 = np.asarray(probs)[:, 1]
        best_thr = 0.5
        best_f1 = 0.0
        for thr in np.linspace(0.05, 0.95, 19):
            pred_thr = (p1 >= thr).astype(int)
            tp_t = np.sum((pred_thr == 1) & (targets == 1))
            fp_t = np.sum((pred_thr == 1) & (targets == 0))
            fn_t = np.sum((pred_thr == 0) & (targets == 1))
            precision = tp_t / (tp_t + fp_t + 1e-8)
            recall = tp_t / (tp_t + fn_t + 1e-8)
            f1 = 2 * precision * recall / (precision + recall + 1e-8)
            if f1 > best_f1:
                best_f1 = float(f1)
                best_thr = float(thr)
        diag["val/diag_best_f1_by_threshold"] = best_f1
        diag["val/diag_best_threshold"] = best_thr
    return diag


def _extract_labels_from_dataset(dataset):
    if hasattr(dataset, "patient_list") and hasattr(dataset, "label_dict"):
        try:
            return np.asarray([int(dataset.label_dict[str(pid)]) for pid in dataset.patient_list], dtype=np.int64)
        except Exception:
            pass
    for attr in ["labels", "targets", "y"]:
        if hasattr(dataset, attr):
            values = getattr(dataset, attr)
            try:
                return np.asarray(values, dtype=np.int64)
            except Exception:
                continue
    return np.asarray([], dtype=np.int64)


def _compute_loss_weights(train_dataset, num_classes):
    labels = _extract_labels_from_dataset(train_dataset)
    if labels.size == 0:
        class_counts = np.zeros(num_classes, dtype=np.int64)
    else:
        class_counts = np.bincount(labels, minlength=num_classes).astype(np.int64)

    safe_counts = np.maximum(class_counts.astype(np.float64), 1.0)
    class_weights = safe_counts.sum() / (len(safe_counts) * safe_counts)
    class_weights = class_weights / (np.mean(class_weights) + 1e-12)

    bce_pos_weight = 1.0
    if num_classes == 2:
        neg_count = float(safe_counts[0])
        pos_count = float(safe_counts[1])
        bce_pos_weight = neg_count / pos_count

    return class_counts, class_weights.astype(np.float32), float(bce_pos_weight)


def main_loop(train_loader, val_loader, batch_size=config.batch_size, model_type="", fold_idx=0, fold_id=1, use_swanlab=False, kfold=0):
    lr = config.learning_rate
    logger.info(model_type)
    model = build_model(
        model_name=model_type,
        spatial_dims=config.spatial_dims,
        in_channels=config.in_channels,
        num_classes=config.num_classes,
        pretrained=config.pretrained,
        dropout=config.dropout,
    )
    model = model.cuda()

    class_counts, class_weights, bce_pos_weight = _compute_loss_weights(train_loader.dataset, int(config.num_classes))
    gamma = float(getattr(config, "focal_gamma", 2.0))
    label_smoothing = float(getattr(config, "label_smoothing", 0.0))
    if config.num_classes == 2:
        criterion = ClassificationLoss(
            num_classes=2,
            bce_pos_weight=bce_pos_weight,
            gamma=0.0,
        )
        logger.info(
            "[Loss] binary BCEWithLogits | class_counts={} | pos_weight(neg/pos)={:.6f}".format(
                class_counts.tolist(), bce_pos_weight
            )
        )
    else:
        criterion = ClassificationLoss(
            num_classes=int(config.num_classes),
            class_weights=class_weights,
            label_smoothing=label_smoothing,
            gamma=gamma,
        )
        logger.info(
            "[Loss] multi-class weighted CE + focal | class_counts={} | class_weights={} | gamma={:.4f}".format(
                class_counts.tolist(), np.asarray(class_weights).round(6).tolist(), gamma
            )
        )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=config.weight_decay)

    if config.cosineLR:
        lr_scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=2, T_mult=2, eta_min=0)
    else:
        lr_scheduler = None

    run = init_swanlab_run(config, fold_idx=fold_idx) if use_swanlab else None
    swanlab_ema_state = {}

    best_score = float("-inf")
    best_epoch = 1
    best_val_loss = float("inf")
    best_val_metrics = {"acc": 0.0, "auc": float("nan"), "f1": 0.0, "precision": 0.0, "recall": 0.0}
    best_val_outputs = {"targets": np.array([]), "preds": np.array([]), "probs": np.array([]), "patient_ids": []}
    early_stopping_count = 0

    for epoch in range(config.epochs):
        logger.info(
            "\n========= {} | Fold [{}/{}] | Epoch [{}/{}] =========".format(
                config.model_name, fold_id, kfold, epoch + 1, config.epochs
            )
        )
        logger.info(config.session_name)

        model.train(True)
        logger.info("Training with batch size : {}".format(batch_size))
        train_loss, train_metrics, _ = train_one_epoch(
            train_loader, model, criterion, optimizer, run, epoch, None, fold_id, kfold, logger, swanlab_ema_state
        )

        logger.info("Validation")
        with torch.no_grad():
            model.eval()
            val_loss, val_metrics, val_outputs = train_one_epoch(
                val_loader, model, criterion, optimizer, run, epoch, lr_scheduler, fold_id, kfold, logger, swanlab_ema_state
            )

        current_lr = min(g["lr"] for g in optimizer.param_groups)
        epoch_payload = {
            "epoch": epoch + 1,
            "train/loss": _to_float(train_loss, default=0.0),
            "val/loss": _to_float(val_loss, default=0.0),
            "val/acc": _to_float(val_metrics.get("acc"), default=0.0),
            "val/auc": _to_float(val_metrics.get("auc"), default=np.nan),
            "val/f1": _to_float(val_metrics.get("f1"), default=0.0),
            "val/precision": _to_float(val_metrics.get("precision"), default=0.0),
            "val/recall": _to_float(val_metrics.get("recall"), default=0.0),
            "lr": _to_float(current_lr, default=0.0),
        }
        if run is not None:
            log_epoch_metrics(epoch_payload, step=epoch + 1)

        if config.num_classes == 2:
            diag = _build_binary_diagnosis(
                targets=val_outputs.get("targets"),
                preds=val_outputs.get("preds"),
                probs=val_outputs.get("probs"),
            )
            if diag is not None:
                logger.info(
                    "ValDiag | pos_pred_rate={:.4f} pos_true_rate={:.4f} TP={} FP={} FN={} TN={} bestF1@thr={:.4f}@{:.2f}".format(
                        diag["val/diag_pred_pos_rate"],
                        diag["val/diag_true_pos_rate"],
                        diag["val/diag_tp"],
                        diag["val/diag_fp"],
                        diag["val/diag_fn"],
                        diag["val/diag_tn"],
                        diag.get("val/diag_best_f1_by_threshold", 0.0),
                        diag.get("val/diag_best_threshold", 0.5),
                    )
                )
                if run is not None:
                    log_epoch_metrics(diag, step=epoch + 1)

        logger.info(
            "Train Loss: {:.4f} | Val Loss: {:.4f} | Val Acc: {:.4f} | Val AUC: {:.4f} | Val F1: {:.4f}".format(
                train_loss,
                val_loss,
                val_metrics["acc"],
                val_metrics["auc"],
                val_metrics["f1"],
            )
        )

        val_acc = _to_float(val_metrics["acc"], default=0.0)
        val_metrics["loss_proxy"] = float(val_loss)
        current_score = _selection_score(val_metrics)
        if current_score > best_score:
            logger.info(
                "\t Saving best model, selection metric improved from: {:.4f} to {:.4f} (metric={})".format(
                    best_score if np.isfinite(best_score) else 0.0,
                    current_score,
                    _select_metric_name(),
                )
            )
            best_score = current_score
            best_epoch = epoch + 1
            best_val_loss = float(val_loss)
            best_val_metrics = {
                "acc": _to_float(val_metrics.get("acc"), default=0.0),
                "auc": _to_float(val_metrics.get("auc"), default=np.nan),
                "f1": _to_float(val_metrics.get("f1"), default=0.0),
                "precision": _to_float(val_metrics.get("precision"), default=0.0),
                "recall": _to_float(val_metrics.get("recall"), default=0.0),
                "confusion_matrix": val_metrics.get("confusion_matrix"),
            }
            best_val_outputs = {
                "targets": np.array(val_outputs["targets"]).copy(),
                "preds": np.array(val_outputs["preds"]).copy(),
                "probs": np.array(val_outputs["probs"]).copy(),
                "patient_ids": list(val_outputs["patient_ids"]),
            }
            early_stopping_count = 0
            save_checkpoint(
                {
                    "epoch": epoch,
                    "best_model": True,
                    "model": model_type,
                    "state_dict": model.state_dict(),
                    "val_loss": val_loss,
                    "val_metrics": val_metrics,
                    "optimizer": optimizer.state_dict(),
                },
                config.model_path + "fold_" + str(fold_id) + "/",
            )
        else:
            early_stopping_count += 1
            logger.info(
                "\t Val {0}:{1:.4f} does not improve, best {0}:{2:.4f} @ epoch {3}".format(
                    _select_metric_name(), current_score, best_score, best_epoch
                )
            )
        logger.info("\t early_stopping_count: {}/{}".format(early_stopping_count, config.early_stopping_patience))

        if early_stopping_count > config.early_stopping_patience:
            logger.info("\t early_stopping!")
            break

    best_payload = {
        "best/epoch": int(best_epoch),
        "best/val_acc": _to_float(best_val_metrics.get("acc"), default=0.0),
        "best/val_auc": _to_float(best_val_metrics.get("auc"), default=np.nan),
        "best/val_f1": _to_float(best_val_metrics.get("f1"), default=0.0),
        "best/val_precision": _to_float(best_val_metrics.get("precision"), default=0.0),
        "best/val_recall": _to_float(best_val_metrics.get("recall"), default=0.0),
    }
    if run is not None:
        log_best_metrics(best_payload)

    vis_dir = os.path.join(config.save_path, "swanlab_artifacts", f"fold_{fold_id}")
    cm_path = plot_and_log_confusion_matrix(
        conf_mat=best_val_metrics.get("confusion_matrix"),
        fold_idx=fold_idx,
        output_dir=vis_dir,
    )
    roc_auc_from_curve = None
    if config.num_classes == 2 and len(best_val_outputs["targets"]) > 0:
        roc_auc_from_curve = plot_and_log_roc_curve(
            targets=best_val_outputs["targets"],
            probs=best_val_outputs["probs"],
            fold_idx=fold_idx,
            output_dir=vis_dir,
        )
    if roc_auc_from_curve is not None:
        best_payload["best/val_auc"] = float(roc_auc_from_curve)

    error_rows = _build_error_rows(
        patient_ids=best_val_outputs["patient_ids"],
        targets=best_val_outputs["targets"],
        preds=best_val_outputs["preds"],
        probs=best_val_outputs["probs"],
    )
    error_csv_path = save_error_samples_csv(
        rows=error_rows,
        output_path=os.path.join(vis_dir, f"fold{fold_id}_error_samples.csv"),
    )
    if run is not None and error_csv_path is not None:
        if swanlab is not None:
            try:
                table = swanlab.Table(columns=["patient_id", "true_label", "pred_label", "pred_score"], data=[
                    [r["patient_id"], r["true_label"], r["pred_label"], r["pred_score"]] for r in error_rows
                ])
                swanlab.log({f"best/error_samples_fold{fold_idx}": table})
            except Exception:
                swanlab.log({f"best/error_samples_csv_fold{fold_idx}": error_csv_path})

    if run is not None:
        swanlab.finish()

    logger.info(
        "Fold {} best @ epoch {} | Loss: {:.4f} Acc: {:.4f} F1: {:.4f} AUC: {:.4f} | CM: {} | ErrorCSV: {}".format(
            fold_id,
            best_epoch,
            best_val_loss,
            best_payload["best/val_acc"],
            best_payload["best/val_f1"],
            best_payload["best/val_auc"],
            cm_path if cm_path else "None",
            error_csv_path if error_csv_path else "None",
        )
    )

    return {
        "epoch": best_epoch,
        "val_loss": best_val_loss,
        "acc": best_payload["best/val_acc"],
        "auc": best_payload["best/val_auc"],
        "f1": best_payload["best/val_f1"],
        "precision": best_payload["best/val_precision"],
        "recall": best_payload["best/val_recall"],
    }


if __name__ == "__main__":
    deterministic = False
    if not deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)

    if not os.path.isdir(config.save_path):
        os.makedirs(config.save_path)

    logger = logger_config(log_path=config.logger_path)
    logger.info(
        "[ConfigCheck] config_file={} task_name={} num_classes={} best_model_metric={}".format(
            getattr(config, "__file__", "unknown"),
            getattr(config, "task_name", "unknown"),
            getattr(config, "num_classes", "unknown"),
            _select_metric_name(),
        )
    )

    full_dataset = build_dataset(split_patients=None)
    patient_ids = np.array(full_dataset.patient_list)
    kfold = config.kfold
    full_labels = np.array([int(full_dataset.label_dict[str(pid)]) for pid in patient_ids])
    kf = StratifiedKFold(n_splits=kfold, shuffle=True, random_state=config.seed)
    fold_best_results = []

    for fold_idx, (train_index, val_index) in enumerate(kf.split(patient_ids, full_labels)):
        fold_id = fold_idx + 1
        train_patients = patient_ids[train_index]
        val_patients = patient_ids[val_index]
        np.savetxt(config.save_path + "val_fold_" + str(fold_id) + ".txt", val_patients, "%s")
        logger.info(
            "Total Nums: {}, train: {}, val: {}".format(len(patient_ids), len(train_patients), len(val_patients))
        )

        train_dataset = build_dataset(split_patients=train_patients)
        val_dataset = build_dataset(split_patients=val_patients)
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            worker_init_fn=worker_init_fn,
            num_workers=config.num_workers,
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            worker_init_fn=worker_init_fn,
            num_workers=config.num_workers,
            pin_memory=True,
        )

        fold_best = main_loop(
            train_loader=train_loader,
            val_loader=val_loader,
            model_type=config.model_name,
            fold_idx=fold_idx,
            fold_id=fold_id,
            use_swanlab=config.use_swanlab,
            kfold=kfold,
        )
        fold_best_results.append(fold_best)

    fold_accs = [x["acc"] for x in fold_best_results]
    fold_aucs = [x["auc"] for x in fold_best_results]
    fold_f1s = [x["f1"] for x in fold_best_results]
    fold_precisions = [x["precision"] for x in fold_best_results]
    fold_recalls = [x["recall"] for x in fold_best_results]

    for j, fold_best in enumerate(fold_best_results, 1):
        logging.info(
            "fold {0}: epoch {1}, loss {2:.4f}, acc {3:.4f}, auc {4:.4f}, f1 {5:.4f}, precision {6:.4f}, recall {7:.4f}".format(
                j,
                fold_best["epoch"],
                fold_best["val_loss"],
                fold_best["acc"],
                fold_best["auc"],
                fold_best["f1"],
                fold_best["precision"],
                fold_best["recall"],
            )
        )

    cv_summary = {
        "cv/acc_mean": _safe_mean(fold_accs),
        "cv/acc_std": _safe_std(fold_accs),
        "cv/auc_mean": _safe_mean(fold_aucs),
        "cv/auc_std": _safe_std(fold_aucs),
        "cv/f1_mean": _safe_mean(fold_f1s),
        "cv/f1_std": _safe_std(fold_f1s),
        "cv/precision_mean": _safe_mean(fold_precisions),
        "cv/precision_std": _safe_std(fold_precisions),
        "cv/recall_mean": _safe_mean(fold_recalls),
        "cv/recall_std": _safe_std(fold_recalls),
    }
    fold_lists = {
        "fold_accs": fold_accs,
        "fold_aucs": fold_aucs,
        "fold_f1s": fold_f1s,
    }

    logging.info(
        "CV summary | acc {:.4f}+/-{:.4f} | auc {:.4f}+/-{:.4f} | f1 {:.4f}+/-{:.4f} | precision {:.4f}+/-{:.4f} | recall {:.4f}+/-{:.4f}".format(
            cv_summary["cv/acc_mean"],
            cv_summary["cv/acc_std"],
            cv_summary["cv/auc_mean"],
            cv_summary["cv/auc_std"],
            cv_summary["cv/f1_mean"],
            cv_summary["cv/f1_std"],
            cv_summary["cv/precision_mean"],
            cv_summary["cv/precision_std"],
            cv_summary["cv/recall_mean"],
            cv_summary["cv/recall_std"],
        )
    )

    summary_run = _init_summary_run()
    if summary_run is not None:
        log_cv_summary(summary=cv_summary, fold_lists=fold_lists)
        plot_and_log_cv_summary(
            fold_accs=fold_accs,
            fold_aucs=fold_aucs,
            fold_f1s=fold_f1s,
            output_dir=os.path.join(config.save_path, "swanlab_artifacts"),
        )
        swanlab.finish()

