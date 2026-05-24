import time
import warnings

import numpy as np
import torch

import Config as config
from utils import ClassificationMetrics
from utils import summarize_classification_predictions

warnings.filterwarnings("ignore")
try:
    import swanlab
except ImportError:
    swanlab = None


def print_summary(epoch, i, nb_batch, loss, fold, kfold, average_loss, average_time, metrics, average_metrics, mode, lr, logger):
    summary = "   [{}] Fold: [{}/{}] Epoch: [{}][{}/{}]  ".format(mode, fold, kfold, epoch, i, nb_batch)
    string = ""
    string += "Loss:{:.3f} ".format(loss)
    string += "(Avg {:.4f}) ".format(average_loss)
    string += "Acc:{:.4f} ".format(metrics["acc"])
    string += "(Avg {:.4f}) ".format(average_metrics["acc"])
    string += "F1:{:.4f} ".format(metrics["f1_macro"])
    string += "(Avg {:.4f}) ".format(average_metrics["f1_macro"])
    if mode == "Train":
        string += "LR {:.2e}   ".format(lr)
    string += "(AvgTime {:.1f})   ".format(average_time)
    summary += string
    logger.info(summary)


def train_one_epoch(loader, model, criterion, optimizer, writer, epoch, lr_scheduler, fold, kfold, logger, swanlab_ema_state=None):
    logging_mode = "Train" if model.training else "Val"
    end = time.time()
    time_sum, loss_sum = 0.0, 0.0
    sample_count = 0
    metrics_sum = {
        "acc": 0.0,
        "balanced_acc": 0.0,
        "f1_macro": 0.0,
        "precision_macro": 0.0,
        "recall_macro": 0.0,
        "kappa": 0.0,
    }
    auc_values = []
    metric_fn = ClassificationMetrics(num_classes=config.num_classes)
    epoch_targets, epoch_preds, epoch_probs = [], [], []
    epoch_patient_ids = []

    for i, (sampled_batch, names) in enumerate(loader, 1):
        images, targets = sampled_batch["image"], sampled_batch["label"]
        images, targets = images.cuda(non_blocking=True), targets.cuda(non_blocking=True)

        logits = model(images)
        out_loss = criterion(logits, targets)

        if model.training:
            optimizer.zero_grad()
            out_loss.backward()
            optimizer.step()

        batch_metrics = metric_fn.compute(logits, targets)
        probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
        preds = np.argmax(probs, axis=1)
        targets_np = targets.detach().cpu().numpy()
        epoch_probs.append(probs)
        epoch_preds.append(preds)
        epoch_targets.append(targets_np)
        epoch_patient_ids.extend([str(n) for n in names])

        batch_time = time.time() - end
        batch_size = len(images)

        sample_count += batch_size
        time_sum += batch_size * batch_time
        loss_sum += batch_size * out_loss.item()
        for key in metrics_sum:
            metrics_sum[key] += batch_size * batch_metrics[key]
        if not torch.isnan(torch.tensor(batch_metrics["auc"])):
            auc_values.extend([batch_metrics["auc"]] * batch_size)

        denom = sample_count
        average_loss = loss_sum / denom
        average_time = time_sum / denom
        average_metrics = {key: value / denom for key, value in metrics_sum.items()}
        average_metrics["auc"] = sum(auc_values) / len(auc_values) if auc_values else float("nan")

        end = time.time()
        torch.cuda.empty_cache()

        if i % config.print_frequency == 0:
            print_summary(
                epoch + 1,
                i,
                len(loader),
                out_loss.item(),
                fold,
                kfold,
                average_loss,
                average_time,
                batch_metrics,
                average_metrics,
                logging_mode,
                lr=min(g["lr"] for g in optimizer.param_groups),
                logger=logger,
            )

        if (
            writer is not None
            and swanlab is not None
            and i % config.swanlab_log_frequency == 0
        ):
            step = epoch * len(loader) + i
            if swanlab_ema_state is None:
                swanlab_ema_state = {}
            smoothing_alpha = config.swanlab_smoothing_alpha
            raw_metrics = {
                logging_mode + "/loss": float(out_loss.item()),
                logging_mode + "/acc": float(batch_metrics["acc"]),
                logging_mode + "/f1_macro": float(batch_metrics["f1_macro"]),
            }
            smoothed_metrics = {}
            for key, value in raw_metrics.items():
                prev = swanlab_ema_state.get(key, value)
                smoothed = (1.0 - smoothing_alpha) * prev + smoothing_alpha * value
                swanlab_ema_state[key] = smoothed
                smoothed_metrics[key] = float(smoothed)
            swanlab.log(
                smoothed_metrics,
                step=step,
            )

    if lr_scheduler is not None:
        lr_scheduler.step()

    if sample_count > 0:
        all_targets = np.concatenate(epoch_targets, axis=0)
        all_preds = np.concatenate(epoch_preds, axis=0)
        all_probs = np.concatenate(epoch_probs, axis=0)
        epoch_metrics = summarize_classification_predictions(
            targets=all_targets,
            preds=all_preds,
            probs=all_probs,
            num_classes=config.num_classes,
        )
    else:
        all_targets = np.array([])
        all_preds = np.array([])
        all_probs = np.array([])
        epoch_metrics = average_metrics

    outputs = {
        "targets": all_targets,
        "preds": all_preds,
        "probs": all_probs,
        "patient_ids": epoch_patient_ids,
    }
    return average_loss, epoch_metrics, outputs
