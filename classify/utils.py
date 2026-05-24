# import math
# import warnings
# import weakref
# from functools import wraps
# import sys
# import os
# # 将当前目录的上一层（即 main 目录）加入搜索路径
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# import numpy as np
# import torch
# import torch.nn as nn
# from monai.networks.nets import densenet121 as monai_densenet121
# from monai.networks.nets import resnet18 as monai_resnet18
# from monai.networks.nets import resnet34 as monai_resnet34
# from sklearn.metrics import accuracy_score
# from sklearn.metrics import balanced_accuracy_score
# from sklearn.metrics import cohen_kappa_score
# from sklearn.metrics import confusion_matrix
# from sklearn.metrics import f1_score
# from sklearn.metrics import precision_score
# from sklearn.metrics import recall_score
# from sklearn.metrics import roc_auc_score
# from torch.optim.optimizer import Optimizer

# from Net.swin_classidfy import SwinClassifier

# class ClassificationLoss(nn.Module):
#     def __init__(self, label_smoothing=0.0):
#         super().__init__()
#         self.ce_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

#     def forward(self, inputs, targets):
#         return self.ce_loss(inputs, targets)


# def compute_classification_metrics(logits, targets):
#     preds = torch.argmax(logits, dim=1)
#     preds_np = preds.detach().cpu().numpy()
#     targets_np = targets.detach().cpu().numpy()
#     acc = accuracy_score(targets_np, preds_np)
#     macro_f1 = f1_score(targets_np, preds_np, average="macro", zero_division=0)
#     return acc, macro_f1, preds


# def summarize_predictions(targets, preds, num_classes):
#     targets = np.asarray(targets)
#     preds = np.asarray(preds)
#     acc = accuracy_score(targets, preds)
#     macro_f1 = f1_score(targets, preds, average="macro", zero_division=0)
#     cm = confusion_matrix(targets, preds, labels=list(range(num_classes)))
#     return acc, macro_f1, cm


# class ClassificationMetrics:
#     def __init__(self, num_classes):
#         self.num_classes = num_classes

#     def compute(self, logits, targets):
#         probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
#         preds = np.argmax(probs, axis=1)
#         targets_np = targets.detach().cpu().numpy()
#         if self.num_classes == 2:
#             f1_value = f1_score(targets_np, preds, average="binary", zero_division=0)
#             precision_value = precision_score(targets_np, preds, average="binary", zero_division=0)
#             recall_value = recall_score(targets_np, preds, average="binary", zero_division=0)
#         else:
#             f1_value = f1_score(targets_np, preds, average="macro", zero_division=0)
#             precision_value = precision_score(targets_np, preds, average="macro", zero_division=0)
#             recall_value = recall_score(targets_np, preds, average="macro", zero_division=0)
#         metrics = {
#             "acc": accuracy_score(targets_np, preds),
#             "balanced_acc": balanced_accuracy_score(targets_np, preds),
#             "f1": f1_value,
#             "precision": precision_value,
#             "recall": recall_value,
#             "f1_macro": f1_score(targets_np, preds, average="macro", zero_division=0),
#             "precision_macro": precision_score(targets_np, preds, average="macro", zero_division=0),
#             "recall_macro": recall_score(targets_np, preds, average="macro", zero_division=0),
#             "kappa": cohen_kappa_score(targets_np, preds),
#         }
#         try:
#             if self.num_classes == 2:
#                 metrics["auc"] = roc_auc_score(targets_np, probs[:, 1])
#             else:
#                 metrics["auc"] = roc_auc_score(targets_np, probs, multi_class="ovr", average="macro")
#         except ValueError:
#             metrics["auc"] = float("nan")
#         metrics["confusion_matrix"] = confusion_matrix(targets_np, preds, labels=list(range(self.num_classes)))
#         return metrics


# def aggregate_classification_metrics(metric_list, num_classes):
#     if len(metric_list) == 0:
#         return {
#             "acc": 0.0,
#             "balanced_acc": 0.0,
#             "f1_macro": 0.0,
#             "precision_macro": 0.0,
#             "recall_macro": 0.0,
#             "kappa": 0.0,
#             "auc": float("nan"),
#             "confusion_matrix": np.zeros((num_classes, num_classes), dtype=np.int64),
#         }

#     summary = {}
#     for key in ["acc", "balanced_acc", "f1", "precision", "recall", "f1_macro", "precision_macro", "recall_macro", "kappa"]:
#         summary[key] = float(np.mean([metrics[key] for metrics in metric_list]))
#     auc_values = [metrics["auc"] for metrics in metric_list if not np.isnan(metrics["auc"])]
#     summary["auc"] = float(np.mean(auc_values)) if auc_values else float("nan")
#     summary["confusion_matrix"] = np.sum([metrics["confusion_matrix"] for metrics in metric_list], axis=0)
#     return summary


# def summarize_classification_predictions(targets, preds, probs, num_classes):
#     targets = np.asarray(targets)
#     preds = np.asarray(preds)
#     probs = np.asarray(probs)
#     if num_classes == 2:
#         f1_value = f1_score(targets, preds, average="binary", zero_division=0)
#         precision_value = precision_score(targets, preds, average="binary", zero_division=0)
#         recall_value = recall_score(targets, preds, average="binary", zero_division=0)
#     else:
#         f1_value = f1_score(targets, preds, average="macro", zero_division=0)
#         precision_value = precision_score(targets, preds, average="macro", zero_division=0)
#         recall_value = recall_score(targets, preds, average="macro", zero_division=0)
#     summary = {
#         "acc": accuracy_score(targets, preds),
#         "balanced_acc": balanced_accuracy_score(targets, preds),
#         "f1": f1_value,
#         "precision": precision_value,
#         "recall": recall_value,
#         "f1_macro": f1_score(targets, preds, average="macro", zero_division=0),
#         "precision_macro": precision_score(targets, preds, average="macro", zero_division=0),
#         "recall_macro": recall_score(targets, preds, average="macro", zero_division=0),
#         "kappa": cohen_kappa_score(targets, preds),
#         "confusion_matrix": confusion_matrix(targets, preds, labels=list(range(num_classes))),
#     }
#     try:
#         if num_classes == 2:
#             summary["auc"] = roc_auc_score(targets, probs[:, 1])
#         else:
#             summary["auc"] = roc_auc_score(targets, probs, multi_class="ovr", average="macro")
#     except ValueError:
#         summary["auc"] = float("nan")
#     return summary


# def build_model(model_name, spatial_dims, in_channels, num_classes, pretrained=False, dropout=0.0):
#     if model_name == "swin_classify":
#         if spatial_dims != 3:
#             raise ValueError("swin_classify only supports 3D in current project.")
#         model = SwinClassifier(
#             in_channels=in_channels,
#             num_classes=num_classes,
#             feature_size=24,
#             spatial_dims=spatial_dims,
#             drop_rate=dropout,
#         )
#     elif model_name == "resnet18":
#         model = monai_resnet18(
#             spatial_dims=spatial_dims,
#             n_input_channels=in_channels,
#             num_classes=num_classes,
#             pretrained=pretrained,
#         )
#     elif model_name == "resnet34":
#         model = monai_resnet34(
#             spatial_dims=spatial_dims,
#             n_input_channels=in_channels,
#             num_classes=num_classes,
#             pretrained=pretrained,
#         )
#     elif model_name == "densenet121":
#         model = monai_densenet121(
#             spatial_dims=spatial_dims,
#             in_channels=in_channels,
#             out_channels=num_classes,
#             pretrained=pretrained,
#             dropout_prob=dropout,
#         )
#     else:
#         raise TypeError(
#             "Unsupported model_name: {}. Available: ['swin_classify','resnet18','resnet34','densenet121']".format(
#                 model_name
#             )
#         )

#     if dropout > 0:
#         if hasattr(model, "fc") and isinstance(model.fc, nn.Linear):
#             model.fc = nn.Sequential(nn.Dropout(dropout), model.fc)
#         elif hasattr(model, "classifier") and isinstance(model.classifier, nn.Linear):
#             model.classifier = nn.Sequential(nn.Dropout(dropout), model.classifier)

#     return model


# class _LRScheduler(object):
#     def __init__(self, optimizer, last_epoch=-1):
#         if not isinstance(optimizer, Optimizer):
#             raise TypeError("{} is not an Optimizer".format(type(optimizer).__name__))
#         self.optimizer = optimizer

#         if last_epoch == -1:
#             for group in optimizer.param_groups:
#                 group.setdefault("initial_lr", group["lr"])
#         else:
#             for i, group in enumerate(optimizer.param_groups):
#                 if "initial_lr" not in group:
#                     raise KeyError(
#                         "param 'initial_lr' is not specified in param_groups[{}] when resuming an optimizer".format(i)
#                     )
#         self.base_lrs = list(map(lambda group: group["initial_lr"], optimizer.param_groups))
#         self.last_epoch = last_epoch

#         def with_counter(method):
#             if getattr(method, "_with_counter", False):
#                 return method

#             instance_ref = weakref.ref(method.__self__)
#             func = method.__func__
#             cls = instance_ref().__class__
#             del method

#             @wraps(func)
#             def wrapper(*args, **kwargs):
#                 instance = instance_ref()
#                 instance._step_count += 1
#                 wrapped = func.__get__(instance, cls)
#                 return wrapped(*args, **kwargs)

#             wrapper._with_counter = True
#             return wrapper

#         self.optimizer.step = with_counter(self.optimizer.step)
#         self.optimizer._step_count = 0
#         self._step_count = 0
#         self.step()

#     def state_dict(self):
#         return {key: value for key, value in self.__dict__.items() if key != "optimizer"}

#     def load_state_dict(self, state_dict):
#         self.__dict__.update(state_dict)

#     def get_last_lr(self):
#         return self._last_lr

#     def get_lr(self):
#         raise NotImplementedError

#     def step(self, epoch=None):
#         if self._step_count == 1:
#             if not hasattr(self.optimizer.step, "_with_counter"):
#                 warnings.warn(
#                     "Seems like `optimizer.step()` has been overridden after learning rate scheduler initialization.",
#                     UserWarning,
#                 )
#             elif self.optimizer._step_count < 1:
#                 warnings.warn(
#                     "Detected call of `lr_scheduler.step()` before `optimizer.step()`.",
#                     UserWarning,
#                 )
#         self._step_count += 1

#         class _enable_get_lr_call:
#             def __init__(self, o):
#                 self.o = o

#             def __enter__(self):
#                 self.o._get_lr_called_within_step = True
#                 return self

#             def __exit__(self, type, value, traceback):
#                 self.o._get_lr_called_within_step = False
#                 return self

#         with _enable_get_lr_call(self):
#             if epoch is None:
#                 self.last_epoch += 1
#                 values = self.get_lr()
#             else:
#                 self.last_epoch = epoch
#                 if hasattr(self, "_get_closed_form_lr"):
#                     values = self._get_closed_form_lr()
#                 else:
#                     values = self.get_lr()

#         for param_group, lr in zip(self.optimizer.param_groups, values):
#             param_group["lr"] = lr
#         self._last_lr = [group["lr"] for group in self.optimizer.param_groups]


# class CosineAnnealingWarmRestarts(_LRScheduler):
#     def __init__(self, optimizer, T_0, T_mult=1, eta_min=0, last_epoch=-1):
#         if T_0 <= 0 or not isinstance(T_0, int):
#             raise ValueError("Expected positive integer T_0, but got {}".format(T_0))
#         if T_mult < 1 or not isinstance(T_mult, int):
#             raise ValueError("Expected integer T_mult >= 1, but got {}".format(T_mult))
#         self.T_0 = T_0
#         self.T_i = T_0
#         self.T_mult = T_mult
#         self.eta_min = eta_min
#         super().__init__(optimizer, last_epoch)
#         self.T_cur = self.last_epoch

#     def get_lr(self):
#         if not self._get_lr_called_within_step:
#             warnings.warn(
#                 "To get the last learning rate computed by the scheduler, please use `get_last_lr()`.",
#                 DeprecationWarning,
#             )
#         return [
#             self.eta_min + (base_lr - self.eta_min) * (1 + math.cos(math.pi * self.T_cur / self.T_i)) / 2
#             for base_lr in self.base_lrs
#         ]

#     def step(self, epoch=None):
#         if epoch is None and self.last_epoch < 0:
#             epoch = 0

#         if epoch is None:
#             epoch = self.last_epoch + 1
#             self.T_cur = self.T_cur + 1
#             if self.T_cur >= self.T_i:
#                 self.T_cur = self.T_cur - self.T_i
#                 self.T_i = self.T_i * self.T_mult
#         else:
#             if epoch < 0:
#                 raise ValueError("Expected non-negative epoch, but got {}".format(epoch))
#             if epoch >= self.T_0:
#                 if self.T_mult == 1:
#                     self.T_cur = epoch % self.T_0
#                 else:
#                     n = int(math.log((epoch / self.T_0 * (self.T_mult - 1) + 1), self.T_mult))
#                     self.T_cur = epoch - self.T_0 * (self.T_mult ** n - 1) / (self.T_mult - 1)
#                     self.T_i = self.T_0 * self.T_mult ** n
#             else:
#                 self.T_i = self.T_0
#                 self.T_cur = epoch
#         self.last_epoch = math.floor(epoch)

#         class _enable_get_lr_call:
#             def __init__(self, o):
#                 self.o = o

#             def __enter__(self):
#                 self.o._get_lr_called_within_step = True
#                 return self

#             def __exit__(self, type, value, traceback):
#                 self.o._get_lr_called_within_step = False
#                 return self

#         with _enable_get_lr_call(self):
#             for param_group, lr in zip(self.optimizer.param_groups, self.get_lr()):
#                 param_group["lr"] = lr
#         self._last_lr = [group["lr"] for group in self.optimizer.param_groups]



import math
import warnings
import weakref
from functools import wraps
import sys
import os
# 将当前目录的上一层（即 main 目录）加入搜索路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import densenet121 as monai_densenet121
from monai.networks.nets import resnet18 as monai_resnet18
from monai.networks.nets import resnet34 as monai_resnet34
from sklearn.metrics import accuracy_score
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import cohen_kappa_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import roc_auc_score
from torch.optim.optimizer import Optimizer

from Net.swin_classidfy import SwinClassifier

class ClassificationLoss(nn.Module):
    def __init__(self, num_classes, class_weights=None, bce_pos_weight=None, label_smoothing=0.0, gamma=2.0):
        super().__init__()
        self.num_classes = int(num_classes)
        self.label_smoothing = float(label_smoothing)
        self.gamma = float(gamma)

        if class_weights is None:
            self.class_weights = None
        else:
            self.class_weights = torch.as_tensor(class_weights, dtype=torch.float32)

        if bce_pos_weight is None:
            self.bce_pos_weight = None
        else:
            self.bce_pos_weight = torch.as_tensor(float(bce_pos_weight), dtype=torch.float32)

    def _binary_logits(self, inputs):
        if inputs.ndim == 1:
            return inputs
        if inputs.ndim == 2 and inputs.shape[1] == 1:
            return inputs[:, 0]
        if inputs.ndim == 2 and inputs.shape[1] == 2:
            # two-logit binary head -> single logit for positive class
            return inputs[:, 1] - inputs[:, 0]
        raise ValueError("Binary classification expects logits shape [N], [N,1], or [N,2], got {}".format(tuple(inputs.shape)))

    def forward(self, inputs, targets):
        if self.num_classes == 2:
            logits = self._binary_logits(inputs)
            targets = targets.float().view(-1)
            pos_weight = None
            if self.bce_pos_weight is not None:
                pos_weight = self.bce_pos_weight.to(device=logits.device, dtype=logits.dtype)
            return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)

        if inputs.ndim != 2:
            raise ValueError("Multi-class logits should be [N,C], got {}".format(tuple(inputs.shape)))
        targets = targets.long().view(-1)
        ce_weight = None
        if self.class_weights is not None:
            ce_weight = self.class_weights.to(device=inputs.device, dtype=inputs.dtype)
        ce_loss = F.cross_entropy(
            inputs,
            targets,
            weight=ce_weight,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        pt = torch.exp(-ce_loss)
        focal_factor = torch.pow(1.0 - pt, self.gamma)
        return (focal_factor * ce_loss).mean()


def compute_classification_metrics(logits, targets):
    preds = torch.argmax(logits, dim=1)
    preds_np = preds.detach().cpu().numpy()
    targets_np = targets.detach().cpu().numpy()
    acc = accuracy_score(targets_np, preds_np)
    macro_f1 = f1_score(targets_np, preds_np, average="macro", zero_division=0)
    return acc, macro_f1, preds


def summarize_predictions(targets, preds, num_classes):
    targets = np.asarray(targets)
    preds = np.asarray(preds)
    acc = accuracy_score(targets, preds)
    macro_f1 = f1_score(targets, preds, average="macro", zero_division=0)
    cm = confusion_matrix(targets, preds, labels=list(range(num_classes)))
    return acc, macro_f1, cm


class ClassificationMetrics:
    def __init__(self, num_classes):
        self.num_classes = num_classes

    def compute(self, logits, targets):
        probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
        preds = np.argmax(probs, axis=1)
        targets_np = targets.detach().cpu().numpy()
        if self.num_classes == 2:
            f1_value = f1_score(targets_np, preds, average="binary", zero_division=0)
            precision_value = precision_score(targets_np, preds, average="binary", zero_division=0)
            recall_value = recall_score(targets_np, preds, average="binary", zero_division=0)
        else:
            f1_value = f1_score(targets_np, preds, average="macro", zero_division=0)
            precision_value = precision_score(targets_np, preds, average="macro", zero_division=0)
            recall_value = recall_score(targets_np, preds, average="macro", zero_division=0)
        metrics = {
            "acc": accuracy_score(targets_np, preds),
            "balanced_acc": balanced_accuracy_score(targets_np, preds),
            "f1": f1_value,
            "precision": precision_value,
            "recall": recall_value,
            "f1_macro": f1_score(targets_np, preds, average="macro", zero_division=0),
            "precision_macro": precision_score(targets_np, preds, average="macro", zero_division=0),
            "recall_macro": recall_score(targets_np, preds, average="macro", zero_division=0),
            "kappa": cohen_kappa_score(targets_np, preds),
        }
        try:
            if self.num_classes == 2:
                metrics["auc"] = roc_auc_score(targets_np, probs[:, 1])
            else:
                metrics["auc"] = roc_auc_score(targets_np, probs, multi_class="ovr", average="macro")
        except ValueError:
            metrics["auc"] = float("nan")
        metrics["confusion_matrix"] = confusion_matrix(targets_np, preds, labels=list(range(self.num_classes)))
        return metrics


def aggregate_classification_metrics(metric_list, num_classes):
    if len(metric_list) == 0:
        return {
            "acc": 0.0,
            "balanced_acc": 0.0,
            "f1_macro": 0.0,
            "precision_macro": 0.0,
            "recall_macro": 0.0,
            "kappa": 0.0,
            "auc": float("nan"),
            "confusion_matrix": np.zeros((num_classes, num_classes), dtype=np.int64),
        }

    summary = {}
    for key in ["acc", "balanced_acc", "f1", "precision", "recall", "f1_macro", "precision_macro", "recall_macro", "kappa"]:
        summary[key] = float(np.mean([metrics[key] for metrics in metric_list]))
    auc_values = [metrics["auc"] for metrics in metric_list if not np.isnan(metrics["auc"])]
    summary["auc"] = float(np.mean(auc_values)) if auc_values else float("nan")
    summary["confusion_matrix"] = np.sum([metrics["confusion_matrix"] for metrics in metric_list], axis=0)
    return summary


def summarize_classification_predictions(targets, preds, probs, num_classes):
    targets = np.asarray(targets)
    preds = np.asarray(preds)
    probs = np.asarray(probs)
    if num_classes == 2:
        f1_value = f1_score(targets, preds, average="binary", zero_division=0)
        precision_value = precision_score(targets, preds, average="binary", zero_division=0)
        recall_value = recall_score(targets, preds, average="binary", zero_division=0)
    else:
        f1_value = f1_score(targets, preds, average="macro", zero_division=0)
        precision_value = precision_score(targets, preds, average="macro", zero_division=0)
        recall_value = recall_score(targets, preds, average="macro", zero_division=0)
    summary = {
        "acc": accuracy_score(targets, preds),
        "balanced_acc": balanced_accuracy_score(targets, preds),
        "f1": f1_value,
        "precision": precision_value,
        "recall": recall_value,
        "f1_macro": f1_score(targets, preds, average="macro", zero_division=0),
        "precision_macro": precision_score(targets, preds, average="macro", zero_division=0),
        "recall_macro": recall_score(targets, preds, average="macro", zero_division=0),
        "kappa": cohen_kappa_score(targets, preds),
        "confusion_matrix": confusion_matrix(targets, preds, labels=list(range(num_classes))),
    }
    try:
        if num_classes == 2:
            summary["auc"] = roc_auc_score(targets, probs[:, 1])
        else:
            summary["auc"] = roc_auc_score(targets, probs, multi_class="ovr", average="macro")
    except ValueError:
        summary["auc"] = float("nan")
    return summary


def build_model(model_name, spatial_dims, in_channels, num_classes, pretrained=False, dropout=0.0):
    if model_name == "swin_classify":
        if spatial_dims != 3:
            raise ValueError("swin_classify only supports 3D in current project.")
        model = SwinClassifier(
            in_channels=in_channels,
            num_classes=num_classes,
            feature_size=24,
            spatial_dims=spatial_dims,
            drop_rate=dropout,
        )
    elif model_name == "resnet18":
        model = monai_resnet18(
            spatial_dims=spatial_dims,
            n_input_channels=in_channels,
            num_classes=num_classes,
            pretrained=pretrained,
        )
    elif model_name == "resnet34":
        model = monai_resnet34(
            spatial_dims=spatial_dims,
            n_input_channels=in_channels,
            num_classes=num_classes,
            pretrained=pretrained,
        )
    elif model_name == "densenet121":
        model = monai_densenet121(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=num_classes,
            pretrained=pretrained,
            dropout_prob=dropout,
        )
    else:
        raise TypeError(
            "Unsupported model_name: {}. Available: ['swin_classify','resnet18','resnet34','densenet121']".format(
                model_name
            )
        )

    if dropout > 0:
        if hasattr(model, "fc") and isinstance(model.fc, nn.Linear):
            model.fc = nn.Sequential(nn.Dropout(dropout), model.fc)
        elif hasattr(model, "classifier") and isinstance(model.classifier, nn.Linear):
            model.classifier = nn.Sequential(nn.Dropout(dropout), model.classifier)

    return model


class _LRScheduler(object):
    def __init__(self, optimizer, last_epoch=-1):
        if not isinstance(optimizer, Optimizer):
            raise TypeError("{} is not an Optimizer".format(type(optimizer).__name__))
        self.optimizer = optimizer

        if last_epoch == -1:
            for group in optimizer.param_groups:
                group.setdefault("initial_lr", group["lr"])
        else:
            for i, group in enumerate(optimizer.param_groups):
                if "initial_lr" not in group:
                    raise KeyError(
                        "param 'initial_lr' is not specified in param_groups[{}] when resuming an optimizer".format(i)
                    )
        self.base_lrs = list(map(lambda group: group["initial_lr"], optimizer.param_groups))
        self.last_epoch = last_epoch

        def with_counter(method):
            if getattr(method, "_with_counter", False):
                return method

            instance_ref = weakref.ref(method.__self__)
            func = method.__func__
            cls = instance_ref().__class__
            del method

            @wraps(func)
            def wrapper(*args, **kwargs):
                instance = instance_ref()
                instance._step_count += 1
                wrapped = func.__get__(instance, cls)
                return wrapped(*args, **kwargs)

            wrapper._with_counter = True
            return wrapper

        self.optimizer.step = with_counter(self.optimizer.step)
        self.optimizer._step_count = 0
        self._step_count = 0
        self.step()

    def state_dict(self):
        return {key: value for key, value in self.__dict__.items() if key != "optimizer"}

    def load_state_dict(self, state_dict):
        self.__dict__.update(state_dict)

    def get_last_lr(self):
        return self._last_lr

    def get_lr(self):
        raise NotImplementedError

    def step(self, epoch=None):
        if self._step_count == 1:
            if not hasattr(self.optimizer.step, "_with_counter"):
                warnings.warn(
                    "Seems like `optimizer.step()` has been overridden after learning rate scheduler initialization.",
                    UserWarning,
                )
            elif self.optimizer._step_count < 1:
                warnings.warn(
                    "Detected call of `lr_scheduler.step()` before `optimizer.step()`.",
                    UserWarning,
                )
        self._step_count += 1

        class _enable_get_lr_call:
            def __init__(self, o):
                self.o = o

            def __enter__(self):
                self.o._get_lr_called_within_step = True
                return self

            def __exit__(self, type, value, traceback):
                self.o._get_lr_called_within_step = False
                return self

        with _enable_get_lr_call(self):
            if epoch is None:
                self.last_epoch += 1
                values = self.get_lr()
            else:
                self.last_epoch = epoch
                if hasattr(self, "_get_closed_form_lr"):
                    values = self._get_closed_form_lr()
                else:
                    values = self.get_lr()

        for param_group, lr in zip(self.optimizer.param_groups, values):
            param_group["lr"] = lr
        self._last_lr = [group["lr"] for group in self.optimizer.param_groups]


class CosineAnnealingWarmRestarts(_LRScheduler):
    def __init__(self, optimizer, T_0, T_mult=1, eta_min=0, last_epoch=-1):
        if T_0 <= 0 or not isinstance(T_0, int):
            raise ValueError("Expected positive integer T_0, but got {}".format(T_0))
        if T_mult < 1 or not isinstance(T_mult, int):
            raise ValueError("Expected integer T_mult >= 1, but got {}".format(T_mult))
        self.T_0 = T_0
        self.T_i = T_0
        self.T_mult = T_mult
        self.eta_min = eta_min
        super().__init__(optimizer, last_epoch)
        self.T_cur = self.last_epoch

    def get_lr(self):
        if not self._get_lr_called_within_step:
            warnings.warn(
                "To get the last learning rate computed by the scheduler, please use `get_last_lr()`.",
                DeprecationWarning,
            )
        return [
            self.eta_min + (base_lr - self.eta_min) * (1 + math.cos(math.pi * self.T_cur / self.T_i)) / 2
            for base_lr in self.base_lrs
        ]

    def step(self, epoch=None):
        if epoch is None and self.last_epoch < 0:
            epoch = 0

        if epoch is None:
            epoch = self.last_epoch + 1
            self.T_cur = self.T_cur + 1
            if self.T_cur >= self.T_i:
                self.T_cur = self.T_cur - self.T_i
                self.T_i = self.T_i * self.T_mult
        else:
            if epoch < 0:
                raise ValueError("Expected non-negative epoch, but got {}".format(epoch))
            if epoch >= self.T_0:
                if self.T_mult == 1:
                    self.T_cur = epoch % self.T_0
                else:
                    n = int(math.log((epoch / self.T_0 * (self.T_mult - 1) + 1), self.T_mult))
                    self.T_cur = epoch - self.T_0 * (self.T_mult ** n - 1) / (self.T_mult - 1)
                    self.T_i = self.T_0 * self.T_mult ** n
            else:
                self.T_i = self.T_0
                self.T_cur = epoch
        self.last_epoch = math.floor(epoch)

        class _enable_get_lr_call:
            def __init__(self, o):
                self.o = o

            def __enter__(self):
                self.o._get_lr_called_within_step = True
                return self

            def __exit__(self, type, value, traceback):
                self.o._get_lr_called_within_step = False
                return self

        with _enable_get_lr_call(self):
            for param_group, lr in zip(self.optimizer.param_groups, self.get_lr()):
                param_group["lr"] = lr
        self._last_lr = [group["lr"] for group in self.optimizer.param_groups]
