import os
import time
import warnings

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader
from tqdm import tqdm

import classify.Config as config
from classify.Load_Dataset import build_dataset_from_config
from classify.utils import ClassificationMetrics
from classify.utils import aggregate_classification_metrics
from classify.utils import build_model
from classify.utils import summarize_classification_predictions

warnings.filterwarnings("ignore")


def create_dataset(split_patients):
    return build_dataset_from_config(config_module=config, split_patients=split_patients, is_test=False)


def evaluate_one_fold(val_patients, model):
    dataset = create_dataset(val_patients)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=config.num_workers, pin_memory=True)
    results = []
    all_labels = []
    all_preds = []
    all_probs = []
    start = time.time()

    with tqdm(total=len(dataset), desc="Test fold", unit="case", ncols=70, leave=True) as pbar:
        for sampled_batch, patient_ids in loader:
            images = sampled_batch["image"].cuda(non_blocking=True)
            labels = sampled_batch["label"].cuda(non_blocking=True)
            logits = model(images)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            pred = int(np.argmax(probs))
            label = int(labels.item())
            results.append((patient_ids[0], label, pred, probs))
            all_labels.append(label)
            all_preds.append(pred)
            all_probs.append(probs)
            pbar.update()

    inference_time = (time.time() - start) / max(len(dataset), 1)
    metrics = summarize_classification_predictions(all_labels, all_preds, all_probs, config.num_classes)
    return inference_time, metrics, results


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    test_session = config.test_session

    whole_dataset = create_dataset(split_patients=None)
    patient_list = np.array(whole_dataset.patient_list)
    full_labels = np.array([int(whole_dataset.label_dict[str(pid)]) for pid in patient_list])
    kf = StratifiedKFold(n_splits=config.kfold, shuffle=True, random_state=config.seed)

    fold_metrics = []
    total_inference_time = 0.0

    for fold, (_, val_index) in enumerate(kf.split(patient_list, full_labels)):
        model_type = config.model_name
        model_path = "./{}_kfold/{}/{}/models/fold_{}/best_model-{}.pth.tar".format(config.task_name, model_type, test_session, fold + 1, model_type)
        checkpoint = torch.load(model_path, map_location="cuda")

        model = build_model(
            model_name=model_type,
            spatial_dims=config.spatial_dims,
            in_channels=config.in_channels,
            num_classes=config.num_classes,
            pretrained=False,
        )
        model = model.cuda()
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()

        val_patients = patient_list[val_index]
        inference_time, metrics, results = evaluate_one_fold(val_patients, model)
        total_inference_time += inference_time
        fold_metrics.append(metrics)

        print("fold {} acc:{:.4f} f1:{:.4f} auc:{:.4f} time:{:.3f}".format(fold + 1, metrics["acc"], metrics["f1_macro"], metrics["auc"], inference_time))

        save_dir = "./{}_visualize_test/fold_{}/".format(config.task_name, fold + 1)
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, "predictions.txt")
        with open(save_path, "w", encoding="utf-8") as f:
            for patient_id, label, pred, probs in results:
                f.write("{} label={} pred={} probs={}\n".format(patient_id, label, pred, np.array2string(probs, precision=4)))

    acc = np.array([m["acc"] for m in fold_metrics]) * 100.0
    f1 = np.array([m["f1_macro"] for m in fold_metrics]) * 100.0
    auc = np.array([m["auc"] for m in fold_metrics if not np.isnan(m["auc"])]) * 100.0
    np.set_printoptions(formatter={"float": "{:.2f}".format})
    print("inference_time", total_inference_time / config.kfold)
    print("acc_5folds:", acc)
    print("f1_5folds:", f1)
    print("acc: {:.2f}+{:.2f}".format(acc.mean(), np.std(acc, ddof=1)))
    print("f1: {:.2f}+{:.2f}".format(f1.mean(), np.std(f1, ddof=1)))
    if len(auc) > 0:
        print("auc: {:.2f}+{:.2f}".format(auc.mean(), np.std(auc, ddof=1) if len(auc) > 1 else 0.0))
