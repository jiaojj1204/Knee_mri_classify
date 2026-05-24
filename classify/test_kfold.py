import os
import time
import warnings

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import classify.Config as config
from classify.Load_Dataset import build_dataset_from_config
from classify.utils import build_model
from classify.utils import summarize_classification_predictions

warnings.filterwarnings("ignore")


def create_test_dataset():
    return build_dataset_from_config(config_module=config, split_patients=None, is_test=True)


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    ensemble_models = []
    test_session = config.test_session

    for i in range(config.kfold):
        model_type = config.model_name
        model_path = "./{}_kfold/{}/{}/models/fold_{}/best_model-{}.pth.tar".format(config.task_name, model_type, test_session, i + 1, model_type)
        if not os.path.exists(model_path):
            print("==== {} models loaded ====".format(i))
            break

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
        ensemble_models.append(model)

    if len(ensemble_models) == 0:
        raise FileNotFoundError("No trained fold checkpoints were found for test_session={}".format(test_session))

    test_dataset = create_test_dataset()
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=config.num_workers, pin_memory=True)
    all_results = []
    all_labels = []
    all_preds = []
    all_probs = []

    start = time.time()
    with tqdm(total=len(test_dataset), desc="Test ensemble", unit="case", ncols=70, leave=True) as pbar:
        for sampled_batch, patient_ids in test_loader:
            images = sampled_batch["image"].cuda(non_blocking=True)
            labels = sampled_batch["label"].cuda(non_blocking=True)
            logits_list = [model(images) for model in ensemble_models]
            mean_logits = torch.stack(logits_list, dim=0).mean(dim=0)
            probs = torch.softmax(mean_logits, dim=1).detach().cpu().numpy()[0]
            pred = int(np.argmax(probs))
            label = int(labels.item())
            all_results.append((patient_ids[0], label, pred, probs))
            all_labels.append(label)
            all_preds.append(pred)
            all_probs.append(probs)
            pbar.update()

    inference_time = (time.time() - start) / max(len(test_dataset), 1)
    summary = summarize_classification_predictions(all_labels, all_preds, all_probs, config.num_classes)
    print("inference_time", inference_time)
    print("acc: {:.2f}".format(summary["acc"] * 100.0))
    print("balanced_acc: {:.2f}".format(summary["balanced_acc"] * 100.0))
    print("f1_macro: {:.2f}".format(summary["f1_macro"] * 100.0))
    print("precision_macro: {:.2f}".format(summary["precision_macro"] * 100.0))
    print("recall_macro: {:.2f}".format(summary["recall_macro"] * 100.0))
    print("kappa: {:.2f}".format(summary["kappa"] * 100.0))
    if not np.isnan(summary["auc"]):
        print("auc: {:.2f}".format(summary["auc"] * 100.0))
    print("confusion_matrix:\n{}".format(summary["confusion_matrix"]))

    save_dir = "./{}_visualize_test/".format(config.task_name)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "ensemble_predictions.txt")
    with open(save_path, "w", encoding="utf-8") as f:
        for patient_id, label, pred, probs in all_results:
            f.write("{} label={} pred={} probs={}\n".format(patient_id, label, pred, np.array2string(probs, precision=4)))
