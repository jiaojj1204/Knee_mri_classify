import os
import time

import torch

# PARAMETERS
save_model = True
use_swanlab = False
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
use_cuda = torch.cuda.is_available()
seed = 666
os.environ["PYTHONHASHSEED"] = str(seed)

kfold = 5
cosineLR = True
n_channels = 3
n_labels = 1
epochs = 500
img_size = 224
img_size2 = 224
print_frequency = 1
save_frequency = 5000
vis_frequency = 5000

task_name = "Knee_data"
# task_name = "ISIC18"
# task_name = "Synapse"

if task_name == "Knee_data":
    learning_rate = 1e-3
    batch_size = 4
    early_stopping_patience = 100
    print_frequency = 5

model_name = "UDTransNet"

if task_name == "Knee_data":
    if model_name == "UNet":
        test_session = "Test_session_"
    if model_name == "R34_UNet":
        test_session = "Test_session_"
    if model_name == "UDTransNet":
        test_session = "Test_session_03.22_21h54"

if task_name == "Synapse":
    train_dataset = "./datasets/Synapse/train_npz/"
    test_dataset = "./datasets/Synapse/test_vol_h5/"
else:
    train_dataset = "./datasets/" + task_name + "/Train_Folder/"
    test_dataset = "./datasets/" + task_name + "/Test_Folder/"

session_name = "Test_session" + "_" + time.strftime("%m.%d_%Hh%M")
save_path = task_name + "_kfold/" + model_name + "/" + session_name + "/"
model_path = save_path + "models/"
logger_path = save_path + session_name + ".log"
visualize_path = save_path + "visualize_val/"

# SwanLab configs
swanlab_project = "segmentation_" + task_name
swanlab_workspace = None
swanlab_mode = "cloud"  # set "offline" for local logging without upload
swanlab_log_frequency = 50
swanlab_smoothing_alpha = 0.2
