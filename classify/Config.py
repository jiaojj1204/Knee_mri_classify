import os
import time
import torch

# =========================
# 基础开关
# =========================
save_model = True
use_swanlab = True
# =========================
# 设备与随机性
# =========================
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
use_cuda = torch.cuda.is_available()
seed = 666
os.environ["PYTHONHASHSEED"] = str(seed)

# =========================
# 通用训练参数
# =========================
kfold = 5
cosineLR = True
epochs = 200
print_frequency = 20
save_frequency = 5000
vis_frequency = 5000

# =========================
# 任务选择
# 可选: "knee_mri", "mrnet"
# =========================
task_name = "knee_mri"

## 分类子任务
# sub_task = "acl"  # 可选: "abnormal", "acl", "meniscus"
sub_task = "PCL" 


# =========================
# 模型选择
# =========================
model_name = "swin_classify"
SUPPORTED_MODELS = [
    "swin_classify",
    "resnet18",
    "resnet34",
    "densenet121",
]
if model_name not in SUPPORTED_MODELS:
    raise ValueError(f"不支持的 model_name: {model_name}，可选 {SUPPORTED_MODELS}")

# =========================
# 数据集参数模板
# 说明：
# 1. 公共字段：训练主流程统一读取
# 2. 私有字段：放在 dataset_kwargs 中，由对应 Dataset 自己处理
# =========================
DATASET_CONFIGS = {
    "knee_mri": {
        # ===== 公共字段 =====
        "spatial_dims": 3,
        "num_classes": 3,
        "modalities": ["pdsag","pdcor","pdtra"],   # 可选: pdcor, pdsag, pdtra, t1sag, t2sag
        "image_size": (48, 192, 192),
        "use_middle_slice": True,

        "train_dataset": "/home/jjj/dataset/Knee_data/Train_Folder/",
        "train_label_path": "/home/jjj/dataset/Knee_data/acl_train_label.csv",
        "test_dataset": "/home/jjj/dataset/Knee_data/Test_Folder/",
        "test_label_path": "/home/jjj/dataset/Knee_data/acl_test_label.csv",

        # ===== 私有字段 =====
        "dataset_kwargs": {
            "patient_col": "Patient ID",
            "label_col": sub_task,
        }
    },

        "MM_data": {
        # ===== 公共字段 =====
        "spatial_dims": 3,
        "num_classes": 5,
        "modalities": ["pdtra","pdsag","pdcor"],   # 可选: pdcor, pdsag, pdtra, t1sag, t2sag
        "image_size": (96, 96, 96),
        # "image_size": (16, 96, 96),
        "use_middle_slice": True,

        "train_dataset": "/home/jjj/dataset/MM_data/MM_Train_Folder/",
        "train_label_path": "/home/jjj/dataset/MM_data/labels.csv",
        "test_dataset": "/home/jjj/dataset/MM_data/MM_Test_Folder/",
        "test_label_path": "/home/jjj/dataset/MM_data/test_labels.csv",

        # ===== 私有字段 =====
        "dataset_kwargs": {
            "patient_col": "Patient ID",
            "label_col": "MM"
        }
    },

    "mrnet": {
        # ===== 公共字段 =====
        "spatial_dims": 3,
        "num_classes": 2,
        "modalities": ["sagittal"],   # 可选: coronal, sagittal, axial
        "image_size": (32, 192, 192),
        "use_middle_slice": True,

        "train_dataset": "/home/jjj/data/train",
        f"train_label_path": "/home/jjj/data/train-{sub_task}.csv",
        "test_dataset": "/home/jjj/data/valid",
        f"test_label_path": "/home/jjj/data/valid-{sub_task}.csv",

        # ===== 私有字段 =====
        "dataset_kwargs": {

        }
    },
}

if task_name not in DATASET_CONFIGS:
    raise ValueError(f"不支持的 task_name: {task_name}，可选 {list(DATASET_CONFIGS.keys())}")

active_cfg = DATASET_CONFIGS[task_name]

# =========================
# 向下兼容变量（训练/测试脚本直接读取）
# 这里只读取公共字段
# =========================
dataset_name = task_name
spatial_dims = active_cfg["spatial_dims"]
num_classes = active_cfg["num_classes"]
modalities = active_cfg["modalities"]
in_channels = len(modalities)
image_size = active_cfg["image_size"]
use_middle_slice = active_cfg["use_middle_slice"]

train_dataset = active_cfg["train_dataset"]
train_label_path = active_cfg["train_label_path"]
label_path = train_label_path
test_dataset = active_cfg["test_dataset"]
test_label_path = active_cfg["test_label_path"]

# 私有字段统一收口在这里
dataset_kwargs = active_cfg.get("dataset_kwargs", {})

# =========================
# 训练超参数
# =========================
learning_rate = 1e-4
batch_size = 3
early_stopping_patience = 30
weight_decay = 1e-4
num_workers = 4
pretrained = False
dropout = 0.0
optimizer = "adam"
scheduler = "cosine_warm_restarts" if cosineLR else "none"
# 二分类建议用 auc 或 f1 选择最优模型，避免类别不平衡下 acc 偏置
best_model_metric = "auc" if num_classes == 2 else "acc"

# =========================
# 测试会话映射
# 键: (task_name, model_name)
# 值: 训练输出目录中的 session 名
# =========================
TEST_SESSION_MAP = {
    ("knee_mri", "swin_classify"): "Test_session_",
    ("knee_mri", "densenet121"): "Test_session_05.05_00h35",
    ("knee_mri", "r3d_18"): "Test_session_03.22_21h54",
    ("MM_data", "swin_classify"): "Test_session_",
    ("MM_data", "densenet121"): "Test_session_04.21_13h36",    
    ("MM_data", "r3d_18"): "Test_session_03.22_21h54",
    ("mrnet", "swin_classify"): "Test_session_",
    ("mrnet", "densenet121"): "Test_session_",
    ("mrnet", "r3d_18"): "Test_session_03.22_21h54",
}
test_session = TEST_SESSION_MAP.get((task_name, model_name), "Test_session_")

# =========================
# 输出目录
# =========================
session_name = "Test_session" + "_" + time.strftime("%m.%d_%Hh%M")
save_path = task_name + "_kfold/" + model_name + "/" + session_name + "/"
model_path = save_path + "models/"
logger_path = save_path + session_name + ".log"
visualize_path = save_path + "visualize_val/"

# =========================
# SwanLab 参数
# =========================
swanlab_project = "classification_" + task_name + "_cv"
swanlab_workspace = None
swanlab_mode = "cloud"   # 可改为 "offline"
swanlab_log_frequency = 50
swanlab_smoothing_alpha = 0.2
