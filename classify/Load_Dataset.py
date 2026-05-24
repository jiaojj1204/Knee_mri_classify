import os
from typing import Callable, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# =========================
# 通用图像处理函数
# =========================
def normalize_percentile(image: np.ndarray, lower: float = 0.5, upper: float = 99.5) -> np.ndarray:
    """按百分位截断并归一化到 [0, 1]。"""
    low = np.percentile(image, lower)
    high = np.percentile(image, upper)
    if high <= low:
        return np.zeros_like(image, dtype=np.float32)
    image = np.clip(image, low, high)
    image = (image - low) / (high - low + 1e-8)
    return image.astype(np.float32)


def pad_or_crop_depth(image: torch.Tensor, target_d: int) -> torch.Tensor:
    """将 [C, D, H, W] 的深度 D 调整到 target_d。"""
    _, d, _, _ = image.shape
    if d > target_d:
        start = (d - target_d) // 2
        return image[:, start:start + target_d, :, :]
    if d < target_d:
        pad_front = (target_d - d) // 2
        pad_back = target_d - d - pad_front
        image = F.pad(image, (0, 0, 0, 0, pad_front, pad_back), mode="constant", value=0)
    return image


def center_crop_2d(image: torch.Tensor, output_size: Tuple[int, int]) -> torch.Tensor:
    """将 [C, H, W] 中心裁剪/补零到目标尺寸。"""
    _, h, w = image.shape
    target_h, target_w = output_size

    pad_h = max(target_h - h, 0)
    pad_w = max(target_w - w, 0)
    if pad_h > 0 or pad_w > 0:
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        image = F.pad(image, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=0)
        _, h, w = image.shape

    start_h = (h - target_h) // 2
    start_w = (w - target_w) // 2
    return image[:, start_h:start_h + target_h, start_w:start_w + target_w]


def center_crop_hw_3d(image: torch.Tensor, output_size: Tuple[int, int]) -> torch.Tensor:
    """将 [C, D, H, W] 的 H/W 中心裁剪/补零到目标尺寸。"""
    _, _, h, w = image.shape
    target_h, target_w = output_size

    pad_h = max(target_h - h, 0)
    pad_w = max(target_w - w, 0)
    if pad_h > 0 or pad_w > 0:
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        image = F.pad(image, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=0)
        _, _, h, w = image.shape

    start_h = (h - target_h) // 2
    start_w = (w - target_w) // 2
    return image[:, :, start_h:start_h + target_h, start_w:start_w + target_w]


def _read_label_dict(
    label_path: str,
    patient_col: str = "Patient ID",
    label_col: str = "ACL",
    default_header: Optional[int] = "infer",
    zero_fill: Optional[int] = None,
) -> Dict[str, int]:
    """读取标签文件，兼容有表头和无表头两种 CSV。"""
    df = pd.read_csv(label_path, header=default_header)

    if patient_col in df.columns and label_col in df.columns:
        pid_series = df[patient_col]
        label_series = df[label_col]
    else:
        # 对于无表头CSV，header='infer' 会把第一行当列名，导致丢失第一条样本。
        # 因此在未命中列名时，回退为 header=None 再读一次。
        df_no_header = pd.read_csv(label_path, header=None)
        if df_no_header.shape[1] < 2:
            raise ValueError("标签文件至少需要两列: patient_id, label")
        pid_series = df_no_header.iloc[:, 0]
        label_series = df_no_header.iloc[:, 1]

    label_dict: Dict[str, int] = {}
    for pid, label in zip(pid_series, label_series):
        pid_str = str(pid).strip()
        if zero_fill is not None and pid_str.isdigit():
            pid_str = pid_str.zfill(zero_fill)
        label_dict[pid_str] = int(label)

    return label_dict


# =========================
# Knee MRI 数据集
# =========================
class KneeMRIClassificationDataset(Dataset):
    """适配膝关节 NIfTI 目录结构的分类数据集。"""

    def __init__(
        self,
        dataset_path: str,
        label_path: str,
        patient_col: str = "Patient ID",
        label_col: str = "ACL",
        modalities: Optional[List[str]] = None,
        spatial_dims: int = 3,
        image_size=None,
        transform: Optional[Callable] = None,
        split_patients: Optional[List[str]] = None,
        use_middle_slice: bool = True,
    ) -> None:
        self.dataset_path = dataset_path
        self.label_path = label_path
        self.patient_col = patient_col
        self.label_col = label_col
        self.modalities = modalities if modalities is not None else ["pdsag"]
        self.spatial_dims = spatial_dims
        self.image_size = image_size
        self.transform = transform
        self.use_middle_slice = use_middle_slice

        if self.spatial_dims not in [2, 3]:
            raise ValueError("spatial_dims 必须为 2 或 3")

        self.label_dict = _read_label_dict(
            label_path=self.label_path,
            patient_col=self.patient_col,
            label_col=self.label_col,
            default_header="infer",
            zero_fill=None,
        )

        # -----------------------------
        # 第一步：先找“目录存在且文件存在”的候选病人
        # -----------------------------
        candidate_patients = []
        for pid in sorted(self.label_dict.keys()):
            patient_dir = os.path.join(self.dataset_path, pid)
            if not os.path.isdir(patient_dir):
                continue
            if all(os.path.exists(os.path.join(patient_dir, f"{modality}.nii.gz")) for modality in self.modalities):
                candidate_patients.append(pid)

        # -----------------------------
        # 第二步：如果给了 split，就先按 split 过滤
        # -----------------------------
        if split_patients is not None:
            split_set = {str(x).strip() for x in split_patients}
            candidate_patients = [pid for pid in candidate_patients if pid in split_set]

        # -----------------------------
        # 第三步：新增坏样本过滤
        # -----------------------------
        self.patient_list = []
        self.bad_cases = []

        for pid in candidate_patients:
            ok, reason = self._check_patient_valid(pid)
            if ok:
                self.patient_list.append(pid)
            else:
                self.bad_cases.append((pid, reason))

        if len(self.bad_cases) > 0:
            print(f"[KneeMRIClassificationDataset] 过滤掉 {len(self.bad_cases)} 个异常样本")
            for pid, reason in self.bad_cases[:20]:
                print(f"  - {pid}: {reason}")
            if len(self.bad_cases) > 20:
                print("  ...")

    def __len__(self) -> int:
        return len(self.patient_list)

    # =============================
    # 新增：检查单个 nii 文件是否合法
    # =============================
    def _check_nii_file_valid(self, path: str):
        """
        返回:
            (True, None)              -> 文件合法
            (False, reason_string)    -> 文件不合法
        """
        if not os.path.exists(path):
            return False, f"文件不存在: {path}"

        try:
            img = nib.load(path)
        except Exception as e:
            return False, f"nib.load失败: {path}, error={repr(e)}"

        # 这里必须要求是3D体数据
        # 因为即便 spatial_dims=2，你现在的 2D 逻辑也是从 3D 体数据里取中间切片
        if len(img.shape) != 3:
            return False, f"不是3D NIfTI: {path}, shape={img.shape}"

        if any(s <= 0 for s in img.shape):
            return False, f"NIfTI shape 非法: {path}, shape={img.shape}"

        # 再检查 canonical 重排是否成功
        try:
            img = nib.as_closest_canonical(img)
            data = img.get_fdata(dtype=np.float32)
        except Exception as e:
            return False, f"canonical/get_fdata失败: {path}, error={repr(e)}"

        if data.ndim != 3:
            return False, f"读取后不是3D数据: {path}, data.shape={data.shape}"

        if any(s <= 0 for s in data.shape):
            return False, f"读取后 data shape 非法: {path}, data.shape={data.shape}"

        return True, None

    # =============================
    # 新增：检查一个病人的所有模态是否都合法
    # =============================
    def _check_patient_valid(self, patient_id: str):
        for modality in self.modalities:
            path = os.path.join(self.dataset_path, patient_id, f"{modality}.nii.gz")
            ok, reason = self._check_nii_file_valid(path)
            if not ok:
                return False, f"{modality}: {reason}"
        return True, None

    def _load_nii_3d(self, path: str) -> torch.Tensor:
        try:
            img = nib.load(path)
        except Exception as e:
            raise RuntimeError(f"nib.load失败: {path}, error={repr(e)}")

        if len(img.shape) != 3:
            raise ValueError(f"不是3D NIfTI: {path}, shape={img.shape}")

        if any(s <= 0 for s in img.shape):
            raise ValueError(f"NIfTI shape 非法: {path}, shape={img.shape}")

        try:
            nii = nib.as_closest_canonical(img)
            image = nii.get_fdata(dtype=np.float32)
        except Exception as e:
            raise RuntimeError(f"canonical/get_fdata失败: {path}, error={repr(e)}")

        if image.ndim != 3:
            raise ValueError(f"读取后不是3D数据: {path}, image.shape={image.shape}")

        if any(s <= 0 for s in image.shape):
            raise ValueError(f"读取后 image shape 非法: {path}, image.shape={image.shape}")

        image = normalize_percentile(image)
        image = np.transpose(image, (2, 0, 1))   # [D, H, W]
        image = torch.from_numpy(image).unsqueeze(0)   # [1, D, H, W]

        if self.image_size is not None:
            if len(self.image_size) != 3:
                raise ValueError("3D 模式下 image_size 应为 (D, H, W)")
            target_d, target_h, target_w = self.image_size
            image = center_crop_hw_3d(image, (target_h, target_w))
            image = pad_or_crop_depth(image, target_d)

        return image

    def _load_nii_2d(self, path: str) -> torch.Tensor:
        try:
            img = nib.load(path)
        except Exception as e:
            raise RuntimeError(f"nib.load失败: {path}, error={repr(e)}")

        if len(img.shape) != 3:
            raise ValueError(f"2D模式要求源文件仍为3D体数据: {path}, shape={img.shape}")

        if any(s <= 0 for s in img.shape):
            raise ValueError(f"NIfTI shape 非法: {path}, shape={img.shape}")

        try:
            nii = nib.as_closest_canonical(img)
            image = nii.get_fdata(dtype=np.float32)
        except Exception as e:
            raise RuntimeError(f"canonical/get_fdata失败: {path}, error={repr(e)}")

        if image.ndim != 3:
            raise ValueError(f"读取后不是3D数据: {path}, image.shape={image.shape}")

        if any(s <= 0 for s in image.shape):
            raise ValueError(f"读取后 image shape 非法: {path}, image.shape={image.shape}")

        image = normalize_percentile(image)

        if not self.use_middle_slice:
            raise NotImplementedError("当前仅实现中间切片策略(use_middle_slice=True)")

        # 取 canonical 后第三维的中间切片
        image = image[:, :, image.shape[2] // 2]
        image = torch.from_numpy(image).unsqueeze(0)   # [1, H, W]

        if self.image_size is not None:
            if len(self.image_size) != 2:
                raise ValueError("2D 模式下 image_size 应为 (H, W)")
            image = center_crop_2d(image, self.image_size)

        return image

    def __getitem__(self, idx):
        patient_id = self.patient_list[idx]
        label = torch.tensor(self.label_dict[patient_id], dtype=torch.long)

        images = []
        for modality in self.modalities:
            path = os.path.join(self.dataset_path, patient_id, f"{modality}.nii.gz")
            image = self._load_nii_3d(path) if self.spatial_dims == 3 else self._load_nii_2d(path)
            images.append(image)

        image = torch.cat(images, dim=0)
        if self.transform is not None:
            image = self.transform(image)

        return {"image": image, "label": label}, patient_id
# class KneeMRIClassificationDataset(Dataset):
#     """适配膝关节 NIfTI 目录结构的分类数据集。"""

#     def __init__(
#         self,
#         dataset_path: str,
#         label_path: str,
#         patient_col: str = "Patient ID",
#         label_col: str = "ACL",
#         modalities: Optional[List[str]] = None,
#         spatial_dims: int = 3,
#         image_size=None,
#         transform: Optional[Callable] = None,
#         split_patients: Optional[List[str]] = None,
#         use_middle_slice: bool = True,
#     ) -> None:
#         self.dataset_path = dataset_path
#         self.label_path = label_path
#         self.patient_col = patient_col
#         self.label_col = label_col
#         self.modalities = modalities if modalities is not None else ["pdsag"]
#         self.spatial_dims = spatial_dims
#         self.image_size = image_size
#         self.transform = transform
#         self.use_middle_slice = use_middle_slice

#         if self.spatial_dims not in [2, 3]:
#             raise ValueError("spatial_dims 必须为 2 或 3")

#         self.label_dict = _read_label_dict(
#             label_path=self.label_path,
#             patient_col=self.patient_col,
#             label_col=self.label_col,
#             default_header="infer",
#             zero_fill=None,
#         )

#         self.patient_list = []
#         for pid in sorted(self.label_dict.keys()):
#             patient_dir = os.path.join(self.dataset_path, pid)
#             if not os.path.isdir(patient_dir):
#                 continue
#             if all(os.path.exists(os.path.join(patient_dir, f"{modality}.nii.gz")) for modality in self.modalities):
#                 self.patient_list.append(pid)

#         if split_patients is not None:
#             split_set = {str(x).strip() for x in split_patients}
#             self.patient_list = [pid for pid in self.patient_list if pid in split_set]

#     def __len__(self) -> int:
#         return len(self.patient_list)

#     def _load_nii_3d(self, path: str) -> torch.Tensor:
#         nii = nib.as_closest_canonical(nib.load(path))
#         image = normalize_percentile(nii.get_fdata(dtype=np.float32))
#         image = np.transpose(image, (2, 0, 1))
#         image = torch.from_numpy(image).unsqueeze(0)

#         if self.image_size is not None:
#             if len(self.image_size) != 3:
#                 raise ValueError("3D 模式下 image_size 应为 (D, H, W)")
#             target_d, target_h, target_w = self.image_size
#             image = center_crop_hw_3d(image, (target_h, target_w))
#             image = pad_or_crop_depth(image, target_d)

#         return image

#     def _load_nii_2d(self, path: str) -> torch.Tensor:
#         nii = nib.as_closest_canonical(nib.load(path))
#         image = normalize_percentile(nii.get_fdata(dtype=np.float32))

#         if not self.use_middle_slice:
#             raise NotImplementedError("当前仅实现中间切片策略(use_middle_slice=True)")

#         image = image[:, :, image.shape[2] // 2]
#         image = torch.from_numpy(image).unsqueeze(0)

#         if self.image_size is not None:
#             if len(self.image_size) != 2:
#                 raise ValueError("2D 模式下 image_size 应为 (H, W)")
#             image = center_crop_2d(image, self.image_size)

#         return image

#     def __getitem__(self, idx):
#         patient_id = self.patient_list[idx]
#         label = torch.tensor(self.label_dict[patient_id], dtype=torch.long)

#         images = []
#         for modality in self.modalities:
#             path = os.path.join(self.dataset_path, patient_id, f"{modality}.nii.gz")
#             image = self._load_nii_3d(path) if self.spatial_dims == 3 else self._load_nii_2d(path)
#             images.append(image)

#         image = torch.cat(images, dim=0)
#         if self.transform is not None:
#             image = self.transform(image)

#         return {"image": image, "label": label}, patient_id


# =========================
# MRNet 数据集
# =========================
class MRNetClassificationDataset(Dataset):
    """适配 MRNet .npy 目录结构的分类数据集。"""

    def __init__(
        self,
        dataset_path: str,
        label_path: str,
        patient_col: str = "Patient ID",
        label_col: str = "label",
        modalities: Optional[List[str]] = None,
        spatial_dims: int = 3,
        image_size=None,
        transform: Optional[Callable] = None,
        split_patients: Optional[List[str]] = None,
        id_zero_fill: int = 4,
        task: Optional[str] = None,
    ) -> None:
        self.dataset_path = dataset_path
        self.label_path = label_path
        self.patient_col = patient_col
        self.label_col = label_col
        self.task = task

        self.modalities = modalities if modalities is not None else ["sagittal"]
        self.spatial_dims = spatial_dims
        self.image_size = image_size
        self.transform = transform
        self.id_zero_fill = id_zero_fill

        if self.spatial_dims != 3:
            raise ValueError("MRNet 当前仅支持 3D 输入")

        self.label_dict = _read_label_dict(
            label_path=self.label_path,
            patient_col=self.patient_col,
            label_col=self.task if self.task else self.label_col,
            default_header="infer",
            zero_fill=self.id_zero_fill,
        )

        self.patient_list = []
        for pid in sorted(self.label_dict.keys(), key=lambda x: int(x) if str(x).isdigit() else x):
            if all(os.path.exists(os.path.join(self.dataset_path, modality, f"{pid}.npy")) for modality in self.modalities):
                self.patient_list.append(pid)

        if split_patients is not None:
            split_set = {
                str(x).zfill(self.id_zero_fill) if str(x).isdigit() else str(x).strip()
                for x in split_patients
            }
            self.patient_list = [pid for pid in self.patient_list if pid in split_set]

    def __len__(self) -> int:
        return len(self.patient_list)

    def _load_npy_3d(self, path: str) -> torch.Tensor:
        image = np.load(path).astype(np.float32)
        image = normalize_percentile(image)
        image = torch.from_numpy(image).unsqueeze(0)

        if self.image_size is not None:
            if len(self.image_size) != 3:
                raise ValueError("MRNet 模式下 image_size 应为 (D, H, W)")
            target_d, target_h, target_w = self.image_size
            image = center_crop_hw_3d(image, (target_h, target_w))
            image = pad_or_crop_depth(image, target_d)

        return image

    def __getitem__(self, idx):
        patient_id = self.patient_list[idx]
        label = torch.tensor(self.label_dict[patient_id], dtype=torch.long)

        images = []
        for modality in self.modalities:
            path = os.path.join(self.dataset_path, modality, f"{patient_id}.npy")
            images.append(self._load_npy_3d(path))

        image = torch.cat(images, dim=0)
        if self.transform is not None:
            image = self.transform(image)

        return {"image": image, "label": label}, patient_id


# =========================
# 数据集注册与工厂
# =========================
DATASET_REGISTRY: Dict[str, type] = {}


def register_dataset(name: str):
    """注册数据集类，便于后续按名称创建。"""

    def _decorator(dataset_cls):
        DATASET_REGISTRY[name] = dataset_cls
        return dataset_cls

    return _decorator


register_dataset("knee_mri")(KneeMRIClassificationDataset)
register_dataset("MM_data")(KneeMRIClassificationDataset)
register_dataset("mrnet")(MRNetClassificationDataset)


def create_classification_dataset(dataset_name: str, **dataset_kwargs) -> Dataset:
    """根据数据集名称创建 Dataset 实例。"""
    if dataset_name not in DATASET_REGISTRY:
        raise KeyError("不支持的数据集 {}，可选 {}".format(dataset_name, sorted(DATASET_REGISTRY.keys())))
    return DATASET_REGISTRY[dataset_name](**dataset_kwargs)


def create_classification_dataloader(
    dataset_name: str,
    dataset_kwargs: Dict,
    batch_size: int = 1,
    shuffle: bool = True,
    num_workers: int = 0,
):
    """创建 Dataset 与 DataLoader。"""
    dataset = create_classification_dataset(dataset_name, **dataset_kwargs)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )
    return dataset, dataloader


# =========================
# 基于 Config 的统一入口
# =========================
def _get_dataset_name(config_module) -> str:
    """兼容 task_name 与 dataset_name 两种配置键。"""
    return getattr(config_module, "dataset_name", getattr(config_module, "task_name", "knee_mri"))


def build_dataset_from_config(config_module, split_patients=None, is_test: bool = False):
    """根据配置模块构建训练集或测试集。"""
    dataset_name = _get_dataset_name(config_module)

    dataset_path = getattr(config_module, "test_dataset" if is_test else "train_dataset")
    label_path = getattr(config_module, "test_label_path" if is_test else "train_label_path")

    dataset_private_kwargs = dict(getattr(config_module, "dataset_kwargs", {}))
    sub_task = getattr(config_module, "sub_task", None)

    common_kwargs = {
        "dataset_path": dataset_path,
        "label_path": label_path,
        "patient_col": getattr(config_module, "patient_col", "Patient ID"),
        "label_col": getattr(config_module, "label_col", "ACL"),
        "modalities": getattr(config_module, "modalities", ["pdsag"]),
        "spatial_dims": getattr(config_module, "spatial_dims", 3),
        "image_size": getattr(config_module, "image_size", None),
        "split_patients": split_patients,
    }

    if dataset_name == "knee_mri":
        common_kwargs["use_middle_slice"] = getattr(config_module, "use_middle_slice", True)
    elif dataset_name == "mrnet":
        # MRNet 优先读取 sub_task 对应列（abnormal/acl/meniscus）。
        if sub_task is not None and "task" not in dataset_private_kwargs:
            dataset_private_kwargs["task"] = str(sub_task)
        if sub_task is not None and "label_col" not in dataset_private_kwargs:
            common_kwargs["label_col"] = str(sub_task)

    common_kwargs.update(dataset_private_kwargs)

    return create_classification_dataset(dataset_name=dataset_name, **common_kwargs)

def simple_test():
    """
    简单测试函数：
    1. 测试 MRNet
    2. 测试 KneeMRI（如果路径存在再取消注释）
    """
    # # =========================
    # # 1) MRNet 测试
    # # =========================
    # mrnet_kwargs = {
    #     "dataset_path": "/home/jjj/data/train",
    #     "label_path": "/home/jjj/data/train-acl.csv",
    #     "modalities": ["coronal"],   # 可改为 ["coronal", "sagittal", "axial"]
    #     "spatial_dims": 3,
    #     "image_size": (32, 160, 160),
    # }

    # mrnet_dataset, mrnet_loader = create_classification_dataloader(
    #     dataset_name="mrnet",
    #     dataset_kwargs=mrnet_kwargs,
    #     batch_size=1,
    #     shuffle=False,
    #     num_workers=0,
    # )

    # print("===== MRNet Test =====")
    # print("dataset size:", len(mrnet_dataset))

    # for sample, patient_id in mrnet_loader:
    #     print("patient_id:", patient_id)
    #     print("image shape:", sample["image"].shape)
    #     print("label shape:", sample["label"].shape)
    #     print("label:", sample["label"])
    #     break

    # =========================
    # 2) KneeMRI 测试
    # =========================
    # 如果你有自己的 KneeMRI 数据，再把这段取消注释
    
    kneemri_kwargs = {
        "dataset_path": "C:\\Users\\jiaoj\\Desktop\\biye\\main\\datasets\\Knee_data\\Train_Folder",
        "label_path": "C:\\Users\\jiaoj\\Desktop\\biye\\main\\datasets\\Knee_data\\acl_train_label.csv",
        "patient_col": "Patient ID",
        "label_col": "ACL",
        "modalities": ["pdsag"],
        "spatial_dims": 3,
        "image_size": (32, 160, 160),
        "use_middle_slice": True,
    }
    
    kneemri_dataset, kneemri_loader = create_classification_dataloader(
        dataset_name="knee_mri",
        dataset_kwargs=kneemri_kwargs,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )
    
    print("\n===== KneeMRI Test =====")
    print("dataset size:", len(kneemri_dataset))
    
    for sample, patient_id in kneemri_loader:
        print("patient_id:", patient_id)
        print("image shape:", sample["image"].shape)
        print("label shape:", sample["label"].shape)
        print("label:", sample["label"])
        break


if __name__ == "__main__":
    simple_test()
