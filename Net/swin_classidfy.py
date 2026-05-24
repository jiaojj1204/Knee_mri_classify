# import torch
# import torch.nn as nn
# from collections.abc import Sequence
# from typing_extensions import Final

# from monai.utils import ensure_tuple_rep, look_up_option
# from monai.networks.blocks import PatchEmbed
# from monai.networks.layers import trunc_normal_
# # from swin_unetr_components import SwinTransformer
# # 将第 9 行改为：
# from Net.swin_unetr_components import SwinTransformer
# # 假设这些类你已经在当前文件里定义好了
# # SwinTransformer, MERGING_MODE

# MERGING_MODE = "merging"
# class SwinClassifier(nn.Module):
#     patch_size: Final[int] = 2

#     def __init__(
#         self,
#         in_channels: int,
#         num_classes: int,
#         depths: Sequence[int] = (2, 2, 2, 2),
#         num_heads: Sequence[int] = (3, 6, 12, 24),
#         feature_size: int = 24,
#         drop_rate: float = 0.0,
#         attn_drop_rate: float = 0.0,
#         dropout_path_rate: float = 0.0,
#         use_checkpoint: bool = False,
#         spatial_dims: int = 3,
#         downsample="merging",
#         use_v2=False,
#     ):
#         super().__init__()

#         patch_sizes = ensure_tuple_rep(self.patch_size, spatial_dims)
#         window_size = ensure_tuple_rep(7, spatial_dims)

#         self.swinViT = SwinTransformer(
#             in_chans=in_channels,
#             embed_dim=feature_size,
#             window_size=window_size,
#             patch_size=patch_sizes,
#             depths=depths,
#             num_heads=num_heads,
#             mlp_ratio=4.0,
#             qkv_bias=True,
#             drop_rate=drop_rate,
#             attn_drop_rate=attn_drop_rate,
#             drop_path_rate=dropout_path_rate,
#             norm_layer=nn.LayerNorm,
#             use_checkpoint=use_checkpoint,
#             spatial_dims=spatial_dims,
#             downsample=look_up_option(downsample, MERGING_MODE) if isinstance(downsample, str) else downsample,
#             use_v2=use_v2,
#         )

#         self.spatial_dims = spatial_dims
#         final_dim = feature_size * (2 ** len(depths))  # 24 * 16 = 384

#         if spatial_dims == 3:
#             self.pool = nn.AdaptiveAvgPool3d(1)
#         else:
#             self.pool = nn.AdaptiveAvgPool2d(1)

#         self.head = nn.Linear(final_dim, num_classes)

#     def forward(self, x):
#         hidden_states_out = self.swinViT(x, normalize=True)
#         x = hidden_states_out[-1]   # 取最后一层特征 x4_out

#         x = self.pool(x)            # [B, C, 1, 1, 1] 或 [B, C, 1, 1]
#         x = torch.flatten(x, 1)     # [B, C]
#         logits = self.head(x)       # [B, num_classes]
#         return logits





# if __name__ == "__main__":
#     device = "cuda" if torch.cuda.is_available() else "cpu"

#     # 2D 示例
#     model = SwinClassifier(
#         in_channels=1,
#         num_classes=2,
#         feature_size=24,
#         spatial_dims=2,
#     ).to(device)

#     x = torch.randn(4, 1, 256, 256).to(device)
#     logits = model(x)

#     print("2D input shape :", x.shape)
#     print("2D logits shape:", logits.shape)

#     # 3D 示例
#     model3d = SwinClassifier(
#         in_channels=1,
#         num_classes=2,
#         feature_size=24,
#         spatial_dims=3,
#     ).to(device)

#     x3 = torch.randn(2, 1, 96, 96, 96).to(device)
#     logits3 = model3d(x3)

#     print("3D input shape :", x3.shape)
#     print("3D logits shape:", logits3.shape)
# import torch
# import torch.nn as nn
# from collections.abc import Sequence
# from typing_extensions import Final

# from monai.utils import ensure_tuple_rep, look_up_option
# from monai.networks.blocks import PatchEmbed
# from monai.networks.layers import trunc_normal_
# # from swin_unetr_components import SwinTransformer
# # 将第 9 行改为：
# from Net.swin_unetr_components import SwinTransformer
# # 假设这些类你已经在当前文件里定义好了
# # SwinTransformer, MERGING_MODE

# MERGING_MODE = "merging"


# class MultiScaleFusion(nn.Module):
#     """
#     不改变分类器输入输出，只在内部做多尺度融合：
#     1. 对每一层特征做全局池化
#     2. 映射到统一维度 final_dim
#     3. 用可学习权重融合多层信息
#     4. 输出仍为 [B, final_dim]
#     """

#     def __init__(
#         self,
#         in_dims: Sequence[int],
#         final_dim: int,
#         spatial_dims: int = 3,
#         drop_rate: float = 0.0,
#     ):
#         super().__init__()

#         self.in_dims = list(in_dims)
#         self.final_dim = final_dim
#         self.num_scales = len(in_dims)
#         self.spatial_dims = spatial_dims

#         if spatial_dims == 3:
#             self.pool = nn.AdaptiveAvgPool3d(1)
#         else:
#             self.pool = nn.AdaptiveAvgPool2d(1)

#         # 每个尺度映射到统一维度 final_dim
#         self.proj_layers = nn.ModuleList()
#         for dim in in_dims:
#             self.proj_layers.append(
#                 nn.Sequential(
#                     nn.Linear(dim, final_dim),
#                     nn.LayerNorm(final_dim),
#                     nn.GELU(),
#                     nn.Dropout(drop_rate),
#                 )
#             )

#         # 根据所有尺度的 pooled feature 预测每个尺度的权重
#         total_dim = sum(in_dims)
#         self.attn = nn.Sequential(
#             nn.Linear(total_dim, final_dim),
#             nn.GELU(),
#             nn.Dropout(drop_rate),
#             nn.Linear(final_dim, self.num_scales)
#         )

#         # 融合后的归一化
#         self.out_norm = nn.LayerNorm(final_dim)

#     def forward(self, features):
#         """
#         features: hidden_states_out
#                   一般为 [x0_out, x1_out, x2_out, x3_out, x4_out]
#         return: [B, final_dim]
#         """
#         if len(features) != self.num_scales:
#             raise ValueError(
#                 f"MultiScaleFusion 期望输入 {self.num_scales} 个尺度特征，"
#                 f"但实际收到 {len(features)} 个。"
#             )

#         pooled_list = []
#         proj_list = []

#         for feat, proj in zip(features, self.proj_layers):
#             # feat:
#             # 2D -> [B, C, H, W]
#             # 3D -> [B, C, D, H, W]
#             vec = self.pool(feat)          # [B, C, 1, 1] or [B, C, 1, 1, 1]
#             vec = torch.flatten(vec, 1)    # [B, C]

#             pooled_list.append(vec)
#             proj_list.append(proj(vec))    # [B, final_dim]

#         # 拼接所有尺度原始 pooled 向量，用于计算权重
#         pooled_all = torch.cat(pooled_list, dim=1)   # [B, sum(in_dims)]
#         scale_logits = self.attn(pooled_all)         # [B, num_scales]
#         scale_weights = torch.softmax(scale_logits, dim=1)

#         # 加权融合
#         fused = 0.0
#         for i in range(self.num_scales):
#             fused = fused + proj_list[i] * scale_weights[:, i:i+1]

#         # 残差保留最后一层强语义信息
#         fused = fused + proj_list[-1]
#         fused = self.out_norm(fused)

#         return fused


# class SwinClassifier(nn.Module):
#     patch_size: Final[int] = 2

#     def __init__(
#         self,
#         in_channels: int,
#         num_classes: int,
#         depths: Sequence[int] = (2, 2, 2, 2),
#         num_heads: Sequence[int] = (3, 6, 12, 24),
#         feature_size: int = 24,
#         drop_rate: float = 0.0,
#         attn_drop_rate: float = 0.0,
#         dropout_path_rate: float = 0.0,
#         use_checkpoint: bool = False,
#         spatial_dims: int = 3,
#         downsample="merging",
#         use_v2=False,
#     ):
#         super().__init__()

#         patch_sizes = ensure_tuple_rep(self.patch_size, spatial_dims)
#         window_size = ensure_tuple_rep(7, spatial_dims)

#         self.swinViT = SwinTransformer(
#             in_chans=in_channels,
#             embed_dim=feature_size,
#             window_size=window_size,
#             patch_size=patch_sizes,
#             depths=depths,
#             num_heads=num_heads,
#             mlp_ratio=4.0,
#             qkv_bias=True,
#             drop_rate=drop_rate,
#             attn_drop_rate=attn_drop_rate,
#             drop_path_rate=dropout_path_rate,
#             norm_layer=nn.LayerNorm,
#             use_checkpoint=use_checkpoint,
#             spatial_dims=spatial_dims,
#             downsample=look_up_option(downsample, MERGING_MODE) if isinstance(downsample, str) else downsample,
#             use_v2=use_v2,
#         )

#         self.spatial_dims = spatial_dims
#         final_dim = feature_size * (2 ** len(depths))  # 24 * 16 = 384

#         if spatial_dims == 3:
#             self.pool = nn.AdaptiveAvgPool3d(1)
#         else:
#             self.pool = nn.AdaptiveAvgPool2d(1)

#         # 多尺度输出通道数：
#         # 假设 hidden_states_out = [x0, x1, x2, x3, x4]
#         # 通道数依次为:
#         # feature_size, feature_size*2, feature_size*4, feature_size*8, feature_size*16
#         stage_dims = [feature_size * (2 ** i) for i in range(len(depths) + 1)]

#         self.multi_scale_fusion = MultiScaleFusion(
#             in_dims=stage_dims,
#             final_dim=final_dim,
#             spatial_dims=spatial_dims,
#             drop_rate=drop_rate,
#         )

#         self.head = nn.Linear(final_dim, num_classes)

#     def forward(self, x):
#         hidden_states_out = self.swinViT(x, normalize=True)

#         # 原始写法：
#         # x = hidden_states_out[-1]
#         # x = self.pool(x)
#         # x = torch.flatten(x, 1)

#         # 新写法：融合多尺度后，输出仍然是 [B, final_dim]
#         x = self.multi_scale_fusion(hidden_states_out)

#         logits = self.head(x)       # [B, num_classes]
#         return logits





# if __name__ == "__main__":
#     device = "cuda" if torch.cuda.is_available() else "cpu"

#     # 2D 示例
#     model = SwinClassifier(
#         in_channels=1,
#         num_classes=2,
#         feature_size=24,
#         spatial_dims=2,
#     ).to(device)

#     x = torch.randn(4, 1, 256, 256).to(device)
#     logits = model(x)

#     print("2D input shape :", x.shape)
#     print("2D logits shape:", logits.shape)

#     # 3D 示例
#     model3d = SwinClassifier(
#         in_channels=1,
#         num_classes=2,
#         feature_size=24,
#         spatial_dims=3,
#     ).to(device)

#     x3 = torch.randn(2, 1, 96, 96, 96).to(device)
#     logits3 = model3d(x3)

#     print("3D input shape :", x3.shape)
#     print("3D logits shape:", logits3.shape)

   
import torch
import torch.nn as nn
from collections.abc import Sequence
from typing_extensions import Final

from monai.utils import ensure_tuple_rep, look_up_option
from monai.networks.layers import trunc_normal_

try:
    from Net.swin_unetr_components import SwinTransformer, MERGING_MODE
except ImportError:
    from Net.swin_unetr_components import SwinTransformer
    MERGING_MODE = None


class SEBlockND(nn.Module):
    """
    2D / 3D 通用的通道注意力模块。

    输入:
        2D: [B, C, H, W]
        3D: [B, C, D, H, W]

    输出:
        shape 不变
    """

    def __init__(self, channels: int, spatial_dims: int, reduction: int = 16):
        super().__init__()

        if spatial_dims == 3:
            self.pool = nn.AdaptiveAvgPool3d(1)
            conv = nn.Conv3d
        elif spatial_dims == 2:
            self.pool = nn.AdaptiveAvgPool2d(1)
            conv = nn.Conv2d
        else:
            raise ValueError(f"spatial_dims 必须为 2 或 3，但当前为 {spatial_dims}")

        hidden_channels = max(channels // reduction, 4)

        self.fc = nn.Sequential(
            conv(channels, hidden_channels, kernel_size=1, bias=True),
            nn.GELU(),
            conv(hidden_channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        weight = self.pool(x)
        weight = self.fc(weight)
        return x * weight


class GeMPoolingND(nn.Module):
    """
    2D / 3D 通用 GeM Pooling。

    相比普通平均池化，GeM 可以学习更关注高响应区域，
    对医学图像中局部异常区域更友好。

    输入:
        2D: [B, C, H, W]
        3D: [B, C, D, H, W]

    输出:
        2D: [B, C, 1, 1]
        3D: [B, C, 1, 1, 1]
    """

    def __init__(self, spatial_dims: int, p: float = 3.0, eps: float = 1e-6, learn_p: bool = True):
        super().__init__()

        if spatial_dims not in (2, 3):
            raise ValueError(f"spatial_dims 必须为 2 或 3，但当前为 {spatial_dims}")

        self.spatial_dims = spatial_dims
        self.eps = eps

        if learn_p:
            self.p = nn.Parameter(torch.ones(1) * p)
        else:
            self.register_buffer("p", torch.ones(1) * p)

    def forward(self, x):
        p = torch.clamp(self.p, min=1.0, max=6.0)
        x = x.clamp(min=self.eps).pow(p)

        if self.spatial_dims == 3:
            x = torch.mean(x, dim=(-3, -2, -1), keepdim=True)
        else:
            x = torch.mean(x, dim=(-2, -1), keepdim=True)

        x = x.pow(1.0 / p)
        return x


class SwinClassifier(nn.Module):
    """
    基于 Swin Transformer 的膝关节 MRI 分类模型。

    输入:
        spatial_dims = 2:
            x: [B, C, H, W]

        spatial_dims = 3:
            x: [B, C, D, H, W]

    输出:
        logits: [B, num_classes]

    模型结构:
        SwinTransformer
            ↓
        最后一层特征
            ↓
        SE 通道注意力
            ↓
        GeM Pooling
            ↓
        LayerNorm + MLP Head
            ↓
        logits
    """

    patch_size: Final[int] = 2

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        depths: Sequence[int] = (2, 2, 2, 2),
        num_heads: Sequence[int] = (3, 6, 12, 24),
        feature_size: int = 24,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        dropout_path_rate: float = 0.0,
        use_checkpoint: bool = False,
        spatial_dims: int = 3,
        downsample="merging",
        use_v2=False,
        se_reduction: int = 16,
        gem_p: float = 3.0,
        gem_learn_p: bool = True,
        head_hidden_ratio: float = 0.5,
        head_drop_rate: float = 0.2,
    ):
        super().__init__()

        self._check_init_args(
            in_channels=in_channels,
            num_classes=num_classes,
            depths=depths,
            num_heads=num_heads,
            feature_size=feature_size,
            spatial_dims=spatial_dims,
        )

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.depths = tuple(depths)
        self.num_heads = tuple(num_heads)
        self.feature_size = feature_size
        self.spatial_dims = spatial_dims

        patch_sizes = ensure_tuple_rep(self.patch_size, spatial_dims)
        window_size = ensure_tuple_rep(7, spatial_dims)
        resolved_downsample = self._resolve_downsample(downsample)

        self.swinViT = SwinTransformer(
            in_chans=in_channels,
            embed_dim=feature_size,
            window_size=window_size,
            patch_size=patch_sizes,
            depths=depths,
            num_heads=num_heads,
            mlp_ratio=4.0,
            qkv_bias=True,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=dropout_path_rate,
            norm_layer=nn.LayerNorm,
            use_checkpoint=use_checkpoint,
            spatial_dims=spatial_dims,
            downsample=resolved_downsample,
            use_v2=use_v2,
        )

        # 对默认 depths=(2,2,2,2), feature_size=24:
        # final_dim = 24 * 2^4 = 384
        self.final_dim = feature_size * (2 ** len(depths))

        # 模型层面改进 1：最后一级特征加入通道注意力
        self.channel_attention = SEBlockND(
            channels=self.final_dim,
            spatial_dims=spatial_dims,
            reduction=se_reduction,
        )

        # 模型层面改进 2：使用 GeM Pooling 替代普通平均池化
        self.pool = GeMPoolingND(
            spatial_dims=spatial_dims,
            p=gem_p,
            learn_p=gem_learn_p,
        )

        # 模型层面改进 3：使用更强的 MLP 分类头
        head_hidden_dim = max(int(self.final_dim * head_hidden_ratio), num_classes)

        self.head = nn.Sequential(
            nn.LayerNorm(self.final_dim),
            nn.Linear(self.final_dim, head_hidden_dim),
            nn.GELU(),
            nn.Dropout(head_drop_rate),
            nn.Linear(head_hidden_dim, num_classes),
        )

        self._init_weights()

    @staticmethod
    def _check_init_args(
        in_channels: int,
        num_classes: int,
        depths: Sequence[int],
        num_heads: Sequence[int],
        feature_size: int,
        spatial_dims: int,
    ) -> None:
        if spatial_dims not in (2, 3):
            raise ValueError(f"spatial_dims 必须为 2 或 3，但当前为 {spatial_dims}")

        if in_channels <= 0:
            raise ValueError(f"in_channels 必须大于 0，但当前为 {in_channels}")

        if num_classes <= 0:
            raise ValueError(f"num_classes 必须大于 0，但当前为 {num_classes}")

        if feature_size <= 0:
            raise ValueError(f"feature_size 必须大于 0，但当前为 {feature_size}")

        if len(depths) != len(num_heads):
            raise ValueError(
                f"depths 和 num_heads 长度必须一致，但当前 depths={len(depths)}, "
                f"num_heads={len(num_heads)}"
            )

        for i, head in enumerate(num_heads):
            if head <= 0:
                raise ValueError(f"num_heads[{i}] 必须大于 0，但当前为 {head}")

            dim = feature_size * (2 ** i)
            if dim % head != 0:
                raise ValueError(
                    f"第 {i} 个 stage 的通道数 {dim} 不能被 num_heads[{i}]={head} 整除。"
                    f"请调整 feature_size 或 num_heads。"
                )

    @staticmethod
    def _resolve_downsample(downsample):
        if isinstance(downsample, str) and MERGING_MODE is not None:
            return look_up_option(downsample, MERGING_MODE)

        return downsample

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

            elif isinstance(module, (nn.Conv2d, nn.Conv3d)):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        expected_ndim = self.spatial_dims + 2
        if x.ndim != expected_ndim:
            raise ValueError(
                f"输入维度不匹配。当前 spatial_dims={self.spatial_dims}，"
                f"期望输入维度为 {expected_ndim}，但实际输入 shape={tuple(x.shape)}"
            )

        hidden_states_out = self.swinViT(x, normalize=True)

        if isinstance(hidden_states_out, torch.Tensor):
            x = hidden_states_out
        else:
            x = hidden_states_out[-1]

        # [B, C, ...]，shape 不变
        x = self.channel_attention(x)

        # [B, C, 1, 1] 或 [B, C, 1, 1, 1]
        x = self.pool(x)

        # [B, C]
        x = torch.flatten(x, 1)

        # [B, num_classes]
        logits = self.head(x)

        return logits


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model2d = SwinClassifier(
        in_channels=1,
        num_classes=2,
        feature_size=24,
        spatial_dims=2,
    ).to(device)

    model2d.eval()

    x2d = torch.randn(4, 1, 256, 256).to(device)

    with torch.no_grad():
        logits2d = model2d(x2d)

    print("2D input shape :", x2d.shape)
    print("2D logits shape:", logits2d.shape)

    model3d = SwinClassifier(
        in_channels=1,
        num_classes=2,
        feature_size=24,
        spatial_dims=3,
    ).to(device)

    model3d.eval()

    x3d = torch.randn(2, 1, 96, 96, 96).to(device)

    with torch.no_grad():
        logits3d = model3d(x3d)

    print("3D input shape :", x3d.shape)
    print("3D logits shape:", logits3d.shape)