import torch
from swin_unetr import SwinUNETR

def build_swinunetr_for_input(input_shape, out_channels=3, feature_size=24, use_checkpoint=False):
    """
    根据 input_shape 自动构建 2D 或 3D 的 SwinUNETR
    2D: input_shape = (B, C, H, W)
    3D: input_shape = (B, C, D, H, W)
    """
    if len(input_shape) == 4:
        spatial_dims = 2
    elif len(input_shape) == 5:
        spatial_dims = 3
    else:
        raise ValueError(
            f"input_shape 必须是 4 维或 5 维，当前收到: {input_shape}"
        )

    in_channels = input_shape[1]

    model = SwinUNETR(
        in_channels=in_channels,
        out_channels=out_channels,
        feature_size=feature_size,
        depths=(2, 2, 2, 2),
        num_heads=(3, 6, 12, 24),
        norm_name="instance",
        drop_rate=0.0,
        attn_drop_rate=0.0,
        dropout_path_rate=0.0,
        normalize=True,
        use_checkpoint=use_checkpoint,
        spatial_dims=spatial_dims,
        downsample="merging",
        use_v2=False,
    )
    return model, spatial_dims


def debug_swinunetr_shapes_auto(model, input_shape, device="cpu"):
    model = model.to(device)
    model.eval()

    x = torch.randn(input_shape).to(device)

    with torch.no_grad():
        print("=" * 60)
        print(f"input       : {tuple(x.shape)}")

        hidden_states_out = model.swinViT(x, model.normalize)
        for i, h in enumerate(hidden_states_out):
            print(f"swinViT[{i}]  : {tuple(h.shape)}")

        enc0 = model.encoder1(x)
        print(f"enc0        : {tuple(enc0.shape)}")

        enc1 = model.encoder2(hidden_states_out[0])
        print(f"enc1        : {tuple(enc1.shape)}")

        enc2 = model.encoder3(hidden_states_out[1])
        print(f"enc2        : {tuple(enc2.shape)}")

        enc3 = model.encoder4(hidden_states_out[2])
        print(f"enc3        : {tuple(enc3.shape)}")

        dec4 = model.encoder10(hidden_states_out[4])
        print(f"dec4        : {tuple(dec4.shape)}")

        dec3 = model.decoder5(dec4, hidden_states_out[3])
        print(f"dec3        : {tuple(dec3.shape)}")

        dec2 = model.decoder4(dec3, enc3)
        print(f"dec2        : {tuple(dec2.shape)}")

        dec1 = model.decoder3(dec2, enc2)
        print(f"dec1        : {tuple(dec1.shape)}")

        dec0 = model.decoder2(dec1, enc1)
        print(f"dec0        : {tuple(dec0.shape)}")

        out = model.decoder1(dec0, enc0)
        print(f"decoder out : {tuple(out.shape)}")

        logits = model.out(out)
        print(f"logits      : {tuple(logits.shape)}")
        print("=" * 60)

    return logits


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 你只需要改这里的输入尺寸，就会自动切换 2D / 3D
    # 2D 示例:
    # input_shape = (1, 1, 256, 256)

    # 3D 示例:
    input_shape = (1, 1, 96, 96, 96)

    model, spatial_dims = build_swinunetr_for_input(
        input_shape=input_shape,
        out_channels=3,
        feature_size=24,
        use_checkpoint=False,
    )

    print(f"自动识别为 {spatial_dims}D 模型")

    logits = debug_swinunetr_shapes_auto(
        model=model,
        input_shape=input_shape,
        device=device,
    )

    print("\nfinal output shape:", tuple(logits.shape))