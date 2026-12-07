from monai.networks.nets import AttentionUnet, UNet


def build_model(name="attention_unet", channels=(16, 32, 64), strides=(2, 2, 2)):
    if name == "attention_unet":
        return AttentionUnet(spatial_dims=3, in_channels=1, out_channels=1, channels=channels, strides=strides)
    if name == "unet":
        # UNet takes one less stride than channels
        return UNet(spatial_dims=3, in_channels=1, out_channels=1, channels=channels, strides=strides[: len(channels) - 1])
    raise ValueError(f"unknown model: {name}")
