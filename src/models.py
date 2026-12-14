"""Segmentation models (via segmentation-models-pytorch).

All models take a 1-channel normalized SAR image and output logits for the
4 classes (NA, rock, glacier, ocean). smp adapts the first convolution of
pretrained encoders to a single input channel.

Models:
    unet       U-Net, ResNet34 encoder pretrained on ImageNet (CNN baseline)
    unet_s1    U-Net, ResNet50 encoder pretrained on Sentinel-1 (SSL4EO-S12)
    segformer  SegFormer, MiT-B1 transformer encoder (ImageNet)
Train from scratch with weights=None (main.py --weights none).

sensor_head=True adds an auxiliary sensor classifier on the encoder output
(smp aux_params; sensors in preprocessing.SENSORS, TDX merged into TSX).
"""
import segmentation_models_pytorch as smp
import torch
from huggingface_hub import hf_hub_download

from preprocessing import NUM_CLASSES, SENSORS

# name -> (smp architecture, default encoder, default weights)
ARCHITECTURES = {
    "unet": ("unet", "resnet34", "imagenet"),          # CNN, skip connections, fine details
    "unet_s1": ("unet", "resnet50", "ssl4eo_s1"),      # same, encoder pretrained on SAR images
    "segformer": ("segformer", "mit_b1", "imagenet"),  # transformer encoder, global context
}


# SAR-pretrained encoder: ResNet50 pretrained with MoCo on Sentinel-1 GRD
# (VV+VH) images of SSL4EO-S12 (Wang et al., 2023), weights hosted by torchgeo.
SSL4EO_S1 = dict(
    repo="torchgeo/resnet50_sentinel1_all_moco",
    filename="resnet50_sentinel1_all_moco-906e4356.pth", 
    encoder="resnet50"
)


def _load_ssl4eo_s1(encoder):
    """Load SSL4EO-S12 Sentinel-1 weights into an smp ResNet50 encoder.

    The pretrained first convolution expects 2 channels (VV, VH); we sum its
    weights over the channel dimension to get a 1-channel convolution (same
    response as feeding our single SAR band in both channels).
    """

    path = hf_hub_download(SSL4EO_S1["repo"], SSL4EO_S1["filename"])
    sd = torch.load(path, map_location="cpu", weights_only=True)
    sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
    sd["conv1.weight"] = sd["conv1.weight"].sum(dim=1, keepdim=True)
    # smp overrides load_state_dict; use the plain nn.Module version, strict
    # so that any missing/unexpected key raises an error
    torch.nn.Module.load_state_dict(encoder, sd, strict=True)


def build_model(name, encoder=None, weights="default", sensor_head=False):
    """Build a model by name.

    weights: "default" (the one listed in ARCHITECTURES), "imagenet",
    "ssl4eo_s1" (ResNet50 only) or None (random init).
    sensor_head: add the auxiliary sensor classifier (global average pooling,
    dropout 0.2, linear layer) on the deepest encoder features.
    """
    arch, default_encoder, default_weights = ARCHITECTURES[name]
    encoder = encoder or default_encoder
    weights = default_weights if weights == "default" else weights
    if weights == "ssl4eo_s1" and encoder != SSL4EO_S1["encoder"]:
        raise ValueError(f"ssl4eo_s1 weights require encoder={SSL4EO_S1['encoder']}")
    aux = dict(pooling="avg", dropout=0.2, classes=len(SENSORS)) if sensor_head else None

    model = smp.create_model(
        arch,
        encoder_name=encoder,
        encoder_weights="imagenet" if weights == "imagenet" else None,
        in_channels=1,
        classes=NUM_CLASSES,
        aux_params=aux,
    )
    if weights == "ssl4eo_s1":
        _load_ssl4eo_s1(model.encoder)
    return model


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
