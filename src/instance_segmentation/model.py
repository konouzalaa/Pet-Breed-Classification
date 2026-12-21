
import torch
from torchvision.models.detection import (
    maskrcnn_resnet50_fpn,
    MaskRCNN_ResNet50_FPN_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor


NUM_CLASSES = 2  # Background + Pet


def build_model(pretrained=True):
    """
    Build Mask R-CNN with a ResNet-50 FPN backbone.
    Use COCO pretrained weights and replace prediction heads.
    """

    weights = (
        MaskRCNN_ResNet50_FPN_Weights.DEFAULT
        if pretrained
        else None
    )

    model = maskrcnn_resnet50_fpn(
        weights=weights,
        weights_backbone=None
    )

    # Replace box classifier.
    box_features = model.roi_heads.box_predictor.cls_score.in_features

    model.roi_heads.box_predictor = FastRCNNPredictor(
        box_features,
        NUM_CLASSES
    )

    # Replace mask classifier.
    mask_features = model.roi_heads.mask_predictor.conv5_mask.in_channels

    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        mask_features,
        256,
        NUM_CLASSES
    )

    # Keep input resolution at 256 x 256.
    model.transform.min_size = (256,)
    model.transform.max_size = 256

    return model


if __name__ == "__main__":
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = build_model(pretrained=True).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("Mask R-CNN model created successfully.")
    print("Device:", device)
    print("Total parameters:", f"{total_params:,}")
    print("Trainable parameters:", f"{trainable_params:,}")
    print("Classes: Background (0), Pet (1)")
    print("Input size: 256 x 256")
