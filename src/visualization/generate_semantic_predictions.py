from pathlib import Path

import torch
import matplotlib.pyplot as plt
from PIL import Image

from src.segmentation.model import build_segmentation_model
from src.segmentation.dataset import PetSegmentationDataset


ROOT = Path(__file__).resolve().parents[2]
SEG_DIR = ROOT / "results" / "segmentation"
OUT_DIR = ROOT / "results" / "milestone2" / "figures"


def main():
    checkpoint = SEG_DIR / "unet_resnet34_best.pth"
    if not checkpoint.exists():
        print(f"Checkpoint not found: {checkpoint}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_segmentation_model(num_classes=3, pretrained=False).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    dataset = PetSegmentationDataset("test")
    indices = [0, 1, 2, 3]
    fig, axes = plt.subplots(len(indices), 3, figsize=(14, 4 * len(indices)))

    for row, index in enumerate(indices):
        image, gt = dataset[index]
        name = dataset.samples[index][0].stem
        original = Image.open(
            ROOT / "data/raw/oxford_iiit_pet/images" / f"{name}.jpg"
        ).convert("RGB")

        with torch.no_grad():
            pred = model(image.unsqueeze(0).to(device)).argmax(1)[0].cpu().numpy()

        gt_visual = (gt.numpy() * 85).astype("uint8")
        pred_visual = (pred * 85).astype("uint8")

        axes[row, 0].imshow(original)
        axes[row, 0].set_title("Original")
        axes[row, 1].imshow(gt_visual, cmap="gray", vmin=0, vmax=255)
        axes[row, 1].set_title("Ground Truth Trimap")
        axes[row, 2].imshow(pred_visual, cmap="gray", vmin=0, vmax=255)
        axes[row, 2].set_title("U-Net Prediction")

        for ax in axes[row]:
            ax.axis("off")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.suptitle(
        "Semantic Segmentation: Ground Truth vs. Predictions",
        fontsize=16,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(
        OUT_DIR / "segmentation_predictions.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)
    print(OUT_DIR / "segmentation_predictions.png")


if __name__ == "__main__":
    main()
