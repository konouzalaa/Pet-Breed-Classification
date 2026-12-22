# Pet-Breed-Classification

A complete computer-vision project for breed classification and pet segmentation on the Oxford-IIIT Pet Dataset.

The project has two milestones:

- **Milestone 1:** handcrafted descriptors, pretrained ViT features, Bag of Visual Words, mRMR feature selection, and NumPy nearest-neighbour classification.
- **Milestone 2:** fine-tuned PyTorch classifiers, U-Net semantic segmentation, Mask R-CNN instance segmentation, and a PyQt6 desktop/video application.

The complete report is available at [`report/milestone2.md`](report/milestone2.md). The report contains the Milestone 1 summary, dataset protocol, architecture diagrams, equations, M2 tables, metrics, discussions, and GUI documentation.

---

## Highlights

- 37 cat and dog breeds
- Fixed 2,944 / 736 / 3,669 TRAIN / VAL / TEST split
- Scratch NumPy 1-NN and K-NN implementations
- Colour, LBP, GLCM, HOG, pooled HOG, ViT, and BoVW feature representations
- mRMR selection on concatenated features
- ResNet-50, ViT-B/16, and ConvNeXt-Tiny fine-tuning
- ResNet-34 U-Net semantic segmentation
- COCO-pretrained Mask R-CNN instance segmentation
- PyQt6 GUI for descriptors, segmentation, classification, and video inference

---

## Best Saved Results

| Task | Model | Main TEST result |
|---|---|---|
| Handcrafted and nearest-neighbour baseline | mRMR-100 + K-NN | 87.08% accuracy, 86.60% macro-F1 |
| Frozen ViT representation | ViT-B/16 + K-NN | 89.89% accuracy, 89.62% macro-F1 |
| Advanced breed classification | Tuned ConvNeXt-Tiny | 93.54% accuracy, 93.46% macro-F1 |
| Semantic segmentation | U-Net + ResNet-34 | 78.05% mean IoU, 92.42% pixel accuracy |
| Instance detection | Mask R-CNN | 97.30% box AP@0.50 |
| Instance segmentation | Mask R-CNN | 92.35% mask AP@0.50 |

The tuned ConvNeXt validation result was 94.97% accuracy. The unmodified TEST set was evaluated once after configuration selection.

---

## Results at a Glance

### Advanced classifier comparison

<img src="results/milestone2/figures/classifier_comparison.png" width="700">

ConvNeXt-Tiny achieved the strongest fine-tuned TEST result at **93.54% accuracy**. ResNet-50 remained competitive while using fewer parameters and less training time.

### Semantic and instance segmentation

<table>
  <tr>
    <td><img src="results/milestone2/figures/segmentation_results.png" width="430"></td>
    <td><img src="results/milestone2/figures/maskrcnn_test_ap.png" width="430"></td>
  </tr>
</table>

The U-Net achieved **78.05% TEST mean IoU** and **92.42% pixel accuracy**. Mask R-CNN achieved **97.30% box AP@0.50** and **92.35% mask AP@0.50**.

### Accuracy versus cost

<img src="results/milestone2/figures/accuracy_vs_cost_milestones.png" width="700">

This summarizes the Milestone 1 K-NN and Milestone 2 classifier results by VAL accuracy and inference cost.

---

## Repository Structure

```text
Pet-Breed-Classification/
├── configs/                    Experiment configuration JSON files
├── data/
│   ├── raw/                    Oxford-IIIT Pet images and annotations
│   ├── splits/                 train.txt, val.txt, test.txt
│   └── features/               Cached NumPy feature matrices and dictionaries
├── report/
│   ├── milestone1.md           Milestone 1 report
│   └── milestone2.md           Combined project/Milestone 2 report
├── results/
│   ├── milestone1/             M1 tables and figures
│   ├── classification/         M2 classifier histories and checkpoints
│   ├── segmentation/           U-Net history, checkpoints, and metrics
│   ├── instance_segmentation/  Mask R-CNN results and predictions
│   └── milestone2/figures/     Generated report visuals
├── src/
│   ├── classification/         Scratch 1-NN/K-NN and feature-selection code
│   ├── data/                   Dataset loading and split generation
│   ├── evaluation/             Metrics, confusion matrices, timing
│   ├── experiments/            M1 pipeline and ConvNeXt tuning/training
│   ├── features/               Handcrafted, SIFT/BoVW, and ViT extraction
│   ├── gui/                    PyQt6 and video demonstration applications
│   ├── instance_segmentation/  Mask R-CNN dataset, training, and evaluation
│   ├── models/                 PyTorch classifier builders and training
│   ├── preprocessing/          Filters, contrast, normalization, resizing
│   ├── segmentation/           U-Net model, training, and evaluation
│   └── visualization/          Report and parameter visual generators
└── tests/                      Unit tests
```

---

## Dataset Setup

Download the Oxford-IIIT Pet Dataset, including images and annotations, and place it under:

```text
data/raw/oxford_iiit_pet/
├── images/
└── annotations/
    ├── trainval.txt
    ├── test.txt
    └── trimaps/
```

Generate the fixed TRAIN/VAL/TEST manifests:

```powershell
python -m src.data.split_dataset
```

This creates:

- `data/splits/train.txt`
- `data/splits/val.txt`
- `data/splits/test.txt`

The split uses a fixed random state and stratifies by breed.

---

## Environment Setup

The project was developed with Python 3.12 on Windows. A CUDA-enabled PyTorch build is recommended for model training.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell script activation is blocked:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

For a CPU-only environment, install a compatible CPU PyTorch build instead of the CUDA build. GPU use is selected automatically by the scripts when `torch.cuda.is_available()` is true.

---

## How to Run

Run commands from the repository root.

### 1. Run Milestone 1

Generate or verify split manifests:

```powershell
python -m src.data.split_dataset
```

Run the unified Milestone 1 feature and K-NN pipeline:

```powershell
python -m src.experiments.full_pipeline_experiment
```

The pipeline expects cached feature matrices in `data/features/` and writes results and tables to `results/milestone1/`.

Run individual/resume-oriented M1 experiments if needed:

```powershell
python -m src.experiments.preprocessing_experiment
python -m src.experiments.descriptor_experiment
python -m src.experiments.profile_pipeline
```

Generate Milestone 1 parameter visuals:

```powershell
python -m src.visualization.plot_preprocessing_parameters
python -m src.visualization.plot_descriptor_parameters
```

### 2. Train the three advanced classifiers

Train ResNet-50:

```powershell
python -m src.models.train_classifiers --model resnet50
```

Train ViT-B/16:

```powershell
python -m src.models.train_classifiers --model vit_b16
```

Train ConvNeXt-Tiny:

```powershell
python -m src.models.train_classifiers --model convnext_tiny
```

All three base runs use the shared augmentation, cross-entropy loss, AdamW configuration, epoch budget, batch size, and validation-loss early stopping implemented in `src/models/train_classifiers.py`.

Histories and checkpoints are saved under `results/classification/`.

### 3. Tune and retrain ConvNeXt-Tiny

Run the random hyperparameter search:

```powershell
python -m src.experiments.tune_convnext
```

This writes trial configurations and histories to:

```text
results/classification/convnext_tuning/
```

Train ConvNeXt-Tiny again using the selected configuration:

```powershell
python -m src.experiments.train_tuned_convnext
```

Evaluate the tuned checkpoint once on TEST:

```powershell
python -m src.evaluation.evaluate_final_test
```

This creates:

- `results/classification/convnext_tuned_test_results.csv`
- `results/classification/convnext_tuned_test_confusion_matrix.csv`

### 4. Train semantic segmentation

Train U-Net with a pretrained ResNet-34 encoder:

```powershell
python -m src.segmentation.train
```

The default configuration uses 256×256 images and masks, nearest-neighbour mask resizing, pixel-wise cross-entropy, batch size 8, learning rate `1e-4`, and up to 10 epochs.

Evaluate VAL and TEST:

```powershell
python -m src.segmentation.evaluate --checkpoint results/segmentation/unet_resnet34_best.pth
```

Outputs are stored in `results/segmentation/evaluation/`.

Generate semantic predictions:

```powershell
python -m src.segmentation.predict --image "data/raw/oxford_iiit_pet/images/example.jpg" --checkpoint results/segmentation/unet_resnet34_best.pth
```

### 5. Train and evaluate Mask R-CNN

Train the COCO-pretrained pet-only Mask R-CNN:

```powershell
python -m src.instance_segmentation.train
```

Evaluate the saved TEST checkpoint:

```powershell
python -m src.instance_segmentation.evaluate
```

Outputs include box/mask AP metrics, per-image pet IoU, and compressed predicted masks in `results/instance_segmentation/`.

Generate a single-image instance-segmentation visualization:

```powershell
python -m src.instance_segmentation.predict --image "data/raw/oxford_iiit_pet/images/example.jpg"
```

### 6. Launch the desktop GUI

```powershell
python -m src.gui.gui
```

The GUI contains:

- **COLOUR:** RGB/HSV feature tables and histograms
- **TEXTURE:** LBP and GLCM visualizations
- **GRADIENT:** gradient magnitude, orientation, HOG, and pooled HOG
- **SEGMENTATION:** U-Net pet/background/border prediction
- **CLASSIFY:** Mask R-CNN detection plus ConvNeXt breed classification
- **VIDEO:** live or recorded-video Mask R-CNN and ConvNeXt inference

The GUI loads checkpoints from `results/segmentation/`, `results/instance_segmentation/`, and `results/classification/`.

### 7. Run live or recorded video inference

Webcam:

```powershell
python -m src.gui.video_inference --source 0 --smooth 8
```

Recorded video:

```powershell
python -m src.gui.video_inference --source "data/videos/example.mp4" --smooth 8
```

Save an annotated video:

```powershell
python -m src.gui.video_inference --source "data/videos/example.mp4" --save "results/videos/annotated.mp4" --smooth 8
```

Press `q` or `Esc` to stop the application.

### 8. Generate report visuals

Generate all Milestone 2 figures, including normalized confusion matrices, training curves, tuning plots, segmentation examples, and cost plots:

```powershell
python -m src.visualization.generate_milestone2_report
python -m src.visualization.generate_semantic_predictions
```

Visuals are written to `results/milestone2/figures/`.

---

## Tests

Run the complete test suite:

```powershell
python -m pytest tests
```

Run a smaller targeted check:

```powershell
python -m pytest tests/test_colour.py tests/test_lbp.py tests/test_glcm.py tests/test_hog.py tests/test_knn.py
```

---

## Method Summary

### Milestone 1

The M1 pipeline implements:

- mean, Gaussian, median, histogram-equalization, contrast-stretching, and normalization preprocessing
- 88-dimensional colour features
- 295-dimensional uniform LBP features
- 20-dimensional GLCM features
- 1,764-dimensional standard HOG or 144-dimensional pooled HOG features
- 768-dimensional frozen ViT-B/16 features
- BoVW vocabularies of sizes 100, 200, and 500
- mRMR feature selection with \(k=20,50,100\)
- NumPy 1-NN and K-NN at \(k=3,5,9,15\)
- Euclidean and cosine distance search on VAL

### Milestone 2

The M2 pipeline implements:

- 224×224 fine-tuning of three pretrained breed classifiers
- at most 17 saved ConvNeXt hyperparameter trials
- 256×256 U-Net trimap segmentation
- pet-only 256×256 Mask R-CNN targets
- box and mask AP evaluation
- semantic/instance pet-IoU comparison
- desktop and live-video prediction

---

## Important Paths

| Artifact | Path |
|---|---|
| Split manifests | `data/splits/` |
| Milestone 1 feature matrices | `data/features/` |
| Milestone 1 results | `results/milestone1/` |
| Base and tuned classifiers | `results/classification/` |
| ConvNeXt tuning | `results/classification/convnext_tuning/` |
| U-Net results | `results/segmentation/` |
| Mask R-CNN results | `results/instance_segmentation/` |
| M2 report visuals | `results/milestone2/figures/` |
| Combined project report | `report/milestone2.md` |

---

## Reproducibility and Leakage Control

- TRAIN-only preprocessing and feature fitting
- TRAIN-only standardization, visual vocabulary, mRMR, and nearest-neighbour references
- Fixed split manifests
- TEST used only for final evaluation
- Random-search and training seeds where recorded
- Separate VAL hyperparameter/epoch selection and TEST evaluation
- No tuning decisions based on TEST metrics

---

## Citation

Dataset:

```text
Parkhi, V., Vedaldi, A., Zisserman, A., and Jawahar, C. V.,
"Cats and Dogs," IEEE Conference on Computer Vision and Pattern Recognition, 2012.
```
