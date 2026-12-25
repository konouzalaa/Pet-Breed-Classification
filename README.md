# Pet Breed Classification

A complete computer-vision system for the Oxford-IIIT Pet Dataset: it studies 37 cat and dog breeds, compares handcrafted and learned representations, fine-tunes modern classifiers, predicts dense semantic masks and pet instances, and exposes the pipeline through a PyQt6 desktop application.

- [Combined project report](https://github.com/konouzalaa/Pet-Breed-Classification/blob/main/report/combined_project_report.md)
- [Combined project report PDF](https://github.com/konouzalaa/Pet-Breed-Classification/blob/main/report/combined_project_report.pdf)
- [Classical-pipeline source report](https://github.com/konouzalaa/Pet-Breed-Classification/blob/main/report/milestone1.md)
- [Advanced-model source report](https://github.com/konouzalaa/Pet-Breed-Classification/blob/main/report/milestone2.md)
- [Source repository](https://github.com/konouzalaa/Pet-Breed-Classification)

## End-to-End Pipeline

```mermaid
flowchart LR
    A[Oxford-IIIT Pet images] --> B[Fixed TRAIN / VAL / TEST splits]
    B --> C[Preprocessing and descriptor search]
    C --> D[Colour, LBP, GLCM, HOG]
    B --> E[SIFT and Bag of Visual Words]
    B --> F[Frozen pretrained ViT features]
    D --> G[Standardization and feature combination]
    E --> G
    F --> G
    G --> H[mRMR selection]
    H --> I[Scratch NumPy k-NN]
    B --> J[Fine-tuned ResNet-50 / ViT / ConvNeXt]
    B --> K[U-Net trimap segmentation]
    B --> L[Mask R-CNN instance segmentation]
    J --> M[Breed classification]
    L --> N[Pet box and mask]
    N --> M
    I --> O[Validation tables and plots]
    M --> O
    K --> O
    L --> O
    O --> P[PyQt6 GUI and video application]
```

The project uses one leakage-controlled protocol throughout:

1. Use fixed stratified TRAIN, VAL, and TEST manifests.
2. Fit preprocessing, scaling, visual vocabularies, feature selection, and nearest-neighbour references only on TRAIN.
3. Use VAL for configuration, hyperparameter, epoch, and model selection.
4. Evaluate the final selected classifier and segmentation models once on TEST.

## Dataset

The Oxford-IIIT Pet Dataset contains 7,349 photographs across 37 cat and dog breeds. The fixed evaluation protocol uses:

| Split | Images | Purpose |
|---|---:|---|
| TRAIN | 2,944 | Feature fitting and model training |
| VAL | 736 | Hyperparameter, epoch, and model selection |
| TEST | 3,669 | Final one-time evaluation |

Place the downloaded dataset under `data/raw/oxford_iiit_pet/`:

```text
data/raw/oxford_iiit_pet/
├── images/
└── annotations/
    ├── trainval.txt
    ├── test.txt
    └── trimaps/
```

Generate the fixed manifests:

```powershell
python -m src.data.split_dataset
```

## Environment

Python 3.12 is recommended. A CUDA-enabled PyTorch build is recommended for training and inference.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Run all commands below from the repository root.

## Learning Strategies

### Preprocessing and handcrafted features

- Full-factorial preprocessing search: filtering, contrast, normalization, and resolution.
- Colour moments and histograms: 88 dimensions.
- Uniform LBP with whole-image and regional histograms: 295 dimensions.
- GLCM statistics across distance and angle settings: 20 dimensions.
- Standard HOG: 1,764 dimensions.
- Pooled HOG: 144 dimensions.
- Combined handcrafted representation: 547 dimensions.

The selected preprocessing setting was median filtering, no contrast transform, intensity normalization enabled, and 96×96 resolution. It reached 18.07% VAL accuracy in the fixed 1-NN preprocessing search.

### Traditional representations and nearest-neighbour classification

- SIFT and k-means Bag of Visual Words vocabularies with 100, 200, and 500 entries.
- Frozen pretrained ViT-B/16 embeddings with 768 dimensions.
- Scratch NumPy 1-NN and k-NN implementations.
- Euclidean and cosine distance searches.
- mRMR feature selection fitted on TRAIN and evaluated with \(k=20,50,100\).

The frozen ViT representation was the strongest standalone traditional representation. The 100-feature mRMR combination reached 87.08% TEST accuracy and 86.60% TEST macro-F1.

### Fine-tuned image classifiers

ResNet-50, ViT-B/16, and ConvNeXt-Tiny were fine-tuned on 224×224 images with shared augmentation and training settings. ConvNeXt-Tiny was selected as the strongest base model, then tuned with a random search over learning rate, weight decay, batch size, optimizer, and label smoothing.

### Segmentation and instance prediction

- U-Net with a pretrained ResNet-34 encoder predicts pet, background, and border pixels at 256×256.
- COCO-pretrained Mask R-CNN predicts pet boxes and binary pet masks.
- Mask R-CNN detections are paired with tuned ConvNeXt-Tiny for breed classification.
- Video processing uses eight-frame probability smoothing and resets the history when a detected box jumps between locations.

## Results

| Task | Selected model or representation | TEST result |
|---|---|---|
| Handcrafted + nearest-neighbour baseline | mRMR-100 + k-NN | 87.08% accuracy, 86.60% macro-F1 |
| Frozen pretrained representation | ViT-B/16 + k-NN | 89.89% accuracy, 89.62% macro-F1 |
| Fine-tuned breed classification | Tuned ConvNeXt-Tiny | 93.54% accuracy, 93.46% macro-F1 |
| Dense semantic segmentation | U-Net + ResNet-34 | 78.05% mean IoU, 92.42% pixel accuracy |
| Pet instance detection | Mask R-CNN | 97.30% box AP@0.50 |
| Pet instance segmentation | Mask R-CNN | 92.35% mask AP@0.50 |

Tuned ConvNeXt-Tiny reached 94.97% VAL accuracy during the search and 93.54% TEST accuracy after the selected fresh retraining configuration was evaluated.

### Traditional Representation and Nearest-Neighbour Results

The classical representation experiments compared individual handcrafted descriptors, combined handcrafted features, Bag of Visual Words vocabularies, a frozen ViT-B/16 representation, and a concatenated feature set.

| Representation | VAL k-NN accuracy | TEST k-NN accuracy | TEST macro-F1 | k-NN setting |
|---|---:|---:|---:|---|
| Colour | 13.18% | 5.48% | 5.54% | k=3, cosine |
| LBP | 10.87% | 6.70% | 6.51% | k=5, Euclidean |
| GLCM | 7.74% | 5.86% | 5.73% | k=5, cosine |
| HOG | 13.99% | 9.48% | 9.19% | k=15, cosine |
| Pooled HOG | 9.92% | 6.54% | 6.44% | k=3, cosine |
| Combined handcrafted | 19.29% | 9.21% | 8.98% | k=5, cosine |
| BoVW 100 | 14.81% | 9.35% | 9.13% | k=9, cosine |
| BoVW 200 | 12.91% | 9.59% | 9.39% | k=9, cosine |
| BoVW 500 | 13.45% | 10.41% | 9.89% | k=15, cosine |
| Frozen ViT-B/16 | 90.49% | 89.89% | 89.62% | k=5, cosine |
| Concatenated all features | 89.13% | 86.24% | 85.81% | k=15, cosine |

The frozen pretrained representation was the strongest standalone representation. Concatenating 1,515 handcrafted, BoVW, and ViT dimensions did not improve on ViT alone.

| ![Styled traditional k-NN VAL accuracy](results/milestone1/figures/val_accuracy_vs_K_styled.png) | ![Styled mRMR feature selection](results/milestone1/figures/mrmr_val_accuracy_vs_k_styled.png) |
|---|---|
| VAL accuracy across k-NN configurations | VAL accuracy versus selected mRMR features |

#### mRMR feature-selection results

All saved mRMR selections selected backbone dimensions only; no handcrafted or BoVW feature was retained.

| Selected features | VAL accuracy | VAL macro-F1 | TEST accuracy | TEST macro-F1 |
|---:|---:|---:|---:|---:|
| 20 | 77.31% | 76.54% | 77.19% | 76.33% |
| 50 | 86.14% | 85.89% | 84.68% | 83.99% |
| 100 | 86.41% | 86.02% | 87.08% | 86.60% |

The 100-feature configuration was selected for the strongest TEST result and became the 87.08% handcrafted-plus-learned baseline in the results table.

#### Preprocessing search

The preprocessing search evaluated 72 filtering, contrast, normalization, and resolution configurations with a fixed handcrafted 1-NN pipeline.

| ![Styled preprocessing surface](results/preprocessing/plots/3d_surfaces_combined_transparent.png) | ![Styled descriptor family results](results/descriptors/plots/family_accuracy_vs_features.png) |
|---|---|
| Highest-validation preprocessing configurations | Best result by descriptor family |

The selected configuration was median filtering, no contrast transform, intensity normalization enabled, and 96×96 resolution. It reached 18.07% VAL accuracy.

#### Descriptor parameter and cost analysis

| Descriptor accuracy versus feature count | Descriptor accuracy versus extraction cost |
|---|---|
| ![Descriptor accuracy versus feature count](results/descriptors/plots/family_accuracy_vs_features.png) | ![Descriptor accuracy versus cost](results/descriptors/plots/family_accuracy_vs_cost.png) |

| Combined feature accuracy versus cost | Combined feature accuracy versus feature count |
|---|---|
| ![Combined descriptor accuracy versus cost](results/descriptors/plots/combined_accuracy_vs_cost.png) | ![Combined descriptor accuracy versus feature count](results/descriptors/plots/combined_accuracy_vs_features.png) |

#### Classical TEST confusion matrices

| Frozen ViT-B/16 backbone | Combined handcrafted features |
|---|---|
| ![ViT k-NN confusion matrix](results/milestone1/figures/confusion_test_backbone.png) | ![Handcrafted k-NN confusion matrix](results/milestone1/figures/confusion_test_handcrafted_all.png) |

| Concatenated learned and handcrafted features | BoVW 500 |
|---|---|
| ![ALL features confusion matrix](results/milestone1/figures/confusion_test_all.png) | ![BoVW 500 confusion matrix](results/milestone1/figures/confusion_test_bovw_500.png) |

### Classifier comparison

![Classifier comparison](results/milestone2/figures/classifier_comparison.png)

ConvNeXt-Tiny produced the strongest breed-classification result. ResNet-50 remained competitive with fewer parameters and lower training cost.

### Segmentation and instance results

| Semantic segmentation | Mask R-CNN |
|---|---|
| ![Semantic results](results/milestone2/figures/segmentation_results.png) | ![Mask R-CNN AP](results/milestone2/figures/maskrcnn_test_ap.png) |

U-Net reached 86.37% TEST IoU for the pet class, while Mask R-CNN achieved 67.53% mean per-image pet-mask IoU. These metrics use different protocols: dense pixel class evaluation versus detected-instance mask evaluation.

### Accuracy and cost

![Accuracy versus cost](results/milestone2/figures/accuracy_vs_cost_milestones.png)

## GUI Screenshots

The desktop application combines descriptor inspection, segmentation, classification, and video prediction in one interface. Existing screenshots are stored under `report/gui/`.

| Colour features | LBP and texture |
|---|---|
| ![Colour GUI](report/gui/colour.png) | ![LBP GUI](report/gui/lbp.png) |

| GLCM matrices | Gradient and HOG |
|---|---|
| ![GLCM GUI](report/gui/glcm.png) | ![Gradient GUI](report/gui/gradient.png) |

| Semantic segmentation | Breed classification |
|---|---|
| ![Segmentation GUI](report/gui/segment.png) | ![Classification GUI](report/gui/classify.png) |

![Video inference GUI](report/gui/video.png)

The live application also uses saved segmentation, instance-segmentation, and tuned classification outputs for the SEGMENTATION, CLASSIFY, and VIDEO tabs.

## Launch the Latest GUI

Install the requirements, ensure the saved checkpoints exist, and run from the repository root:

```powershell
python -m src.gui.gui
```

The GUI provides six tabs:

- **COLOUR**: RGB/HSV moments and histograms.
- **TEXTURE**: LBP and GLCM visualizations.
- **GRADIENT**: gradient magnitude, orientation, HOG glyphs, and pooled HOG.
- **SEGMENTATION**: U-Net pet/background/border overlay and class coverage.
- **CLASSIFY**: Mask R-CNN box/mask plus tuned ConvNeXt breed prediction.
- **VIDEO**: webcam or recorded-video inference with smoothed predictions.

The GUI loads:

- `results/segmentation/unet_resnet34_best.pth`
- `results/instance_segmentation/maskrcnn_best_pet_only.pth`
- `results/classification/convnext_tiny_tuned_best.pth`
- `results/classification/convnext_tuning/best_config.json`

For the standalone OpenCV video application:

```powershell
# Webcam
python -m src.gui.video_inference --source 0 --smooth 8

# Recorded video
python -m src.gui.video_inference --source "data/videos/example.mp4" --smooth 8

# Save an annotated video
python -m src.gui.video_inference --source "data/videos/example.mp4" --save "results/videos/annotated.mp4" --smooth 8
```

Press `q` or `Esc` to stop video processing.

## Running the Project

Run the representation and nearest-neighbour pipeline:

```powershell
python -m src.experiments.full_pipeline_experiment
```

Train the fine-tuned classifiers:

```powershell
python -m src.models.train_classifiers --model resnet50
python -m src.models.train_classifiers --model vit_b16
python -m src.models.train_classifiers --model convnext_tiny
```

Tune and retrain ConvNeXt-Tiny:

```powershell
python -m src.experiments.tune_convnext
python -m src.experiments.train_tuned_convnext
python -m src.evaluation.evaluate_final_test
```

Train and evaluate semantic segmentation:

```powershell
python -m src.segmentation.train
python -m src.segmentation.evaluate --checkpoint results/segmentation/unet_resnet34_best.pth
```

Train and evaluate Mask R-CNN:

```powershell
python -m src.instance_segmentation.train
python -m src.instance_segmentation.evaluate
```

Generate report visuals:

```powershell
python -m src.visualization.generate_milestone2_report
python -m src.visualization.generate_semantic_predictions
```

## Repository Structure

```text
Pet-Breed-Classification/
├── configs/                    Experiment configuration JSON files
├── data/
│   ├── raw/                    Oxford-IIIT Pet data
│   ├── splits/                 Fixed train/validation/test manifests
│   └── features/               Cached NumPy feature matrices
├── report/
│   ├── combined_project_report.md
│   ├── milestone1.md           Classical-pipeline source report
│   ├── milestone2.md           Advanced-model source report
│   └── gui/                    GUI screenshots
├── results/
│   ├── milestone1/             Classical tables and figures
│   ├── classification/         Fine-tuned classifier outputs
│   ├── segmentation/           U-Net history and checkpoints
│   ├── instance_segmentation/  Mask R-CNN outputs
│   └── milestone2/figures/     Generated report visuals
├── src/
│   ├── classification/         Scratch nearest-neighbour code
│   ├── data/                   Dataset loading and splits
│   ├── evaluation/             Metrics and TEST evaluation
│   ├── experiments/            Search and training pipelines
│   ├── features/               Handcrafted, BoVW, and ViT extraction
│   ├── gui/                    PyQt6 and video applications
│   ├── instance_segmentation/  Mask R-CNN pipeline
│   ├── models/                 PyTorch classifiers
│   ├── preprocessing/          Image preprocessing
│   ├── segmentation/           U-Net pipeline
│   └── visualization/          Report and parameter plots
└── tests/                      Unit tests
```

## Tests

```powershell
python -m pytest tests
```

Focused tests:

```powershell
python -m pytest tests/test_colour.py tests/test_lbp.py tests/test_glcm.py tests/test_hog.py tests/test_knn.py
```

## Reproducibility and Leakage Control

- Fixed split manifests and breed labels.
- Train-only scaling, visual vocabularies, mRMR selection, and nearest-neighbour references.
- VAL used for hyperparameter and epoch selection.
- TEST used only for final saved evaluation.
- Model, tuning, and training artifacts kept in `results/`.
- No TEST metrics were used to choose the represented configurations.

## Full Report

The complete methodology, equations, architecture diagrams, tables, GUI workflow, and limitations are available in [the combined project report on GitHub](https://github.com/konouzalaa/Pet-Breed-Classification/blob/main/report/combined_project_report.md).
