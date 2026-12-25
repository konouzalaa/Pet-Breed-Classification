# Pet Breed Classification — Project Report

##### Prepared by:

- **Konouz Alaa Fekry** — `23P0189`
- **Youssef Mohamed Ahmed Awad** — `23P0245`
- **Omar Ali** - `23P0156`
- **Yehia Mohamed Talaat** - `23P0197`
- **Fadi Adel Albert** - `23P0198`

**GitHub repository:** [konouzalaa/Pet-Breed-Classification](https://github.com/konouzalaa/Pet-Breed-Classification)

---

## Executive Summary

This project applies classical and deep computer-vision methods to the Oxford-IIIT Pet Dataset. It combines a leakage-free feature and k-nearest-neighbour pipeline with fine-tuned neural classifiers, semantic trimap segmentation, instance segmentation, and a graphical/video demonstration interface.

The 37 breed classes were evaluated using fixed TRAIN, VAL, and TEST splits containing **2,944**, **736**, and **3,669** images respectively. The frozen ViT-B/16 backbone was the strongest standalone classical representation, reaching **90.49% VAL accuracy** and **89.89% TEST accuracy** with k-NN. The tuned ConvNeXt-Tiny classifier produced the best breed-classification result: **93.54% TEST accuracy** and **93.46% macro-F1**.

The U-Net ResNet-34 semantic model achieved **0.7805 TEST mean IoU** and **92.42% TEST pixel accuracy**. Mask R-CNN reached **0.9730 box AP@0.50**, **0.5866 box AP@0.50:0.95**, **0.9235 mask AP@0.50**, and **0.3320 mask AP@0.50:0.95**. The semantic pet class achieved **0.8637 TEST IoU**, compared with **0.6753 mean per-image pet-mask IoU** for Mask R-CNN instance masks.

**Main findings**

- ImageNet-pretrained visual representations substantially outperform handcrafted and BoVW representations.
- ConvNeXt-Tiny provides the best fine-tuned breed accuracy while remaining smaller and faster than ViT-B/16.
- Semantic segmentation is stronger than per-image instance pet-mask IoU when the requirement is dense pet/background/border classification.
- Mask R-CNN is more complex but supplies detections, bounding boxes, and instance masks instead of only a pixel class map.
- The GUI integration makes the complete pipeline observable, allowing descriptor inspection, semantic segmentation, breed classification, and video inference.

---

## 1. Dataset and Data Protocol

Oxford-IIIT Pet contains 7,349 photographs across 37 cat and dog breeds. The source repository stores RGB images and breed annotations under `data/raw/oxford_iiit_pet/`, with trimap masks in `annotations/trimaps/`.

| Split | Images | Purpose |
|---|---:|---|
| TRAIN | 2,944 | Fit preprocessing, feature vocabularies, scaling, feature selection, classifier weights, and model parameters |
| VAL | 736 | Hyperparameter selection, epoch selection, early stopping, and model comparison |
| TEST | 3,669 | Final one-time evaluation only |

The split manifests are stored in `data/splits/` and the split sizes are recorded in `results/milestone1/run_metadata.json`. No TEST result was used to select a model or configuration. The 37 original breed labels were converted to zero-based indices for PyTorch. Train-only fitting is especially important for standardization, SIFT vocabulary construction, mRMR, nearest-neighbour references, pretrained-model fine-tuning, and all validation-based choices.

Each trimap uses:

\[
y(x,y)=
\begin{cases}
0 & \text{pet pixels (original value 1)},\\
1 & \text{background pixels (original value 2)},\\
2 & \text{border pixels (original value 3)}.
\end{cases}
\]

```mermaid
flowchart LR
    A[Oxford-IIIT Pet Images] --> B[Fixed TRAIN / VAL / TEST splits]
    B --> C[Features and k-NN]
    B --> D[224 x 224 Breed Classification]
    B --> E[256 x 256 Trimaps]
    D --> F[ResNet-50 / ViT-B/16 / ConvNeXt-Tiny]
    E --> G[U-Net Semantic Segmentation]
    E --> H[Pet-only Mask R-CNN Targets]
    F --> I[Validation comparison and tuning]
    G --> J[Pixel and IoU metrics]
    H --> K[Box and mask AP]
    I --> L[Desktop and Video GUI]
    J --> L
    K --> L
```

---

## 2. Computer-Vision Background

### 2.1 Convolutional networks

A convolutional layer at spatial location \((i,j)\) computes

\[
Z_{c,i,j}=\sum_{k}\sum_{u,v}W_{c,k,u,v}X_{k,i+u,j+v}+b_c.
\]

Convolutions reuse weights, encode translation-relevant local structure, and progressively build low-level edges into textures and object parts. Pooling or strided convolution reduces spatial resolution and increases receptive field. Residual networks add skip connections:

\[
Z=\mathcal{F}(X)+X.
\]

This allows gradients to bypass difficult intermediate blocks. ResNet-50 is therefore an effective pretrained feature extractor for fine-grained classification.

```mermaid
flowchart LR
    A[RGB 224 x 224] --> B[Stem convolution]
    B --> C[Residual Stage 1]
    C --> D[Residual Stage 2]
    D --> E[Residual Stage 3]
    E --> F[Residual Stage 4]
    F --> G[Global Average Pool]
    G --> H[Linear 37-class head]
```

### 2.2 Vision transformers

A Vision Transformer divides an image into fixed-size patches and projects each patch to an embedding:

\[
z_0=[x_\mathrm{cls};x_1E;x_2E;\ldots;x_NE]+E_\mathrm{pos}.
\]

Self-attention relates every patch token to every other patch:

\[
\mathrm{Attention}(Q,K,V)=
\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V.
\]

Unlike convolutions, which begin with local receptive fields, transformers learn global pairwise relationships. ViT-B/16 uses \(16\times16\) patches, giving \(14\times14=196\) image tokens plus a classification token. The final classification token is passed to the 37-class head.

### 2.3 Modern convolutional architecture

ConvNeXt combines convolutional inductive biases with designs popularized by transformers, including:

- large depthwise convolutions,
- inverted residual-style MLP blocks,
- fewer normalization stages,
- GELU activations,
- global pooling before the classifier.

This makes ConvNeXt an appropriate convolutional alternative to both ResNet and ViT.

### 2.4 Encoder-decoder segmentation

Semantic segmentation outputs one class at every pixel. An encoder-decoder network learns

\[
f_\theta:\mathbb{R}^{3\times256\times256}
\rightarrow
\mathbb{R}^{3\times256\times256}.
\]

The encoder extracts semantic features at multiple resolutions. Decoder blocks restore spatial resolution with skip connections:

\[
D_l=\operatorname{UpSample}(D_{l+1})\oplus E_l.
\]

### 2.5 Instance segmentation

Semantic segmentation does not distinguish separate objects of the same class. Instance segmentation predicts object-specific masks and boxes:

\[
\{(b_i,m_i,s_i,c_i)\}_{i=1}^{N},
\]

where \(b_i\) is a box, \(m_i\) is a binary mask, \(s_i\) is confidence, and \(c_i\) is the class. Mask R-CNN combines region proposal, classification, box regression, and mask prediction.

---

# Classical Feature and Nearest-Neighbour Pipeline

## 3. Preprocessing Search

The preprocessing experiment used a fixed handcrafted-feature branch and a scratch 1-NN classifier while varying:

- filtering: none, mean, Gaussian, median,
- contrast: none, histogram equalization, contrast stretching,
- normalization: off/on,
- resolution: \(64\times64\), \(96\times96\), \(128\times128\).

The full search contained \(4\times3\times2\times3=72\) configurations. The selected configuration was **median filtering**, **no contrast transform**, **intensity normalization enabled**, and **96×96 resolution**, producing **18.07% 1-NN VAL accuracy**.

The 96-pixel resolution provided sufficient spatial detail while keeping feature extraction cost lower than 128-pixel processing. Median filtering is particularly suitable for isolated intensity noise because it replaces each pixel with a neighborhood median rather than averaging it with high and low values.

For a neighborhood \(\mathcal N(p)\):

\[
I_\mathrm{median}(p)=\operatorname{median}_{q\in\mathcal N(p)}I(q).
\]

<img src="../results/preprocessing/plots/top_configurations.png" width="850">

## 4. Handcrafted Descriptors

### 4.1 Colour statistics

The colour vector contains mean, standard deviation, skewness, and excess kurtosis for RGB and HSV channels, plus RGB and hue histograms.

\[
\mu=\frac1N\sum_p I(p),
\qquad
\sigma=\sqrt{\frac1N\sum_p(I(p)-\mu)^2}.
\]

It summarizes global colour composition but does not preserve spatial arrangement.

### 4.2 Local Binary Patterns

Uniform LBP encodes local bright/dark comparisons around a centre pixel:

\[
\mathrm{LBP}_{P,R}(p)=
\sum_{k=0}^{P-1}\mathbf 1[g_k\ge g_c]2^k.
\]

The implemented feature has a whole-image histogram and a \(2\times2\) grid, producing 295 values. LBP captures fur texture and local edge patterns.

### 4.3 Gray-Level Co-occurrence Matrix

The GLCM counts co-occurring quantized gray levels separated by a distance and angle:

\[
P_\theta(i,j)=
\frac{\#\{(p,q):I(p)=i,I(q)=j,(q-p)\parallel\theta\}}
{\#\{\text{valid pairs}\}}.
\]

Contrast, homogeneity, energy, correlation, and entropy capture coarseness and repetitive texture. The four directions use 16 gray levels and distances 1–4 in the GUI implementation.

### 4.4 HOG

HOG computes gradient magnitude and orientation:

\[
m(p)=\sqrt{g_x(p)^2+g_y(p)^2},
\qquad
\theta(p)=\operatorname{atan2}(g_y,g_x)\bmod180^\circ.
\]

The repository compares standard HOG with pooled HOG. Standard HOG retains strong local contour information, while pooled HOG creates a compact spatial summary.

```mermaid
flowchart LR
    I[Image] --> C[Colour Moments and Histograms]
    I --> L[LBP Full + 2 x 2 Grid]
    I --> G[GLCM Angles and Distances]
    I --> H[Gradient Magnitude and Orientation]
    C --> A[547-D Handcrafted Vector]
    L --> A
    G --> A
    H --> A
```

## 5. Pretrained and BoVW Representations

### 5.1 Frozen ViT feature extraction

The classical pipeline used a pretrained ViT-B/16 as a frozen 768-dimensional feature extractor. Images were resized to 224×224, normalized with ImageNet statistics, and passed through the network without training. The classification layer was removed.

| Property | Saved setting |
|---|---|
| Backbone | ViT-B/16 |
| Input | 224×224 RGB |
| Feature dimension | 768 |
| Training | None; frozen pretrained weights |
| Extraction use | Cached `.npy` feature matrix |

### 5.2 Bag of Visual Words

SIFT descriptors were sampled from TRAIN images and clustered into visual vocabularies. The histogram for image \(i\) is

\[
h_i(w)=\frac1{|\mathcal D_i|}\sum_{d\in\mathcal D_i}\mathbf 1[\mathrm{NN}(d)=w],
\]

then L1 normalized. Vocabulary sizes 100, 200, and 500 were evaluated on VAL.

## 6. Feature Selection

The repository used `mrmr-selection` 0.2.6 with relevance `F-statistic (f)`, redundancy `Cramér correlation (c)`, and the mean denominator. mRMR was fitted only on TRAIN and applied to the ALL feature matrix.

mRMR selects

\[
x_j^*=
\arg\max_j
\left[
I(y;x_j)-\frac1{|S|}
\sum_{x_k\in S}I(x_j;x_k)
\right].
\]

| mRMR k | VAL accuracy | VAL macro-F1 | TEST accuracy | TEST macro-F1 | Selection time |
|---:|---:|---:|---:|---:|---:|
| 20 | 77.31% | 76.54% | 77.19% | 76.33% | 9.04 s |
| 50 | 86.14% | 85.89% | 84.68% | 83.99% | 11.63 s |
| 100 | 86.41% | 86.02% | 87.08% | 86.60% | 26.52 s |

The selected values were all from the ViT backbone: 20, 50, or 100 backbone features as \(k\) increased. The chosen \(k=100\) configuration was selected on VAL.

## 7. Nearest-Neighbour Classification

All nearest-neighbour implementations used NumPy. For feature vectors \(x_i,x_j\):

\[
d_2(x_i,x_j)=\sqrt{\sum_p(x_i(p)-x_j(p))^2},
\qquad
d_{\text{cos}}(x_i,x_j)=1-\frac{x_i^\top x_j}{\|x_i\|\|x_j\|}.
\]

For 1-NN, the predicted label is that of the closest training vector. For K-NN, neighbours vote uniformly and ties are broken by the nearest neighbour.

| Representation | VAL accuracy | TEST accuracy | TEST macro-F1 | KNN setting |
|---|---:|---:|---:|---|
| All handcrafted | 19.29% | 9.21% | 8.98% | k=5, cosine |
| BoVW 100 | 14.81% | 9.35% | 9.13% | k=9, cosine |
| BoVW 500 | 13.45% | 10.41% | 9.89% | k=15, cosine |
| Frozen ViT backbone | 90.49% | 89.89% | 89.62% | k=5, cosine |
| All concatenated | 89.13% | 86.24% | 85.81% | k=15, cosine |

The best result in `knn_baseline_val.csv` is the ViT backbone with **91.30% VAL accuracy**, k=15, cosine distance. The stronger VAL configuration differs from the separately chosen final backbone setting because the baseline CSV compares additional rankings. The report therefore distinguishes the baseline comparison table from the feature-set table:

- **Feature-set table:** frozen backbone k=5, cosine, TEST 89.89%.
- **k-NN baseline ranking:** ViT k=15, cosine, VAL 91.30%.

The concatenated ALL representation was not always better than ViT alone, indicating redundancy and scale imbalance between handcrafted, BoVW, and transformer features.

<img src="../results/milestone1/figures/val_accuracy_vs_K.png" width="850">

<img src="../results/milestone1/figures/mrmr_val_accuracy_vs_k.png" width="600">

---

# Fine-Tuned Classifiers and Segmentation

## 8. Shared Classification Protocol

All three fine-tuning runs used:

- 224×224 RGB resizing,
- random horizontal flip and 0.1 colour jitter,
- cross-entropy loss,
- AdamW,
- learning rate \(10^{-4}\),
- weight decay \(10^{-4}\),
- batch size 8,
- five epochs,
- VAL-loss checkpointing,
- patience 2 for early stopping.

For ResNet-50 and ConvNeXt-Tiny the complete model parameters were trainable. ViT-B/16 was also not frozen in the training implementation. The three classifier heads were replaced with 37-output linear heads.

### Table 2.1 — classifier comparison

| Model | VAL accuracy | Macro-F1 | Parameters | Size (MB) | Training (s) | Inference (ms/image) |
|---|---:|---:|---:|---:|---:|---:|
| Frozen-feature k-NN | 91.30% | 91.20% | — | — | — | 1.929 |
| ResNet-50 | 91.85% | 91.87% | 23,583,845 | 90.27 | 311.4 | 2.086 |
| ViT-B/16 | 80.43% | 80.10% | 85,827,109 | 327.46 | 631.6 | 8.169 |
| ConvNeXt-Tiny | 93.07% | 93.05% | 27,848,581 | 106.30 | 531.6 | 2.755 |

<img src="../results/milestone2/figures/classifier_comparison.png" width="850">

<img src="../results/milestone2/figures/classifier_training_curves.png" width="850">

<img src="../results/milestone2/figures/classifier_resource_tradeoffs.png" width="850">

<img src="../results/milestone2/figures/accuracy_vs_cost_milestones.png" width="850">

### Architecture comparison

#### ResNet-50

```mermaid
flowchart LR
    I[224 x 224 RGB] --> S[Stem 7x7 convolution]
    S --> P[Max pooling]
    P --> B1[Stage 1: bottleneck blocks]
    B1 --> B2[Stage 2]
    B2 --> B3[Stage 3]
    B3 --> B4[Stage 4]
    B4 --> GAP[Global average pooling]
    GAP --> FC[Linear 37 classes]
```

ResNet-50 provides strong spatial locality and skip connections. It is the fastest base classifier in training and only slightly slower than the k-NN image feature pipeline.

#### ViT-B/16

```mermaid
flowchart LR
    I[224 x 224 RGB] --> P[196 patches 16 x 16]
    P --> E[Patch embeddings + position]
    E --> C[CLS token]
    C --> T[12 transformer blocks]
    T --> CLS[CLS representation]
    CLS --> H[Linear 37 classes]
```

ViT-B/16 has the largest parameter count and the slowest inference. It does not match the convolutional models after the short 5-epoch fine-tuning budget.

#### ConvNeXt-Tiny

```mermaid
flowchart LR
    I[224 x 224 RGB] --> S[4 x 4 patch stem]
    S --> C1[ConvNeXt stage 1]
    C1 --> C2[Stage 2]
    C2 --> C3[Stage 3]
    C3 --> C4[Stage 4]
    C4 --> P[Global pooling]
    P --> FC[Linear 37 classes]
```

ConvNeXt-Tiny achieved 93.07% VAL accuracy and became the candidate for random hyperparameter tuning.

### Base classifier confusion matrices

The classifier matrices are row-normalized: each cell is the fraction of true images for that breed assigned to the predicted breed. The color scale therefore ranges from 0% to 100%.

<img src="../results/milestone2/figures/resnet50_val_confusion_matrix.png" width="500">

<img src="../results/milestone2/figures/vit_b16_val_confusion_matrix.png" width="500">

<img src="../results/milestone2/figures/convnext_tiny_val_confusion_matrix.png" width="500">

---

## 9. ConvNeXt-Tiny Hyperparameter Tuning

The best VAL base model was ConvNeXt-Tiny. The random search varied five hyperparameters for 17 completed trials:

- learning rate,
- weight decay,
- batch size,
- optimizer,
- label smoothing.

Search epochs were limited to two per trial. The saved candidate set was selected by best VAL loss and recorded VAL accuracy. The first search criterion in the implementation is validation loss, while the result table is ranked by VAL accuracy.

| Trial | Learning rate | Weight decay | Batch size | Optimizer | Label smoothing | Epoch | VAL accuracy | Time (min) |
|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | 3e-4 | 1e-5 | 8 | SGD | 0.00 | 2 | 89.67% | 2.87 |
| 2 | 3e-5 | 1e-4 | 4 | AdamW | 0.10 | 2 | 94.97% | 3.64 |
| 3 | 3e-5 | 1e-5 | 4 | SGD | 0.00 | 2 | 75.14% | 3.37 |
| 4 | 3e-4 | 1e-4 | 8 | SGD | 0.05 | 2 | 92.53% | 2.45 |
| 5 | 3e-5 | 1e-3 | 8 | SGD | 0.10 | 2 | 32.20% | 2.46 |
| 6 | 3e-5 | 1e-3 | 8 | AdamW | 0.05 | 2 | 94.29% | 3.70 |
| 7 | 3e-5 | 1e-3 | 4 | SGD | 0.05 | 2 | 74.59% | 8.36 |
| 8 | 3e-5 | 1e-4 | 4 | SGD | 0.10 | 2 | 66.30% | 6.15 |
| 9 | 3e-4 | 1e-3 | 8 | AdamW | 0.10 | 1 | 80.30% | 5.07 |
| 10 | 3e-5 | 1e-4 | 4 | AdamW | 0.05 | 2 | 94.29% | 6.72 |
| 11 | 3e-4 | 1e-4 | 4 | AdamW | 0.10 | 2 | 82.47% | 7.42 |
| 12 | 3e-4 | 1e-3 | 4 | SGD | 0.00 | 2 | 93.48% | 6.77 |
| 13 | 1e-4 | 1e-3 | 8 | SGD | 0.00 | 2 | 82.88% | 3.33 |
| 14 | 3e-5 | 1e-5 | 8 | SGD | 0.10 | 2 | 34.38% | 3.24 |
| 15 | 3e-4 | 1e-5 | 4 | SGD | 0.00 | 2 | 89.27% | 3.40 |
| 16 | 1e-4 | 1e-4 | 8 | AdamW | 0.00 | 2 | 91.03% | 4.74 |
| 17 | 3e-5 | 1e-5 | 4 | SGD | 0.05 | 2 | 74.18% | 7.26 |

<img src="../results/milestone2/figures/convnext_tuning_trials.png" width="850">

<img src="../results/milestone2/figures/convnext_tuning_hyperparameters.png" width="850">

The chosen configuration was Trial 2:

| Hyperparameter | Selected value |
|---|---|
| Learning rate | \(3\times10^{-5}\) |
| Weight decay | \(10^{-4}\) |
| Batch size | 4 |
| Optimizer | AdamW |
| Label smoothing | 0.10 |
| Training epochs | 5 for final training |
| VAL accuracy | 94.97% |

The final untuned checkpoint was not loaded during final training. The chosen setting was used to initialize a fresh pretrained ConvNeXt-Tiny model and retrain for up to five epochs with patience 2.

### Tuned TEST result

| TEST accuracy | TEST macro-F1 | TEST precision | TEST recall | TEST loss |
|---:|---:|---:|---:|---:|
| 93.54% | 93.46% | 93.60% | 93.52% | 0.8634 |

<img src="../results/milestone2/figures/tuned_convnext_training_curves.png" width="850">

<img src="../results/milestone2/figures/convnext_tuned_test_confusion_matrix.png" width="850">

---

## 10. Semantic Segmentation

### U-Net architecture

The selected model is a U-Net with a ResNet-34 encoder. It converts a 256×256 RGB image into a 256×256 three-channel class score map.

```mermaid
flowchart LR
    I[RGB 256 x 256] --> E1[Encoder 64]
    E1 --> E2[Encoder 64]
    E2 --> E3[Encoder 128]
    E3 --> E4[Encoder 256]
    E4 --> B[Bottleneck 512]
    B --> D1[Decoder 256]
    E4 -. skip .-> D1
    D1 --> D2[Decoder 128]
    E3 -. skip .-> D2
    D2 --> D3[Decoder 64]
    E2 -. skip .-> D3
    D3 --> D4[Decoder 64]
    E1 -. skip .-> D4
    D4 --> O[3-class pixel logits]
```

Pixel-wise cross-entropy is

\[
\mathcal L_\mathrm{CE}
=-\frac1{HW}\sum_{p=1}^{HW}
\log\frac{\exp(z_{p,y_p})}
{\sum_{c=0}^{2}\exp(z_{p,c})}.
\]

Masks are resized with nearest-neighbour interpolation to preserve class identities. The encoder is pretrained, and the full encoder-decoder is fine-tuned.

### Semantic settings

| Setting | Value |
|---|---|
| Architecture | U-Net + pretrained ResNet-34 encoder |
| Input | 256×256 RGB |
| Mask | 256×256 nearest-neighbour trimap |
| Loss | Pixel-wise cross-entropy |
| Learning rate | \(10^{-4}\) |
| Weight decay | \(10^{-4}\) |
| Batch size | 8 |
| Epoch budget | 10 |
| Early stopping | Patience 3 on VAL loss |

The saved training history records the epoch-by-epoch VAL metrics. No alternative encoder or learning-rate setting is stored for semantic segmentation. Epoch 10 produced the highest saved VAL mean IoU and pixel accuracy in that history.

<img src="../results/milestone2/figures/segmentation_epoch_selection.png" width="850">

### Table 2.2 — semantic segmentation

| Split | Mean IoU | Pet IoU | Background IoU | Border IoU | Pixel accuracy |
|---|---:|---:|---:|---:|---:|
| VAL | 77.46% | 86.54% | 93.22% | 52.60% | 92.52% |
| TEST | 78.05% | 86.37% | 92.97% | 54.82% | 92.42% |

For class \(c\), IoU is

\[
\mathrm{IoU}_c=
\frac{TP_c}{TP_c+FP_c+FN_c}.
\]

Mean IoU averages the pet, background, and border IoUs. The border class is hardest because it is a thin, ambiguous transition region.

<img src="../results/milestone2/figures/segmentation_training_curves.png" width="850">

<img src="../results/milestone2/figures/segmentation_results.png" width="850">

The segmentation matrices are also row-normalized, so each cell shows the fraction of pixels from the true class assigned to the predicted class. Values are shown as both pixel counts and percentages.

<img src="../results/milestone2/figures/segmentation_val_confusion_matrix.png" width="650">

<img src="../results/milestone2/figures/segmentation_test_confusion_matrix.png" width="650">

<img src="../results/milestone2/figures/segmentation_predictions.png" width="950">

---

## 11. Instance Segmentation

### Mask R-CNN architecture

Mask R-CNN extends Faster R-CNN with a parallel mask head.

```mermaid
flowchart LR
    I[RGB 256 x 256] --> Backbone[COCO-pretrained ResNet-50 FPN]
    Backbone --> RPN[Region Proposal Network]
    RPN --> ROI[Region-of-Interest align]
    ROI --> B[Box regression]
    ROI --> C[Pet versus background classification]
    ROI --> M[Binary pet mask head]
    B --> Box[Detected pet boxes]
    C --> Class[Pet detection scores]
    M --> Mask[Pet instance mask]
```

Each instance target is built from the pet trimap pixels. **Border pixels are excluded and are not merged into the instance mask.** This gives one foreground class, pet, plus background. The target box encloses the binary pet mask. The implementation also uses the built-in torchvision multi-task loss consisting of proposal classification, proposal localization, box classification, box regression, and mask loss.

### VAL learning-rate search

| Trial | Learning rate | Selected epoch | VAL mask AP@0.50:0.95 |
|---:|---:|---:|---:|
| 1 | 5e-4 | 5 | 0.7289 |
| 2 | 1e-3 | 3 | 0.7308 |
| 3 | 5e-3 | 4 | 0.6991 |

Learning rate \(10^{-3}\) was selected on VAL because it produced the highest saved mask AP@0.50:0.95.

<img src="../results/milestone2/figures/maskrcnn_tuning.png" width="850">

<img src="../results/milestone2/figures/maskrcnn_training_curves.png" width="850">

### Table 2.3 — instance segmentation TEST

| Metric | AP |
|---|---:|
| Box AP@0.50 | 97.30% |
| Box AP@0.50:0.95 | 58.66% |
| Mask AP@0.50 | 92.35% |
| Mask AP@0.50:0.95 | 33.20% |

Average precision summarizes precision-recall across confidence thresholds. A separate AP is reported for localization boxes and masks. The 0.50 threshold is lenient; AP averaged over 0.50–0.95 penalizes inaccurate boundary localization.

<img src="../results/milestone2/figures/maskrcnn_test_ap.png" width="850">

### Semantic versus instance pet masks

| Model | TEST pet IoU |
|---|---:|
| U-Net semantic pet class | 86.37% pixel-level class IoU |
| Mask R-CNN pet masks | 67.53% mean per-image mask IoU |

These numbers should not be interpreted as identical evaluation protocols. U-Net measures a dense class prediction over every pixel. Mask R-CNN computes IoU only for the highest-confidence detected pet instance on each image and therefore can fail if detection, box, or mask boundaries are wrong.

<img src="../results/milestone2/figures/maskrcnn_pet_iou_distribution.png" width="850">

<img src="../results/milestone2/figures/instance_predictions.png" width="950">

---

## 12. GUI and Video Demonstration

The PyQt6 application is implemented in `src/gui/gui.py` and provides six tabs:

1. **COLOUR** — RGB/HSV moments and histograms.
2. **TEXTURE** — LBP maps/histograms and GLCM matrices/statistics.
3. **GRADIENT** — gradient magnitude, orientation, HOG glyphs, and pooled HOG.
4. **SEGMENTATION** — U-Net trimap prediction and class coverage.
5. **CLASSIFY** — Mask R-CNN detection, pet mask, breed classification, confidence, and cropped preview.
6. **VIDEO** — asynchronous webcam or video-file inference with temporal probability smoothing.

```mermaid
flowchart LR
    A[User selects image or video] --> B[PyQt6 GUI]
    B --> C[Image preprocessing]
    C --> D[Handcrafted descriptor tab]
    C --> E[U-Net semantic segmentation]
    C --> F[Mask R-CNN pet detection]
    F --> G[Mask crop and white background]
    G --> H[Tuned ConvNeXt-Tiny]
    H --> I[Breed and confidence]
    J[Video frame] --> F
    F --> K[Temporal probability average]
    K --> L[Overlay box, mask, and breed]
```

For video, `src/gui/video_inference.py` and the GUI video worker maintain a history of class probabilities:

\[
\bar p_t=\frac1{|H_t|}\sum_{\tau=t-|H_t|+1}^{t}p_\tau.
\]

The history length is eight frames. If the IoU between consecutive boxes is below 0.30, the history is cleared to prevent one animal's temporal probabilities from contaminating another animal or a scene cut.

The GUI also converts the detected pet crop into a white-background crop before classification, approximating the studio-like object isolation used conceptually by the segmentation pipeline.

### GUI model workflow

| Mode | Models used | Output |
|---|---|---|
| Descriptor tabs | Implemented colour/LBP/GLCM/HOG functions | Histograms, matrices, glyphs, feature dimensions |
| Semantic segmentation | U-Net ResNet-34 | Pet/background/border mask and coverage |
| Single-image classification | Mask R-CNN + tuned ConvNeXt-Tiny | Box, mask, breed, confidence |
| Video | Mask R-CNN + tuned ConvNeXt-Tiny | Live mask, box, breed, smoothed confidence |

The GUI image tabs run computation in worker threads so the interface remains responsive while models or descriptors execute.

---

## 13. Protocol, Hardware, and Reproducibility

The classical stage used NumPy/Python for feature extraction and nearest-neighbour classification. The mRMR package was `mrmr-selection` 0.2.6. It recorded no random seed because k-NN and mRMR were deterministic on fixed splits.

The recorded classical-stage environment was:

- Windows 11,
- Intel 20-core-class processor,
- Python 3.12.2,
- fixed split sizes 2,944 / 736 / 3,669.

The GPU used for PyTorch model training and inference is automatically selected from CUDA availability; the environment should record the exact CUDA device model and driver in the final submission PDF.

Reproducibility artifacts:

- split manifests: `data/splits/`,
- feature matrices and feature dictionary: `data/features/`,
- classifier histories and checkpoints: `results/classification/`,
- semantic histories and metrics: `results/segmentation/`,
- instance tuning and evaluation: `results/instance_segmentation/`,
- generated report visuals: `results/milestone2/figures/`,
- report source: `report/milestone2.md`.

---

## 14. Discussion

### What worked

- Fine-tuned ConvNeXt-Tiny improved over the strongest frozen-feature k-NN VAL result by about 1.77 percentage points in the base comparison.
- ResNet-50 was competitive and had lower training time and checkpoint size than ConvNeXt-Tiny.
- The semantic model exceeded 92% pixel accuracy on TEST.
- Mask R-CNN produced strong box AP and mask AP@0.50.
- The GUI combines separate research components into an end-to-end application.

### What did not work as well

- ViT-B/16 did not perform strongly under the short common fine-tuning budget and has substantially more parameters and slower inference.
- The border trimap class is difficult because it contains thin transitions rather than a large coherent region.
- Mask R-CNN per-image pet IoU is lower than dense U-Net pet IoU because instance detection introduces an additional decision stage.
- The classifier tuned TEST result is approximately 1.43 percentage points below the tuned VAL result, demonstrating expected VAL-to-TEST generalization loss.
- Concatenating many hand-crafted and learned features does not automatically improve k-NN classification.

### Accuracy versus cost

ConvNeXt-Tiny has the best VAL and TEST accuracy but costs more to train and infer than ResNet-50. ResNet-50 is the closest model when compute and checkpoint size are priorities. ViT-B/16 is the least favorable model in this short training regime because it requires more memory and has slower inference.

U-Net and Mask R-CNN serve different output requirements:

- choose U-Net for dense per-pixel trimap classification,
- choose Mask R-CNN for individual pet boxes and masks,
- combine both through Mask R-CNN+ConvNeXt for interactive breed detection.

### Limitations

- A 5-epoch common budget may favor CNN inductive biases and disadvantage transformers.
- The random search contained 17 completed trials, which is below the permitted maximum but sufficient for the saved experiment.
- The border class remains ambiguous for both dense segmentation and visual interpretation.
- Instance IoU uses the highest-scoring pet detection and is not a dense per-class IoU.
- The GUI video implementation does not save a formal FPS benchmark or accuracy test for this report.
- The semantic setting table documents one model and epoch run rather than a complete alternative learning-rate/encoder grid.

---

## 15. Result Interpretation by Table

**Table 2.1:** ConvNeXt-Tiny is the strongest VAL classifier and the only tuned classifier. ResNet-50 is competitive and more efficient. ViT-B/16 is not competitive under the shared short fine-tuning setting.

**Table 2.2:** U-Net is accurate on pet and background pixels and substantially less accurate on the border class. TEST mean IoU slightly exceeds VAL mean IoU, although pixel accuracy is nearly unchanged.

**Table 2.3:** Mask R-CNN is strong at IoU 0.50 but its averaged AP@0.50:0.95 is much lower because accurate mask boundaries and localization become more difficult at higher IoU thresholds.

**Table 2.4:** Trial 2 is the only configuration that combines low learning rate, moderate weight decay, batch size 4, AdamW, and 0.10 label smoothing; it produced the highest VAL accuracy. The TEST checkpoint achieved 93.54% accuracy and 93.46% macro-F1.

<img src="../results/milestone2/figures/accuracy_vs_cost_classifiers.png" width="850">



