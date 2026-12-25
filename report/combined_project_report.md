# Pet Breed Classification — Combined Scientific Report

##### Prepared by:

- **Konouz Alaa Fekry** — `23P0189`
- **Youssef Mohamed Ahmed Awad** — `23P0245`
- **Omar Ali** - `23P0156`
- **Yehia Mohamed Talaat** - `23P0197`
- **Fadi Adel Albert** - `23P0198`

**GitHub repository:** [konouzalaa/Pet-Breed-Classification](https://github.com/konouzalaa/Pet-Breed-Classification)

---
## Abstract

This report provides a unified scientific account of a complete computer-vision pipeline for 37-class pet-breed classification on the Oxford-IIIT Pet Dataset. It combines classical image representation learning, fixed-split evaluation, preprocessing search, handcrafted and learned feature comparison, feature selection, nearest-neighbour classification, fine-tuning of pretrained neural networks, semantic trimap segmentation, instance segmentation, and a graphical demonstration interface. The report distinguishes the objectives and metrics of each modelling stage and explains how training-only fitting and validation-based selection prevent information leakage.

The main contributions are: (1) a leakage-controlled comparison of preprocessing, colour, texture, gradient, SIFT/BoVW, and ViT representations; (2) a training-only mRMR selection study for an aggregated feature representation; (3) a comparison of fine-tuned convolutional and transformer architectures; (4) separate dense and instance-oriented segmentation analyses; and (5) an end-to-end interactive implementation that exposes descriptors and predictions.

## Table of Contents

1. Scientific context and shared protocol
2. Classical feature and representation study
3. Fine-tuned classifiers and segmentation
4. GUI and video demonstration
5. Protocol, reproducibility, and limitations

---

## 1. Scientific Context and Shared Protocol


##### Prepared by:

- **Konouz Alaa Fekry** — `23P0189`
- **Youssef Mohamed Ahmed Awad** — `23P0245`
- **Omar Ali** - `23P0156`
- **Yehia Mohamed Talaat** - `23P0197`
- **Fadi Adel Albert** - `23P0198`

**GitHub repository:** [konouzalaa/Pet-Breed-Classification](https://github.com/konouzalaa/Pet-Breed-Classification)

---

### 1.1 Executive Summary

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

### 1.2 Dataset and Data Protocol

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

### 1.3 Computer-Vision Background

#### 1.3.1 Convolutional networks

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

#### 1.3.2 Vision transformers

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

#### 1.3.3 Modern convolutional architecture

ConvNeXt combines convolutional inductive biases with designs popularized by transformers, including:

- large depthwise convolutions,
- inverted residual-style MLP blocks,
- fewer normalization stages,
- GELU activations,
- global pooling before the classifier.

This makes ConvNeXt an appropriate convolutional alternative to both ResNet and ViT.

#### 1.3.4 Encoder-decoder segmentation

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

#### 1.3.5 Instance segmentation

Semantic segmentation does not distinguish separate objects of the same class. Instance segmentation predicts object-specific masks and boxes:

\[
\{(b_i,m_i,s_i,c_i)\}_{i=1}^{N},
\]

where \(b_i\) is a box, \(m_i\) is a binary mask, \(s_i\) is confidence, and \(c_i\) is the class. Mask R-CNN combines region proposal, classification, box regression, and mask prediction.

---

## 2. Classical Feature and Representation Study

### 2.1 Classical Study Scope and Workflow

#### 2.1.1 Project scope

This project studies image classification on the **Oxford-IIIT Pet Dataset** (37 cat and dog breeds). It builds a classical computer-vision pipeline, tunes preprocessing and handcrafted descriptors, and compares them with SIFT-based Bag of Visual Words (BoVW) and pretrained Vision Transformer (ViT) features using k-nearest neighbours (k-NN).

The work progressed from dataset preparation and image processing to feature extraction, interactive descriptor visualization, parameter searches, and one unified classical benchmark.

#### 2.1.2 End-to-End Workflow

```mermaid
flowchart LR
    A[Oxford-IIIT Pet images] --> B[Train / validation / test splits]
    B --> C[Preprocessing search]
    C --> D1[Handcrafted features]
    B --> D2[SIFT descriptors → BoVW]
    B --> D3[Pretrained ViT embeddings]
    D1 --> E[Standardize using training statistics]
    D2 --> E
    D3 --> E
    E --> F[1-NN baseline and k-NN validation grid]
    F --> G[Select BoVW vocabulary and k-NN settings on validation]
    G --> H[Concatenate handcrafted + ViT + selected BoVW]
    H --> I[mRMR feature selection on training data]
    I --> J[Metrics, tables, plots, confusion matrices]
```

#### 2.1.3 Dataset and Splits

The dataset has 37 breed classes. The repository stores split manifests under [`data/splits/`](../data/splits/) and extracted feature matrices under [`data/features/`](../data/features/). The image loader expects images at `data/raw/oxford_iiit_pet/images/`.

| Split | Images | Role |
|---|---:|---|
| Train | 2,944 | Fit feature scaling, vocabulary/feature selection, and neighbour reference set |
| Validation | 736 | Compare configurations and choose hyperparameters |
| Test | 3,669 | Final reported evaluation |

Validation is formed by a stratified split of the dataset’s train/validation annotations; the test split is kept separate. The split-generation script is [`src/data/split_dataset.py`](../src/data/split_dataset.py).

The source images are loaded as RGB arrays after OpenCV decoding. A split manifest pairs each image stem with its breed label; feature arrays preserve this split ordering and store corresponding label arrays for alignment checks. Preprocessing tuning is the handcrafted-feature branch; SIFT/BoVW and ViT are extracted as separate representation pipelines. The stored feature matrices are row-oriented:

\[
X_{\mathrm{split}}\in\mathbb{R}^{N_{\mathrm{split}}\times D},
\qquad
y_{\mathrm{split}}\in\{1,\ldots,37\}^{N_{\mathrm{split}}}.
\]

### 2.2 Image Preprocessing

The preprocessing experiment varies filtering, contrast enhancement, intensity normalization, and resolution. It evaluates a 1-NN classifier on validation data and records accuracy and extraction cost.

The best saved setting is **median filtering**, **no contrast transform**, **intensity normalization enabled**, and **96 × 96** resolution. Its recorded validation accuracy is **18.07%**.

| Setting | Selected value |
|---|---|
| Filter | Median, 3 × 3 |
| Contrast | None |
| Intensity normalization | Enabled |
| Resolution | 96 × 96 |
| Classifier used during this search | 1-NN, Euclidean |

The tested operators have distinct roles: mean and Gaussian filters smooth local variation; median filtering replaces a pixel with the neighborhood median and is less sensitive to isolated extremes; histogram equalization redistributes grayscale intensity levels; contrast stretching maps the observed intensity range over a wider output range; intensity normalization rescales image values before descriptor extraction. Resizing changes the spatial detail and computation burden for every downstream feature.

For a neighborhood \(\mathcal{N}(p)\), the mean and median filters are:

\[
I_{\mathrm{mean}}(p)=\frac{1}{|\mathcal{N}(p)|}
\sum_{q\in\mathcal{N}(p)}I(q),
\qquad
I_{\mathrm{median}}(p)=\operatorname{median}_{q\in\mathcal{N}(p)}I(q).
\]

In the implementation, filtering uses a 3 × 3 kernel and zero padding. The preprocessing sweep holds the feature-extraction recipe and classifier fixed while varying the four preprocessing factors, so each recorded score reflects a complete pipeline configuration.

Results and the selected setting are in [`results/preprocessing/`](../results/preprocessing/).

<img src="../results/preprocessing/plots/3d_surfaces_combined_transparent.png" width= 600>

![Transparent interpolated preprocessing surfaces](../results/preprocessing/plots/3d_surfaces_interpolated_transparent.png)

### Preprocessing parameter-space search

The preprocessing study uses a **full factorial grid**: every option for each parameter is combined with every option for the other parameters. This makes the measured effects comparable across the tested combinations rather than relying on a hand-picked sequence.

| Parameter | Values searched |
|---|---|
| Filtering | None, mean, Gaussian, median |
| Contrast | None, histogram equalization, contrast stretching |
| Intensity normalization | Off, on |
| Resolution | 64 × 64, 96 × 96, 128 × 128 |

This gives \(4\times3\times2\times3=\mathbf{72}\) configurations. For each configuration, the pipeline preprocesses images, extracts the fixed combined handcrafted representation, standardizes from training data, and evaluates 1-NN (Euclidean) on validation. The search stores accuracy, feature count, extraction time, and classifier time in [`preprocessing_results.csv`](../results/preprocessing/preprocessing_results.csv); it resumes completed configurations from that CSV.

```mermaid
flowchart LR
    P[4 filters] --> X[Cartesian product]
    C[3 contrast options] --> X
    N[2 normalization states] --> X
    R[3 resolutions] --> X
    X --> E[72 preprocessing configurations]
    E --> F[Same handcrafted extractor]
    F --> S[Train-only standardization]
    S --> K[1-NN Euclidean]
    K --> V[Validation accuracy and cost]
```

The transparent 3-D plots show the measured response over subsets/slices of this discrete parameter space. They aid visual comparison; the experiment selection is based on the recorded validation scores rather than interpolation between measured points.

### 2.3 Feature Representations

### Handcrafted descriptors

The batch pipeline combines four complementary families: global colour, local texture patterns, gray-level co-occurrence statistics, and pooled local gradients. The independent feature blocks are saved for ablation, then concatenated in the order colour, LBP, GLCM, pooled HOG.

| Representation | Saved feature dimension | Spatial support | Main information captured |
|---|---:|---|---|
| Colour | 88 | Whole image | RGB/HSV distribution and moments |
| LBP | 295 | Whole image and 2 × 2 regions | Micro-texture and coarse texture layout |
| GLCM | 20 | Whole image, four offsets | Pairwise intensity organization |
| Standard HOG | 1,764 | Local cells and overlapping blocks | Edge and contour orientation |
| Pooled HOG | 144 | Coarse 2 × 2 pooling of cells | Compact gradient layout |
| Combined handcrafted | 547 | Concatenated blocks | Complementary colour, texture, and shape cues |

#### Colour statistics and histograms

The colour feature extractor computes statistics over six channels: red, green, blue, hue, saturation, and value (HSV is derived from RGB). For every channel it records mean, standard deviation, skewness, and excess kurtosis, giving \(6\times4=24\) statistics. It appends normalized histograms for the three RGB channels and hue. In the saved feature set, each histogram has 16 bins, so the total is:

\[
24 + 3(16) + 16 = 88.
\]

For a channel \(I\) with \(N\) pixels, the normalized bin value for bin \(b\) is \(h_b=N^{-1}\sum_{p=1}^N\mathbf{1}[I_p\in b]\). The histogram records how much of each colour range is present, while the moments summarize location, spread, asymmetry, and tail weight. Global histograms are invariant to pixel ordering, so they capture colour composition but not where a colour occurs.

An RGB image is a three-value vector at every location; a small patch can be viewed as a grid of such vectors:

```text
pixel patch (illustrative RGB values)
             left       centre      right
top        (220,80,40) (230,90,45) (210,70,35)
middle     (235,95,50) (240,100,55)(180,180,170)
bottom     (200,75,30) (170,170,160)(30,30,30)
                ↓ split R, G, B; convert RGB → HSV; accumulate bins
R histogram: counts in R intensity ranges
G histogram: counts in G intensity ranges
B histogram: counts in B intensity ranges
H histogram: counts in hue ranges
```

For example, two images with the same counts of orange, white, and black can have similar global colour features even if those colours appear in different locations.

#### Local Binary Patterns (LBP)

LBP compares each pixel to neighbours on a circle. A neighbour at least as bright as the center contributes a 1; a darker neighbour contributes 0. For the implementation’s circular neighbourhood, the \(P\) comparisons are placed in bit order, producing a local code:

\[
\operatorname{LBP}_{P,R}(g_c)=\sum_{p=0}^{P-1}\mathbf{1}[g_p\ge g_c]\,2^p.
\]

Here \(g_c\) is the center intensity, \(g_p\) the \(p\)-th sampled neighbor, \(P\) the number of samples, and \(R\) their radius. The code maps binary patterns with at most two circular 0↔1 transitions to individual uniform-pattern bins; all other patterns share a non-uniform bin. For \(P=8\), this gives 59 bins. The extractor computes a normalized histogram for the whole valid image and for each region in a 2 × 2 grid. Thus \(59(1+2\cdot2)=295\) values preserve coarse spatial texture that a single whole-image histogram would lose.

Example: with center intensity 50, compare the eight surrounding values in clockwise order, starting at the right:

```text
                 p3=20  p2=40  p1=70
                   0      0      1
                 p4=30   [50]   p0=80
                   0              1
                 p5=10  p6=60  p7=90
                   0      1      1

Bits (p0 ... p7): 11000011
LBP code: 2^0 + 2^1 + 2^6 + 2^7 = 195
```

The pattern encodes local structure rather than absolute brightness: adding a similar intensity offset to the center and neighbors often leaves the comparisons unchanged. LBP is useful for repeated local motifs such as fur, spots, and fine edges; it does not explicitly describe long-range shape.

#### Gray-Level Co-occurrence Matrix (GLCM)

GLCM first converts grayscale intensity to 16 discrete levels, \(q(x,y)=\lfloor16I(x,y)/256\rfloor\), then counts neighboring pixel pairs at a chosen distance \(d\) and angle \(\theta\). The matrix entry \(P(i,j)\) is the normalized frequency of observing level \(i\) next to level \(j\); this implementation symmetrizes the pair counts.

For an illustrative one-dimensional quantized row \([0,1,1,2]\), distance 1, and angle 0°, the observed right-neighbor pairs are \((0,1),(1,1),(1,2)\). The symmetric count matrix before normalization is:

```text
            neighbor level j
              0  1  2
current  0    0  1  0
level i  1    1  2  1
         2    0  1  0
```

The real extractor operates on the full image and uses five statistics per distance/angle pair:

| Statistic | Interpretation |
|---|---|
| Contrast \(\sum_{ij}P(i,j)(i-j)^2\) | Strength of local intensity changes |
| Homogeneity \(\sum_{ij}P(i,j)/(1+(i-j)^2)\) | Weight concentrated near the matrix diagonal |
| Energy \(\sqrt{\sum_{ij}P(i,j)^2}\) | Concentration/repetition of pair frequencies |
| Correlation | Dependence between paired gray levels |
| Entropy \(-\sum_{P(i,j)>0}P(i,j)\log_2P(i,j)\) | Diversity of co-occurring pairs |

The saved 20-dimensional GLCM block corresponds to four angles \((0°,45°,90°,135°)\), distance 1, and five statistics per matrix. Changing angle rotates the neighbor direction; increasing distance measures texture at a wider pixel separation.

#### Histogram of Oriented Gradients (HOG)

HOG captures local edge direction. The image is converted to grayscale; finite differences estimate horizontal and vertical derivatives \((g_x,g_y)\), from which each pixel contributes magnitude and unsigned orientation:

\[
m=\sqrt{g_x^2+g_y^2},\qquad
\theta=\operatorname{atan2}(g_y,g_x)\bmod 180^\circ.
\]

Each cell accumulates gradient magnitude into orientation bins (with contributions shared between adjacent bins). In standard HOG, neighboring cell histograms are concatenated into overlapping blocks and normalized using L2-Hys: L2-normalize, clip large values, then renormalize. This reduces sensitivity to local contrast changes. With 64 × 64 inputs, 8 × 8 cells, 9 bins, and 2 × 2-cell blocks, the vector length is:

\[
(8-2+1)^2(2\cdot2\cdot9)=7^2\cdot36=1764.
\]

Pooled HOG instead groups cell histograms into non-overlapping pooling regions, averages each group, and normalizes each pooled histogram. At the saved 64 × 64 setting, 8 × 8 cells, 9 bins, and a 2 × 2 pooling region produce \(4\cdot4\cdot9=144\) features. Pooling reduces dimensionality and retains coarse gradient layout, at the cost of spatial detail.

```text
3 × 3 grayscale patch         Example gradient at center
  20   40   80                   darker → brighter
  20   40   80                   ───────→  gx > 0
  20   40   80                   orientation ≈ 0°

Pixels in a cell vote into orientation bins in proportion to gradient magnitude.
Neighboring cells then form local histograms; HOG compares those histograms.
```

The standard and pooled HOG blocks are separate saved representations. The 547-dimensional “combined handcrafted” vector uses pooled HOG, not the 1,764-dimensional standard HOG block:

\[
88_{\text{colour}}+295_{\text{LBP}}+20_{\text{GLCM}}+144_{\text{pooled HOG}}=547.
\]

The feature-extraction implementations are in [`src/features/colour_features.py`](../src/features/colour_features.py), [`src/features/lbp.py`](../src/features/lbp.py), [`src/features/glcm.py`](../src/features/glcm.py), and [`src/features/hog.py`](../src/features/hog.py).

### SIFT and Bag of Visual Words

SIFT detects scale- and rotation-tolerant local keypoints and describes the gradient pattern around each keypoint. The project collects local descriptors from training images, samples a descriptor pool, and clusters it with k-means to create visual vocabularies of \(K\in\{100,200,500\}\) centroids. Every image is described by counting assignments to its nearest visual words and normalizing the counts:

\[
h_j=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}\!\left[j=\arg\min_{q\in\{1,\ldots,K\}}\|d_i-c_q\|_2\right].
\]

Here \(d_i\) is a SIFT descriptor, \(c_q\) a vocabulary centroid, and \(N\) the number of descriptors in the image. Vocabulary files and train/validation/test histograms are under [`data/features/`](../data/features/).

```mermaid
flowchart LR
    I[Image] --> K[Local keypoints]
    K --> D[SIFT descriptor per keypoint]
    D --> V[Nearest vocabulary centroid]
    V --> H[Normalized K-bin histogram]
```

The resulting histogram is invariant to the order in which keypoints were detected, but does not retain their explicit image coordinates. Increasing \(K\) gives a finer visual vocabulary and a higher-dimensional histogram; the classical benchmark compares all three saved vocabulary sizes.

### Vision Transformer

The feature extractor uses a pretrained `vit_base_patch16_224` from `timm`, removes the classification head, resizes images to 224 × 224, applies ImageNet normalization, and extracts a **768-dimensional** embedding with gradients disabled. The model is used as a fixed feature extractor; this repository does not fine-tune its weights during the feature-extraction step.

Conceptually, a ViT divides the image into non-overlapping patches, projects each patch to an embedding, adds positional information, and processes the token sequence with Transformer self-attention. The pooled/classification representation provides a global descriptor:

```mermaid
flowchart LR
    A[224 × 224 RGB image] --> B[16 × 16 pixel patches]
    B --> C[Patch projection + positional embeddings]
    C --> D[Transformer self-attention blocks]
    D --> E[768-dimensional image embedding]
```

This representation differs from handcrafted descriptors: handcrafted dimensions have explicit meanings (histogram bins, co-occurrence statistics, gradient bins), while ViT dimensions are learned latent features. The ViT embedding combines information across the image rather than reporting an independently interpretable statistic for each output coordinate.

### Representation comparison

| Representation | Per-image output | Spatial organization | Feature origin |
|---|---|---|---|
| Colour | Moments and channel histograms | Global | Hand-designed statistics |
| LBP | Histograms of binary texture codes | Global plus 2 × 2 regions | Hand-designed local comparisons |
| GLCM | Co-occurrence statistics | Global at chosen offset directions/distances | Hand-designed gray-level relationships |
| HOG | Gradient-orientation histograms | Cells, blocks, or pooled regions | Hand-designed edge structure |
| BoVW | Histogram of SIFT visual-word assignments | Local features pooled globally | Clustered local descriptors |
| ViT | Learned 768-D embedding | Global contextual representation | Pretrained neural network |

These features encode different invariances and information. Global histograms sacrifice arrangement; LBP and HOG retain limited spatial layout; GLCM represents pair statistics at specific offsets; BoVW captures local gradient patterns but pools away keypoint coordinates; ViT learns contextual features from large-scale pretraining.

## Preprocessing and descriptor searches

The preprocessing sweep stores 72 configurations. Its full factorial space and evaluation flow are described above; the best saved setting is the validation winner under 1-NN Euclidean. The full records are in [`preprocessing_results.csv`](../results/preprocessing/preprocessing_results.csv).

### Descriptor parameter-space search

Descriptor tuning is a two-stage search. First, it varies one descriptor family at a time while holding preprocessing fixed at the selected preprocessing configuration. This isolates family-specific behavior and caches each candidate’s train/validation feature matrices. The discrete spaces are:

| Family | Parameters varied | Candidate combinations evaluated |
|---|---|---:|
| Colour | RGB bins: 8, 16, 32, 64, 96, 128, 192, 256; hue bins: same | 64 |
| LBP | \((P,R)\): 10 listed pairs; spatial grids: six shapes from 1 × 1 through 4 × 4 | 60 |
| GLCM | Eight distance sets from \(\{1\}\) to \(\{1,2,3,4\}\); eight angle sets from a single direction to all four | 64 |
| HOG | Cell sizes 4, 6, 8, 12, 16, 24; bins 6, 9, 12, 18; block 2, 3, 4; pool None, 1, 2, 3, 4, 6 | 188 valid of 432 raw combinations |

Invalid combinations (for example, cells too large for the chosen image size or LBP neighborhoods that do not fit) are filtered before evaluation. The code also checks that every searched parameter actually changes the descriptor output.

Each family is scored alone using the selected preprocessing, train-fitted standardization, and the configured k-NN setting. The search measures validation accuracy, feature count, and extraction cost. It then identifies Pareto-efficient candidates: a candidate is discarded if another is at least as accurate, no slower, and no larger, with a strict improvement in at least one of these dimensions:

\[
a_j\ge a_i,\quad t_j\le t_i,\quad d_j\le d_i
\quad\text{(with at least one strict inequality).}
\]

From each family's Pareto front, up to five candidates are retained, along with the best-accuracy and cost-recommended choices. In stage two, the retained candidates are combined across colour, LBP, GLCM, and HOG. Each candidate is standardized separately from training data and evaluated with the selected preprocessing configuration's classifier (\(k=1\), Euclidean in the saved run). Because the blocks are standardized separately, squared Euclidean distances add across blocks:

\[
\left\|[z_A,z_B]-[z'_A,z'_B]\right\|_2^2
=\left\|z_A-z'_A\right\|_2^2+\left\|z_B-z'_B\right\|_2^2.
\]

This allows the implementation to combine cached distance matrices and exhaustively evaluate candidate combinations without re-extracting features. The saved run evaluates 420 combinations.

The recommendation is the lowest-cost combination whose validation accuracy is within one estimated binomial standard error of the best accuracy:

\[
\operatorname{SE}(\hat a)=\sqrt{\frac{\hat a(1-\hat a)}{n_{\mathrm{val}}}},
\qquad
\hat a_{\mathrm{candidate}}\ge
\hat a_{\mathrm{best}}-1\cdot\operatorname{SE}(\hat a_{\mathrm{best}}).
\]

This rule presents a practical accuracy/cost trade-off instead of selecting the highest score alone. The accuracy, feature-count, and cost Pareto front is saved as [`pareto_front.csv`](../results/descriptors/pareto_front.csv), alongside the complete stage tables.

```mermaid
flowchart TD
    A[Selected preprocessing fixed] --> B[Stage 1: sweep one family at a time]
    B --> C1[Colour candidates]
    B --> C2[LBP candidates]
    B --> C3[GLCM candidates]
    B --> C4[HOG candidates]
    C1 --> D[Validation accuracy + feature count + time]
    C2 --> D
    C3 --> D
    C4 --> D
    D --> E[Per-family Pareto filtering]
    E --> F[Retain up to 5 plus best and recommended]
    F --> G[Stage 2: exhaustive Cartesian combinations]
    G --> H[Global accuracy/cost/size Pareto front]
    H --> I[Best accuracy and cost-aware recommendation]
```

The highest recorded validation result is **18.89% accuracy**, with **425 features** and an estimated **40.07 ms/image**. A lower-cost recommendation uses **392 features**, reaches **18.07%**, and is selected by the recorded “cheapest within 1.0 standard error of the best” rule.

| Search result | Validation accuracy | Features | Estimated cost |
|---|---:|---:|---:|
| Highest accuracy | 18.89% | 425 | 40.07 ms/image |
| Recommended lower-cost setting | 18.07% | 392 | 39.40 ms/image |

The highest-accuracy descriptor setting uses colour histograms (RGB bins 8, hue bins 8), LBP \((P=8,R=1)\) on a 2 × 2 grid, GLCM at 135° for distances 1–4, and pooled HOG (cell size 16, 6 orientation bins, pool size 2). The recommended setting uses the same colour and LBP parameters, GLCM at 90° and distance 3, and pooled HOG with cell size 24, 9 bins, and pool size 2.

![Descriptor-family and combined accuracy/cost analysis](../results/descriptors/plots/combined_accuracy_vs_cost.png)

![Best descriptor configurations by family](../results/descriptors/plots/best_per_family.png)

Detailed records are in [`results/descriptors/`](../results/descriptors/), including the stage tables, Pareto front, and plots.

### 2.5 Classification and Feature Selection

Feature columns are standardized using **training-set** means and standard deviations; the same transform is applied to validation and test:

\[
z_{ij}=\frac{x_{ij}-\mu_j^{(\mathrm{train})}}{\max(\sigma_j^{(\mathrm{train})},\,\epsilon)}.
\]

The benchmark compares Euclidean and cosine distance for \(k\in\{3,5,9,15\}\), alongside a 1-NN baseline. For Euclidean distance:

\[
d_2(x,y)=\sqrt{\sum_j(x_j-y_j)^2},
\]

and cosine distance is \(d_{\cos}(x,y)=1-\frac{x^\top y}{\|x\|_2\|y\|_2}\). k-NN uses uniform voting; ties are resolved by the nearest tied-class neighbour.

BoVW vocabulary size is chosen using validation 1-NN accuracy. The combined **ALL** representation concatenates handcrafted features, ViT embeddings, and the selected BoVW histogram in that order. mRMR ranks features on training data using ANOVA F-statistic relevance and mean absolute Pearson-correlation redundancy:

\[
\operatorname{mRMR}(x_i)=F(x_i,y)-\frac{1}{|S|}\sum_{x_j\in S}\left|\operatorname{corr}(x_i,x_j)\right|.
\]

The tested mRMR sizes are 20, 50, and 100. Accuracy and macro-F1 are reported; macro-F1 averages per-class F1:

\[
F_{1,\mathrm{macro}}=\frac{1}{C}\sum_{c=1}^{C}
\frac{2\,P_cR_c}{P_c+R_c}.
\]

### 2.6 Experimental Results

The complete result set is under [`results/milestone1/`](../results/milestone1/), with metadata, tables, selected-feature lists, validation plots, and test confusion matrices.

| Feature set | Dimensions | Best validation k-NN | Validation accuracy | Test accuracy | Test macro-F1 |
|---|---:|---|---:|---:|---:|
| Colour | 88 | \(k=3\), cosine | 13.18% | 5.48% | 5.54% |
| LBP | 295 | \(k=5\), Euclidean | 10.87% | 6.70% | 6.51% |
| GLCM | 20 | \(k=5\), cosine | 7.74% | 5.86% | 5.73% |
| HOG | 1,764 | \(k=15\), cosine | 13.99% | 9.48% | 9.19% |
| Pooled HOG | 144 | \(k=3\), cosine | 9.92% | 6.54% | 6.44% |
| Combined handcrafted | 547 | \(k=5\), cosine | 19.29% | 9.21% | 8.98% |
| ViT backbone | 768 | \(k=5\), cosine | **90.49%** | **89.89%** | **89.62%** |
| BoVW 100 | 100 | \(k=9\), cosine | 14.81% | 9.35% | 9.13% |
| BoVW 200 | 200 | \(k=9\), cosine | 12.91% | 9.59% | 9.39% |
| BoVW 500 | 500 | \(k=15\), cosine | 13.45% | 10.41% | 9.89% |
| ALL: handcrafted + ViT + BoVW-200 | 1,515 | \(k=15\), cosine | 89.13% | 86.24% | 85.81% |

**Main observation:** the pretrained ViT embedding is the strongest standalone representation in this benchmark. Adding handcrafted and BoVW features did not improve its measured accuracy. The selected BoVW vocabulary size for ALL is \(K=200\).

![Validation accuracy across the k-NN grid](../results/milestone1/figures/val_accuracy_vs_K.png)

![Test confusion matrix for the ViT backbone](../results/milestone1/figures/confusion_test_backbone.png)

#### 2.6.1 mRMR Results on the Combined Representation

Validation selected **100** features as the best of the tested sizes. All selected features are ViT embedding dimensions in the saved selection lists.

| Selected features | Validation accuracy | Validation macro-F1 | Test accuracy | Test macro-F1 |
|---:|---:|---:|---:|---:|
| 20 | 77.31% | 76.54% | 77.19% | 76.33% |
| 50 | 86.14% | 85.89% | 84.68% | 83.99% |
| 100 | **86.41%** | **86.02%** | **87.08%** | **86.60%** |

![mRMR validation accuracy by selected feature count](../results/milestone1/figures/mrmr_val_accuracy_vs_k.png)

### 2.7 Descriptor Exploration Interface

[`src/gui/descriptor_gui.py`](../src/gui/descriptor_gui.py) implements a PyQt6 interface for inspecting colour, texture, and gradient descriptors on a loaded image. It provides:

- Image browsing/loading and a contrast control.
- Colour, LBP, GLCM, and gradient/HOG visualization tabs.
- Previews of the LBP map, quantized grayscale/GLCM input, gradient magnitude/orientation, and HOG cell glyphs.
- Descriptor statistics and histogram/matrix dialogs.
- Background descriptor calculation using a worker thread.

The GUI is an interactive inspection tool; its display defaults are not necessarily the tuned batch configuration used in the experiments.

### GUI screenshots

<img src="gui/colour.png" width= 800>

<img src="gui/lbp.png" width= 800>

<img src="gui/glcm.png" width= 800>

<img src="gui/gradient.png" width= 800>

<img src="gui/segment.png" width= 800>

<img src="gui/classify.png" width= 800>

<img src="gui/video.png" width= 800>

---

### 2.8 Implementation Map

| Area | Main files |
|---|---|
| Dataset loading and split generation | [`src/data/load_dataset.py`](../src/data/load_dataset.py), [`src/data/split_dataset.py`](../src/data/split_dataset.py) |
| Preprocessing operators | [`src/preprocessing/`](../src/preprocessing/) |
| Handcrafted descriptors | [`src/features/colour_features.py`](../src/features/colour_features.py), [`lbp.py`](../src/features/lbp.py), [`glcm.py`](../src/features/glcm.py), [`hog.py`](../src/features/hog.py), [`handcrafted_features.py`](../src/features/handcrafted_features.py) |
| SIFT / BoVW and transformer | [`src/features/sift.py`](../src/features/sift.py), [`bovw.py`](../src/features/bovw.py), [`transformer.py`](../src/features/transformer.py) |
| Classifier and feature selection | [`src/classification/knn.py`](../src/classification/knn.py), [`feature_selection.py`](../src/classification/feature_selection.py) |
| Experiments | [`src/experiments/preprocessing_experiment.py`](../src/experiments/preprocessing_experiment.py), [`descriptor_experiment.py`](../src/experiments/descriptor_experiment.py), [`full_pipeline_experiment.py`](../src/experiments/full_pipeline_experiment.py) |
| Evaluation and plots | [`src/evaluation/`](../src/evaluation/), [`src/visualization/`](../src/visualization/) |
| Interactive visualization | [`src/gui/descriptor_gui.py`](../src/gui/descriptor_gui.py) |
| Tests | [`tests/`](../tests/) |

### 2.9 Development Sequence

The commit history shows the project evolving from data preparation and preprocessing, through handcrafted descriptors and pretrained ViT/BoVW extraction, into k-NN evaluation, GUI visualization, and parameter searches.

```mermaid
timeline
    title Project development sequence
    Dataset : Dataset preparation and preprocessing
    Features : Colour, texture, gradient descriptors
    Embeddings : Pretrained ViT extraction
    BoVW : SIFT collection and vocabularies at K=100, 200, 500
    Evaluation : k-NN classifier and feature matrices
    Exploration : Descriptor GUI
    Experiments : Preprocessing and descriptor searches
    Classical pipeline : Unified feature benchmark and mRMR
```

### 2.10 Classical Reproduction

Run commands from the repository root after installing [`requirements.txt`](requirements.txt) and making the dataset images available to the loader:

```powershell
python -m src.experiments.preprocessing_experiment
python -m src.experiments.descriptor_experiment
python -m src.experiments.full_pipeline_experiment
python -m src.gui.descriptor_gui
```

The checked-in experiment outputs are the main record of selected settings and measured results. Selected preprocessing and descriptor configurations are saved under [`results/preprocessing/`](../results/preprocessing/) and [`results/descriptors/`]; classical-pipeline tables and run metadata are under [`results/milestone1/`](../results/milestone1/). For reproduction, use the dataset directory expected by [`src/data/load_dataset.py`](../src/data/load_dataset.py), install the pinned packages, and run experiments from the repository root. Outputs may depend on the dataset files, library versions, and available hardware.

---

## 3. Fine-Tuned Classifiers and Segmentation

### 3.1 Fine-Tuned Breed-Classification Protocol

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

### 3.2 ConvNeXt-Tiny Hyperparameter Tuning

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

### 3.3 Semantic Segmentation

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

### 3.4 Instance Segmentation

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

## 4. GUI and Video Demonstration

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

## 5. Protocol, Hardware, Reproducibility, and Limitations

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
- generated advanced-model visuals: `results/milestone2/figures/`,
- combined scientific report source: `report/combined_project_report.md`.

---

### 5.1 Discussion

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

### 5.2 Result Interpretation

**Table 2.1:** ConvNeXt-Tiny is the strongest VAL classifier and the only tuned classifier. ResNet-50 is competitive and more efficient. ViT-B/16 is not competitive under the shared short fine-tuning setting.

**Table 2.2:** U-Net is accurate on pet and background pixels and substantially less accurate on the border class. TEST mean IoU slightly exceeds VAL mean IoU, although pixel accuracy is nearly unchanged.

**Table 2.3:** Mask R-CNN is strong at IoU 0.50 but its averaged AP@0.50:0.95 is much lower because accurate mask boundaries and localization become more difficult at higher IoU thresholds.

**Table 2.4:** Trial 2 is the only configuration that combines low learning rate, moderate weight decay, batch size 4, AdamW, and 0.10 label smoothing; it produced the highest VAL accuracy. The TEST checkpoint achieved 93.54% accuracy and 93.46% macro-F1.

<img src="../results/milestone2/figures/accuracy_vs_cost_classifiers.png" width="850">