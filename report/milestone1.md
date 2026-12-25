# Pet Breed Classification

## Project summary

This project studies image classification on the **Oxford-IIIT Pet Dataset** (37 cat and dog breeds). It builds a classical computer-vision pipeline, tunes preprocessing and handcrafted descriptors, and compares them with SIFT-based Bag of Visual Words (BoVW) and pretrained Vision Transformer (ViT) features using k-nearest neighbours (k-NN).

The work progressed from dataset preparation and image processing to feature extraction, interactive descriptor visualization, parameter searches, and one unified classical benchmark.

## End-to-end workflow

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

### Dataset and splits

The dataset has 37 breed classes. The repository stores split manifests under [`data/splits/`](data/splits/) and extracted feature matrices under [`data/features/`](data/features/). The image loader expects images at `data/raw/oxford_iiit_pet/images/`.

| Split | Images | Role |
|---|---:|---|
| Train | 2,944 | Fit feature scaling, vocabulary/feature selection, and neighbour reference set |
| Validation | 736 | Compare configurations and choose hyperparameters |
| Test | 3,669 | Final reported evaluation |

Validation is formed by a stratified split of the dataset’s train/validation annotations; the test split is kept separate. The split-generation script is [`src/data/split_dataset.py`](src/data/split_dataset.py).

The source images are loaded as RGB arrays after OpenCV decoding. A split manifest pairs each image stem with its breed label; feature arrays preserve this split ordering and store corresponding label arrays for alignment checks. Preprocessing tuning is the handcrafted-feature branch; SIFT/BoVW and ViT are extracted as separate representation pipelines. The stored feature matrices are row-oriented:

\[
X_{\mathrm{split}}\in\mathbb{R}^{N_{\mathrm{split}}\times D},
\qquad
y_{\mathrm{split}}\in\{1,\ldots,37\}^{N_{\mathrm{split}}}.
\]

## Image preprocessing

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

Results and the selected setting are in [`results/preprocessing/`](results/preprocessing/).

<img src="results/preprocessing/plots/3d_surfaces_combined_transparent.png" width= 600>

![Transparent interpolated preprocessing surfaces](results/preprocessing/plots/3d_surfaces_interpolated_transparent.png)

### Preprocessing parameter-space search

The preprocessing study uses a **full factorial grid**: every option for each parameter is combined with every option for the other parameters. This makes the measured effects comparable across the tested combinations rather than relying on a hand-picked sequence.

| Parameter | Values searched |
|---|---|
| Filtering | None, mean, Gaussian, median |
| Contrast | None, histogram equalization, contrast stretching |
| Intensity normalization | Off, on |
| Resolution | 64 × 64, 96 × 96, 128 × 128 |

This gives \(4\times3\times2\times3=\mathbf{72}\) configurations. For each configuration, the pipeline preprocesses images, extracts the fixed combined handcrafted representation, standardizes from training data, and evaluates 1-NN (Euclidean) on validation. The search stores accuracy, feature count, extraction time, and classifier time in [`preprocessing_results.csv`](results/preprocessing/preprocessing_results.csv); it resumes completed configurations from that CSV.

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

## Feature representations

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

The feature-extraction implementations are in [`src/features/colour_features.py`](src/features/colour_features.py), [`src/features/lbp.py`](src/features/lbp.py), [`src/features/glcm.py`](src/features/glcm.py), and [`src/features/hog.py`](src/features/hog.py).

### SIFT and Bag of Visual Words

SIFT detects scale- and rotation-tolerant local keypoints and describes the gradient pattern around each keypoint. The project collects local descriptors from training images, samples a descriptor pool, and clusters it with k-means to create visual vocabularies of \(K\in\{100,200,500\}\) centroids. Every image is described by counting assignments to its nearest visual words and normalizing the counts:

\[
h_j=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}\!\left[j=\arg\min_{q\in\{1,\ldots,K\}}\|d_i-c_q\|_2\right].
\]

Here \(d_i\) is a SIFT descriptor, \(c_q\) a vocabulary centroid, and \(N\) the number of descriptors in the image. Vocabulary files and train/validation/test histograms are under [`data/features/`](data/features/).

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

The preprocessing sweep stores 72 configurations. Its full factorial space and evaluation flow are described above; the best saved setting is the validation winner under 1-NN Euclidean. The full records are in [`preprocessing_results.csv`](results/preprocessing/preprocessing_results.csv).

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

This rule presents a practical accuracy/cost trade-off instead of selecting the highest score alone. The accuracy, feature-count, and cost Pareto front is saved as [`pareto_front.csv`](results/descriptors/pareto_front.csv), alongside the complete stage tables.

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

![Descriptor-family and combined accuracy/cost analysis](results/descriptors/plots/combined_accuracy_vs_cost.png)

![Best descriptor configurations by family](results/descriptors/plots/best_per_family.png)

Detailed records are in [`results/descriptors/`](results/descriptors/), including the stage tables, Pareto front, and plots.

## Classification and selection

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

## Classical pipeline results

The complete result set is under [`results/milestone1/`](results/milestone1/), with metadata, tables, selected-feature lists, validation plots, and test confusion matrices.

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

![Validation accuracy across the k-NN grid](results/milestone1/figures/val_accuracy_vs_K.png)

![Test confusion matrix for the ViT backbone](results/milestone1/figures/confusion_test_backbone.png)

### mRMR results on ALL

Validation selected **100** features as the best of the tested sizes. All selected features are ViT embedding dimensions in the saved selection lists.

| Selected features | Validation accuracy | Validation macro-F1 | Test accuracy | Test macro-F1 |
|---:|---:|---:|---:|---:|
| 20 | 77.31% | 76.54% | 77.19% | 76.33% |
| 50 | 86.14% | 85.89% | 84.68% | 83.99% |
| 100 | **86.41%** | **86.02%** | **87.08%** | **86.60%** |

![mRMR validation accuracy by selected feature count](results/milestone1/figures/mrmr_val_accuracy_vs_k.png)

## Descriptor exploration GUI

[`src/gui/descriptor_gui.py`](src/gui/descriptor_gui.py) implements a PyQt6 interface for inspecting colour, texture, and gradient descriptors on a loaded image. It provides:

- Image browsing/loading and a contrast control.
- Colour, LBP, GLCM, and gradient/HOG visualization tabs.
- Previews of the LBP map, quantized grayscale/GLCM input, gradient magnitude/orientation, and HOG cell glyphs.
- Descriptor statistics and histogram/matrix dialogs.
- Background descriptor calculation using a worker thread.

The GUI is an interactive inspection tool; its display defaults are not necessarily the tuned batch configuration used in the experiments.

### GUI screenshots

<img src="report/gui/colour.png" width= 800>

<img src="report/gui/lbp.png" width= 800>

<img src="report/gui/glcm.png" width= 800>

<img src="report/gui/gradient.png" width= 800>
---

## Implementation map

| Area | Main files |
|---|---|
| Dataset loading and split generation | [`src/data/load_dataset.py`](src/data/load_dataset.py), [`src/data/split_dataset.py`](src/data/split_dataset.py) |
| Preprocessing operators | [`src/preprocessing/`](src/preprocessing/) |
| Handcrafted descriptors | [`src/features/colour_features.py`](src/features/colour_features.py), [`lbp.py`](src/features/lbp.py), [`glcm.py`](src/features/glcm.py), [`hog.py`](src/features/hog.py), [`handcrafted_features.py`](src/features/handcrafted_features.py) |
| SIFT / BoVW and transformer | [`src/features/sift.py`](src/features/sift.py), [`bovw.py`](src/features/bovw.py), [`transformer.py`](src/features/transformer.py) |
| Classifier and feature selection | [`src/classification/knn.py`](src/classification/knn.py), [`feature_selection.py`](src/classification/feature_selection.py) |
| Experiments | [`src/experiments/preprocessing_experiment.py`](src/experiments/preprocessing_experiment.py), [`descriptor_experiment.py`](src/experiments/descriptor_experiment.py), [`full_pipeline_experiment.py`](src/experiments/full_pipeline_experiment.py) |
| Evaluation and plots | [`src/evaluation/`](src/evaluation/), [`src/visualization/`](src/visualization/) |
| Interactive visualization | [`src/gui/descriptor_gui.py`](src/gui/descriptor_gui.py) |
| Tests | [`tests/`](tests/) |

## Development sequence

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

## Reproduction

Run commands from the repository root after installing [`requirements.txt`](requirements.txt) and making the dataset images available to the loader:

```powershell
python -m src.experiments.preprocessing_experiment
python -m src.experiments.descriptor_experiment
python -m src.experiments.full_pipeline_experiment
python -m src.gui.descriptor_gui
```

The checked-in experiment outputs are the main record of selected settings and measured results. Selected preprocessing and descriptor configurations are saved under [`results/preprocessing/`](results/preprocessing/) and [`results/descriptors/`]; classical-pipeline tables and run metadata are under [`results/milestone1/`](results/milestone1/). For reproduction, use the dataset directory expected by [`src/data/load_dataset.py`](src/data/load_dataset.py), install the pinned packages, and run experiments from the repository root. Outputs may depend on the dataset files, library versions, and available hardware.

