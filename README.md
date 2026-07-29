# MSGDNN — Multi-Stage Granular Deep Neural Network for MS & Myelitis Diagnosis

MATLAB implementation of **MSGDNN**, a computer-aided diagnosis framework for classifying spinal MRI images into **Multiple Sclerosis (MS)**, **Myelitis**, and **Healthy** classes.

The pipeline combines:

1. **Granular InceptionV3** — a pretrained InceptionV3 backbone applied to local 23×23 image granules and aggregated via global average pooling, for discriminative feature extraction.
2. **GNCA (Granular Neighborhood Component Analysis)** — feature selection to reduce redundant features (implemented here via `fscnca`, MATLAB's built-in NCA, as a stand-in for the fully custom granular NCA described in the paper).
3. **FLN (Fast Learning Network)** — a single-hidden-layer classifier trained in closed form via the Moore–Penrose pseudoinverse (no iterative optimizer, no epochs).

---

## Requirements

- MATLAB R2024a or later
- Deep Learning Toolbox (for `inceptionv3`, `trainNetwork`, `activations`)
- Statistics and Machine Learning Toolbox (for `fscnca`, `fitcecoc`, `fitcensemble`, `cvpartition`)
- (Optional) Parallel Computing Toolbox + a CUDA-capable GPU for faster feature extraction

---

## Repository structure

```text
.
├── Main_Feature_Extraction.m
├── extractSubjectID.m
├── groupHoldoutPartition.m
├── groupKFoldPartition.m
├── FLN_Function.m
├── Main_Classification2.m
├── Main_Classification_Comparison.m
├── README.md
└── figures/
    ├── framework.png
    ├── inceptionv3_backbone.png
    ├── fln_architecture.png
    └── gradcam_results.png
```

---

## Dataset

This code expects a folder named `dataset-MS/` in the MATLAB working directory, organized as:

```text
dataset-MS/
├── MS/
│   ├── image1.jpg
│   └── ...
├── Myelitis/
│   └── ...
└── Healthy/
    └── ...
```

`imageDatastore` uses the top-level subfolder names as class labels (`'IncludeSubfolders', true, 'LabelSource', 'foldernames'`).

The dataset used in the accompanying paper is the publicly available spinal MRI dataset originally collected by Tatli et al. at Elazığ Fırat University (2,746 images from 409 individuals: 706 MS, 667 Myelitis, and 1,373 Healthy), accessible via Kaggle.

> **Note on patient-level splitting:** the public release of this dataset does not provide explicit patient identifiers. `extractSubjectID.m` attempts to infer subject IDs from image filenames. Always verify the diagnostic message printed at the end of `Main_Feature_Extraction.m`. If the number of unique subject IDs equals the number of images, no grouping has been detected and the code automatically falls back to image-level splitting.

---

## How to run

1. Place `dataset-MS/` in the MATLAB working directory.
2. Run feature extraction:

```matlab
Main_Feature_Extraction
```

This generates:

- `features.mat`
- `labels.mat`
- `subjectIDs.mat`

3. Run the main experiment:

```matlab
Main_Classification2
```

4. Run the classifier comparison:

```matlab
Main_Classification_Comparison
```

---

## Method summary

| Stage | Description |
|-------|-------------|
| Preprocessing | Resize to 299×299 and normalize to [0,1] |
| Granulation | Partition each image into 23×23 granules (169 granules/image) |
| Feature extraction | Pretrained InceptionV3 extracts a 1000-dimensional feature vector from each granule, followed by global average pooling |
| Feature selection | GNCA-based feature ranking with grid search over *k* ∈ {50,100,…,300} |
| Classification | FLN classifier with grid search over hidden neurons *L* ∈ {500,750,…,2000} |
| Evaluation | Accuracy, Precision, Recall, F1-score, mean ± standard deviation ± 95% confidence interval over 20 repetitions |

---

# Proposed Framework

## Overall MSGDNN framework

<p align="center">
<img width="1496" height="912" alt="figure 1" src="https://github.com/user-attachments/assets/9224b087-fa46-46fd-a07b-0af9b16701db" />

</p>

Overall block diagram of the proposed **MSGDNN** framework for automatic diagnosis of Multiple Sclerosis (MS) and Myelitis from spinal MRI images. The framework consists of image preprocessing, granular feature extraction using InceptionV3, GNCA-based feature selection, FLN classification, and final disease prediction.

---

## Granular InceptionV3 backbone

<p align="center">

<img width="80%" alt="Figure 2" src="https://github.com/user-attachments/assets/45fc5335-25c6-4da8-8f98-18a63a38b8f9" />

</p>

Baseline architecture of the pretrained **InceptionV3** network used as the backbone feature extractor. Granular operators (**Gran**, **Normgran**, and **Poolgran**) are incorporated into the convolutional and Inception branches as described in the paper.

---

## Proposed FLN classifier

<p align="center">
   <img width="60%" alt="Figur 3" src="https://github.com/user-attachments/assets/8966cab0-a558-47b5-8478-a5db3af30e0a" />
</p>

Architecture of the proposed **Fast Learning Network (FLN)** classifier, consisting of an input layer, a single hidden layer with ReLU activation, and a three-node Softmax output layer corresponding to **MS**, **Myelitis**, and **Healthy** classes. The hidden-to-output weights are optimized analytically using the Moore–Penrose pseudoinverse.

---

# Experimental Results

## Grad-CAM visualizations

<p align="center">
   
<img width="70%" alt="Screenshot 2026-07-29 160057" src="https://github.com/user-attachments/assets/aeca9dd8-2fb0-4a2d-be4f-16f0b0622356" />

</p>

Representative Grad-CAM visualizations produced by the proposed MSGDNN framework. (a, b) Healthy controls, (c, d) Myelitis cases, (e, f) Multiple Sclerosis (MS) cases, and (g) a representative misclassified MRI image.

---

## Known limitations

- Patient-level grouping relies on filename heuristics. Always verify that grouping has been correctly detected before interpreting reported generalization performance.
- `fscnca` (MATLAB's built-in Neighborhood Component Analysis) is used as a practical implementation of the GNCA feature selection stage described in the paper.

---

## Citation

If you use this code in your research, please cite:

> Dehghanpour M., Fateh M., Mohammadpoory Z., Ferdowsi S. **MSGDNN: Multi-Stage Granular Deep Neural Network for Efficient Multiple Sclerosis and Myelitis Diagnosis from MRI Images.** *(under review).*

---

## Contact

For questions regarding the code, implementation details, or the published paper, please open a GitHub Issue or contact:

**Mahshid Dehghanpour**

📧 mahshid.dehghanpour@gmail.com
