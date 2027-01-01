# MSGDNN — Multi-Stage Granular Deep Neural Network for MS & Myelitis Diagnosis

MATLAB implementation of **MSGDNN**, a computer-aided diagnosis framework for classifying spinal MRI images into **Multiple Sclerosis (MS)**, **Myelitis**, and **Healthy** classes.

The pipeline combines:

1. **Granular InceptionV3** — a pretrained InceptionV3 backbone applied to local 23×23 image granules and aggregated by averaging the 169 granule vectors, for discriminative feature extraction.
2. **GNCA (Granular Neighborhood Component Analysis)** — supervised feature ranking with a group-coherence term, implemented in `GNCA_FeatureSelection.m` (Eqs. 17-27 of the paper).
3. **FLN (Fast Learning Network)** — a single-hidden-layer classifier trained in closed form via the Moore–Penrose pseudoinverse (no iterative optimizer, no epochs).

---

## Requirements

- MATLAB R2024a or later
- Deep Learning Toolbox (for `inceptionv3`, `trainNetwork`, `activations`)
- Statistics and Machine Learning Toolbox (for `fitcecoc`, `fitcensemble`, `tinv` and the optional `fscnca`)
- (Optional) Parallel Computing Toolbox + a CUDA-capable GPU for faster feature extraction

---

## Repository structure

```text
.
├── Main_Feature_Extraction.m          granulation + frozen InceptionV3 -> features.mat
├── Main_Classification2.m             20 repetitions, grid search, GNCA + FLN
├── Main_Classification_Comparison.m   FLN vs SVM, AdaBoost and a dense network
├── GNCA_FeatureSelection.m            GNCA, Eqs. (17)-(27)
├── selectFeatures.m                   switch: 'gnca' (default), 'nca', 'fscnca'
├── FLN_Function.m                     fast learning network, Eqs. (28)-(31)
├── standardizeFeatures.m              z-score with training statistics
├── computeMetrics.m                   macro-averaged metrics and confusion matrix
├── partitionIDs.m                     image-level or subject-level partitioning
├── groupHoldoutPartition.m            random 70/30 split
├── groupKFoldPartition.m              random five folds
├── extractSubjectID.m                 guesses subject IDs from file names (optional)
├── Plot_Results.m
└── figures/framework.png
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

> **Partitioning level:** the public files contain no patient identifiers. The scripts therefore use **image-level** partitions by default, as in the paper. For a dataset with reliable patient identifiers, store them in `subjectIDs.mat` and set `SPLIT_LEVEL = 'subject'`. IDs guessed by `extractSubjectID.m` from file names must be checked first; names such as `1 (12).jpg` do not identify a patient.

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
- `subjectIDs.mat` (only needed with `SPLIT_LEVEL = 'subject'`)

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
| Preprocessing | Resize to 299×299, replicate the grayscale channel to three channels, keep pixel values in [0, 255] |
| Granulation | Partition each image into 23×23 granules (169 granules/image) |
| Feature extraction | Pretrained InceptionV3 extracts a 1000-dimensional feature vector from each granule, and the 169 vectors are averaged |
| Feature selection | GNCA ranking on standardized training features, with grid search over *k* ∈ {50,100,…,300} |
| Classification | FLN classifier with grid search over hidden neurons *L* ∈ {500,750,…,2000} |
| Evaluation | Accuracy and macro-averaged precision, recall, specificity and F1-score, mean ± standard deviation ± 95% confidence interval over 20 repetitions |

---

# Proposed Framework

## Overall MSGDNN framework

<p align="center">
<img width="90%" height="705" alt="Figure 1" src="https://github.com/user-attachments/assets/a0cbe408-b6a9-4d45-b689-c728433e6bcb" />
</p>

Overall block diagram of the proposed **MSGDNN** framework for automatic diagnosis of Multiple Sclerosis (MS) and Myelitis from spinal MRI images. The framework consists of image preprocessing, granular feature extraction using InceptionV3, GNCA-based feature selection, FLN classification, and final disease prediction.

---

## Granular InceptionV3 backbone

<p align="center">

<img width="80%" alt="Figure 2" src="https://github.com/user-attachments/assets/45fc5335-25c6-4da8-8f98-18a63a38b8f9" />

</p>

Architecture of the pretrained **InceptionV3** network used as the frozen backbone. Granulation is applied to the input image only: each of the 169 resized granules is passed through this network separately with the same weights. The network itself is not modified.

---

## Proposed FLN classifier

<p align="center">
   <img width="60%" alt="Figur 3" src="https://github.com/user-attachments/assets/8966cab0-a558-47b5-8478-a5db3af30e0a" />
</p>

Architecture of the proposed **Fast Learning Network (FLN)** classifier, consisting of an input layer, a single hidden layer with ReLU activation, direct input-to-output connections, and a three-node output layer corresponding to **MS**, **Myelitis**, and **Healthy** classes. The output weights (bias, direct input-to-output, and hidden-to-output) are computed analytically using the Moore–Penrose pseudoinverse.

---

# Experimental Results

## Grad-CAM visualizations

<p align="center">
   
<img width="70%" alt="Screenshot 2026-07-29 160057" src="https://github.com/user-attachments/assets/aeca9dd8-2fb0-4a2d-be4f-16f0b0622356" />

</p>

Representative Grad-CAM visualizations produced by the proposed MSGDNN framework. (a, b) Healthy controls, (c, d) Myelitis cases, (e, f) Multiple Sclerosis (MS) cases, and (g) a representative misclassified MRI image.

---

## Notes on reproducibility

- **GNCA settings.** The defaults are those of Table 3a: lambda = 0.01, gamma = 0.01, eta = 0.99, 100 iterations, 20 groups of 50 features, r = 25. The random initial matrix `A` is drawn from a normal distribution with standard deviation `1/sqrt(d*r)`. The fourth output of `GNCA_FeatureSelection`, `lossHistory`, contains the loss at every iteration.
- **Other selectors.** Set `FEATURE_SELECTOR` to `'nca'` (gamma = 0) or `'fscnca'` in the main scripts.
- **Pixel range.** Images are passed to the network with pixel values in [0, 255], as described in the paper. This is the input range that MATLAB documents for `inceptionv3`.
- **Subject overlap.** With image-level partitions, images of one person can be in both the training and the test set. The results are image-level performance.

---

## Citation

If you use this code in your research, please cite:

> Dehghanpour M., Fateh M., Mohammadpoory Z., Ferdowsi S. **Multi-Stage Granular Deep Neural Network for Differential Diagnosis of Multiple Sclerosis and Myelitis on Magnetic Resonance Imaging.** *(under review).*

---

## Contact

For questions regarding the code, implementation details, or the published paper, please open a GitHub Issue or contact:

**Mahshid Dehghanpour**

📧 mahshid.dehghanpour@gmail.com
