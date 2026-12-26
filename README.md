# MNIST-InsightLab
A Multi-Model Benchmarking, Evaluation and Decision Analysis Platform for Handwritten Digit Recognition.

# MNIST-ModelBench
### A Multi-Model Benchmarking, Evaluation & Decision Analysis Platform for Handwritten Digit Recognition

A comprehensive machine learning experimentation platform developed using Google Colab to investigate, implement, benchmark, and compare supervised classification and unsupervised clustering algorithms using the MNIST handwritten digit dataset.

Rather than focusing on a single classification algorithm, this project establishes a unified experimental framework to investigate how preprocessing, feature representation, model architecture, computational efficiency, clustering behaviour, and decision-theoretic costs influence machine learning performance.

---

## Project Overview

The project implements an end-to-end machine learning pipeline using 70,000 handwritten digit images (28 × 28 pixels) from the MNIST dataset.

The platform integrates:

- Exploratory Data Analysis (EDA)
- Mathematical image preprocessing
- Dimensionality reduction and manifold learning
- Supervised classification benchmarking
- Unsupervised clustering experiments
- Comparative model evaluation
- Cost-sensitive decision analysis
- Multi-Criteria Decision Analysis (MCDA)
- Interactive handwritten digit recognition and clustering exploration

**The primary objective is to investigate not only which model performs best, but also which model is most suitable under different computational and application requirements.**

## Machine Learning Pipeline

```text
             MNIST DATASET
          70,000 Handwritten Digits
                      |
                      v
          EXPLORATORY DATA ANALYSIS
       Data Integrity | Class Distribution
       Pixel Statistics | Mean Archetypes
                      |
                      v
          IMAGE PREPROCESSING
       Normalization | Standardization
       Center-of-Mass Alignment
       Affine Deskewing
                      |
                      v
          DIMENSIONALITY REDUCTION
          PCA | LDA | t-SNE
             UMAP | Autoencoder
                      |
             +--------+--------+
             |                 |
             v                 v
      SUPERVISED LEARNING   UNSUPERVISED LEARNING
             |                 |
       7 Classifiers       6 Clustering Models
             |                 |
             +--------+--------+
                      |
                      v
            COMPARATIVE EVALUATION
       Accuracy | F1 | ARI | NMI | ROC
       Latency | Memory | Training Time
                      |
                      v
            COST-OF-ERROR ANALYSIS
       Zero-One | Distance | Critical Cost
       Bayesian Expected-Cost Minimization
                      |
                      v
             MODEL SELECTION
         Multi-Criteria Decision Analysis
                      |
                      v
             INTERACTIVE PLATFORM
       Draw | Predict | Compare | Explore
```

## 1. Dataset and Exploratory Data Analysis

The project uses the standard MNIST dataset.

| Property | Specification |
|---|---|
| Total images | 70,000 |
| Training images | 60,000 |
| Testing images | 10,000 |
| Image resolution | 28 × 28 |
| Features per image | 784 |
| Classes | 10 (digits 0–9) |
| Random seed | 42 |

Implemented analyses:

- Randomized handwritten digit visualization.
- Automated data integrity and health audit.
- Class distribution and imbalance analysis.
- Digit mean archetypes.
- Pixel variance heatmaps.
- Pixel intensity distributions.
- Background sparsity analysis.

## 2. Image Preprocessing

A mathematical preprocessing pipeline is implemented to reduce spatial and intensity variations in handwritten digits.

**Implemented techniques:**

1. Min-Max Normalization (0–1).
2. Z-Score Standardization.
3. Center-of-Mass (COM) Alignment using spatial moments.
4. Second-Order Central Moments.
5. Affine Deskewing using inverse horizontal shear.
6. Background noise thresholding.

The unified preprocessing pipeline is:

```text
Raw Image
    |
    v
Normalization
    |
    v
Center-of-Mass Alignment
    |
    v
Affine Deskewing
    |
    v
Cleaned & Normalized Image
```

The resulting representations are used throughout the classification and clustering experiments.

## 3. Dimensionality Reduction and Manifold Learning

Five dimensionality reduction techniques are investigated.

| Technique | Approach |
|---|---|
| PCA | Linear, unsupervised |
| LDA | Linear, supervised |
| t-SNE | Non-linear manifold learning |
| UMAP | Non-linear manifold learning |
| Deep Autoencoder | Neural network-based compression |

Experiments include:

- 2D and 3D latent-space visualization.
- Hyperparameter exploration.
- Explained variance analysis.
- Image reconstruction.
- Latent-space comparisons.
- Autoencoder bottleneck analysis.
- Continuous latent-space interpolation.

## 4. Supervised Classification

Seven classification model families are implemented and benchmarked.

| Model | Configurations investigated |
|---|---|
| Logistic Regression | Multiclass Softmax |
| Naive Bayes | Gaussian and Bernoulli |
| k-NN | Different neighbourhood sizes and feature spaces |
| SVM | Linear and RBF kernels |
| Random Forest | Ensemble of decision trees |
| MLP | Fully connected neural networks |
| CNN | Spatial convolutional neural network |

Models are evaluated using different feature representations:

- Raw MNIST pixels.
- Cleaned and deskewed images.
- PCA representations.
- LDA representations.
- t-SNE embeddings.
- UMAP embeddings.
- Autoencoder latent representations.

**Evaluation metrics:**

- Accuracy
- Macro and weighted precision, recall and F1-score
- Confusion matrices
- ROC curves and AUC
- Training time
- Inference latency
- Memory footprint
- Model storage requirements

Additional experiments include model comparison tables, hyperparameter exploration, decision analysis and misclassified-sample visualization.

## 5. Unsupervised Clustering

Six clustering architectures are investigated without using class labels during cluster formation.

| Clustering algorithm | Approach |
|---|---|
| K-Means | Centroid-based clustering |
| Mini-Batch K-Means | Stochastic centroid optimization |
| Gaussian Mixture Models | Probabilistic clustering |
| Spectral Clustering | Graph-based clustering |
| Agglomerative Clustering | Hierarchical clustering |
| DBSCAN | Density-based clustering |

Clustering performance is evaluated through:

- Hungarian Matching Accuracy
- Adjusted Rand Index (ARI)
- Normalized Mutual Information (NMI)
- Silhouette Score
- Davies–Bouldin Index
- Computational time
- Memory requirements
- Noise and outlier handling

Experiments investigate how different feature representations affect the quality of discovered clusters.

## 6. Cost-of-Error Analysis and Decision Theory

A major component of this project is the investigation of decision-making beyond conventional classification accuracy.

Three cost matrices are implemented:

1. **Zero-One Cost:** Every incorrect prediction receives an equal penalty.
2. **Distance-Based Cost:** Prediction errors are penalized according to the numerical distance between the actual and predicted digits.

   C(i,j) = |i-j|

3. **Asymmetric Critical Cost:** Selected digit-confusion pairs receive additional penalties to represent application-specific risks.

Bayesian decision theory is implemented to compare conventional maximum-posterior-probability classification with minimum expected-cost classification.

The project also incorporates Multi-Criteria Decision Analysis (MCDA), combining:

- Predictive performance.
- Training and inference speed.
- Model storage and memory requirements.
- Reliability.
- Deployability.
- Clustering quality and noise robustness.

Different application scenarios are considered, including consumer applications, financial and postal systems, and edge/embedded deployments.

## 7. Interactive Experimentation Platform

Interactive interfaces are developed within the Google Colab notebook using HTML5 Canvas, Python, and IPython display components.

**Supervised Interactive Interface**

- Draw handwritten digits using an interactive canvas.
- Preprocess user-drawn images.
- Generate digit predictions.
- Display prediction confidence.
- Compare classification models.
- Inspect prediction diagnostics.

**Unsupervised Interactive Interface**

- Draw custom handwritten digits.
- Explore dimensionality-reduced representations.
- Investigate latent-space positions.
- Explore clustering behaviour.
- Compare unsupervised grouping and digit predictions.

These interfaces provide an experimental environment for understanding and investigating how different machine learning algorithms interpret handwritten digits.

## 8. Key Findings

According to the accompanying technical report:

- The CNN achieved the highest reported supervised classification accuracy of **99.22%**.
- RBF SVM and MLP provided competitive classification performance.
- PCA and non-linear manifold techniques provided alternative feature representations with different computational trade-offs.
- Spectral Clustering achieved the highest reported Hungarian clustering accuracy of **84.10%**.
- Mini-Batch K-Means achieved the highest reported clustering MCDA score of **82.45/100**.
- Bayesian expected-cost minimization demonstrated the importance of considering the consequences of classification errors.
- The highest-accuracy model is not necessarily the most computationally efficient or operationally suitable model.

*Note: Reported benchmark figures are taken from the technical report. The saved notebook contains some differing experimental results; see the report and notebook for their respective outputs.*

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Development Environment | Google Colab, Jupyter Notebook |
| Numerical Computing | NumPy, SciPy |
| Data Analysis | Pandas |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow / Keras |
| Dimensionality Reduction | PCA, LDA, t-SNE, UMAP |
| Visualization | Matplotlib, Seaborn |
| Interactive Interfaces | HTML5 Canvas, IPython Display |
| Dataset | MNIST |

## Repository Structure

```text
MNIST-ModelBench/
│
├── Digit_Classification.ipynb
│
├── reports/
│   └── MNIST_Technical_Report.pdf
│
├── README.md
│
└── requirements.txt
```

The current project is primarily implemented in a single comprehensive Google Colab notebook.

## Getting Started

### Option 1: Run using Google Colab

1. Clone or download this repository.
2. Open `Digit_Classification.ipynb`.
3. Upload the notebook to Google Colab.
4. Select a suitable runtime.
5. Execute the notebook cells sequentially.

[Open Google Colab](https://colab.research.google.com/)

### Option 2: Run locally

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/mnist-modelbench.git

cd mnist-modelbench
```

Install the required libraries:

```bash
pip install numpy scipy pandas scikit-learn
pip install tensorflow matplotlib seaborn umap-learn
```

Launch Jupyter Notebook:

```bash
jupyter notebook Digit_Classification.ipynb
```

**Note:** Some experiments, particularly t-SNE, spectral clustering and neural network training, are computationally intensive. Google Colab is recommended for convenient execution.

## Documentation

The accompanying technical report provides detailed explanations of:

- Mathematical formulations and algorithmic principles.
- Preprocessing methodologies.
- Model architectures and configurations.
- Experimental procedures and results.
- Comparative performance analysis.
- Cost-sensitive decision theory.
- Application-based model selection.
- Reproducibility and execution instructions.

See `reports/MNIST_Technical_Report.pdf`.

## Project Information

**Course:** EE5130 – Artificial Intelligence and Machine Learning

**Project:** Comparative Study of Supervised Classification and Unsupervised Clustering Techniques Using the MNIST Dataset.

**Development Environment:** Google Colab

**Project Type:** Academic Machine Learning Research and Experimental Benchmarking

---

## Future Improvements

Potential extensions include:

- Modularizing the notebook into reusable Python packages.
- Developing a standalone web-based interactive application.
- Implementing automated experiment tracking.
- Adding additional datasets and classification tasks.
- Exploring ensemble learning and model calibration.
- Improving reproducibility through dependency and environment management.

---

## Acknowledgements

Developed as part of the EE5130 Artificial Intelligence and Machine Learning mini-project.

**If you find this project useful, consider giving the repository a star!**
