# Machine Learning Projects Techniques

A collection of machine learning projects covering the three fundamental paradigms: **Regression**, **Classification**, and **Clustering**. Each project demonstrates end-to-end ML workflows using real-world datasets from the UCI Machine Learning Repository.

## Overview

This repository showcases practical applications of machine learning techniques across different problem types. The projects progress from traditional statistical methods to modern deep learning approaches, providing a comprehensive exploration of supervised and unsupervised learning algorithms.

| Project | ML Paradigm | Task | Key Algorithms |
|---------|-------------|------|----------------|
| [Seoul Bike Sharing](#1-seoul-bike-sharing-demand-prediction) | Supervised | Regression | Linear Regression, Neural Networks |
| [MAGIC Gamma Telescope](#2-magic-gamma-telescope-classification) | Supervised | Classification | kNN, SVM, Naive Bayes, Neural Networks |
| [Wheat Seeds](#3-wheat-seeds-clustering-analysis) | Unsupervised | Clustering | K-Means |

## Projects

### 1. Seoul Bike Sharing Demand Prediction

**Objective:** Predict the number of bikes rented at noon based on weather conditions.

**Dataset:** Seoul Bike Sharing data (~365 instances, 6 features)

**Methods:**
- Simple & Multiple Linear Regression
- Deep Neural Networks with normalization layers
- Feature analysis and visualization

**Key Results:** Neural networks capture non-linear relationships between weather factors and bike demand, outperforming linear models.

📁 [View Project](./bike_sharing/)

---

### 2. MAGIC Gamma Telescope Classification

**Objective:** Distinguish gamma-ray signals from hadronic background noise in telescope data.

**Dataset:** MAGIC Gamma Telescope data (19,020 instances, 10 features)

**Methods:**
- k-Nearest Neighbors (kNN)
- Gaussian Naive Bayes
- Logistic Regression
- Support Vector Machines (SVM)
- Neural Networks with hyperparameter grid search

**Key Results:** Comparison of traditional ML algorithms with deep learning, demonstrating the importance of proper preprocessing and class balancing.

📁 [View Project](./gamma_telescope/)

---

### 3. Wheat Seeds Clustering Analysis

**Objective:** Discover natural groupings in wheat kernel measurements to identify seed varieties.

**Dataset:** Seeds dataset (210 instances, 7 geometric features)

**Methods:**
- K-Means clustering (2D and 7D)
- Exploratory Data Analysis with pairwise visualizations
- Cluster validation against ground truth labels

**Key Results:** Unsupervised clustering successfully identifies wheat varieties based on geometric properties, with higher-dimensional clustering improving accuracy.

📁 [View Project](./seeds_clustering/)

---

## Technologies & Libraries

| Category | Tools |
|----------|-------|
| **Languages** | Python 3.x |
| **Data Processing** | NumPy, Pandas |
| **Visualization** | Matplotlib, Seaborn |
| **Machine Learning** | scikit-learn |
| **Deep Learning** | TensorFlow / Keras |
| **Class Balancing** | imbalanced-learn |

## Repository Structure

```
ml-projects-techniques/
├── README.md                    # This file
├── bike_sharing/
│   ├── SeoulBikeData.csv
│   ├── bike_prediction.ipynb
│   └── README.md
├── gamma_telescope/
│   ├── magic04.data
│   ├── classification.ipynb
│   └── README.md
├── seeds_clustering/
│   ├── seeds_dataset.txt
│   ├── seeds_clustering.ipynb
│   └── README.md
```

## Learning Outcomes

Through these projects, the following skills and concepts are demonstrated:

### Data Preprocessing
- Handling missing values and encoding categorical variables
- Feature scaling and normalization
- Train/validation/test splitting strategies
- Class imbalance handling with oversampling

### Exploratory Data Analysis
- Feature distribution analysis
- Correlation and scatter plot visualization
- Pattern discovery for feature selection

### Model Development
- Linear and polynomial regression
- Classification algorithms comparison
- Unsupervised clustering techniques
- Neural network architecture design
- Hyperparameter tuning and grid search

### Evaluation & Interpretation
- Regression metrics: R², MSE, MAE
- Classification metrics: Precision, Recall, F1-score
- Clustering metrics: Adjusted Rand Index, visual validation
- Learning curves and loss visualization

## Datasets

All datasets are sourced from the UCI Machine Learning Repository:

| Dataset | Instances | Features | Task |
|---------|-----------|----------|------|
| Seoul Bike Sharing | ~365 | 6 | Regression |
| MAGIC Gamma Telescope | 19,020 | 10 | Classification |
| Wheat Seeds | 210 | 7 | Clustering |

**Additional sample datasets included:**
- `california_housing_data*.csv` — California housing data from the 1990 US Census. More information: [Documentation](https://docs.google.com/document/d/e/2PACX-1vRhYtsvc5eOR2FWNCwaBiKL6suIOrxJig8LcSBbmCbyYsayia_DvPOOBlXZ4CAlQ5nlDD8kTaIDRwrN/pub)
- `mnist_*.csv` — Small sample of the MNIST handwritten digits database. Details: [MNIST Database](http://yann.lecun.com/exdb/mnist/)
- `anscombe.json` — [Anscombe's quartet](https://en.wikipedia.org/wiki/Anscombe%27s_quartet), originally described in Anscombe, F. J. (1973). "Graphs in Statistical Analysis". *American Statistician*, 27(1): 17–21. Prepared by the [vega_datasets library](https://github.com/altair-viz/vega_datasets).

## License

This repository uses publicly available datasets from the UCI Machine Learning Repository. Please cite appropriately if used in academic work.

## References

1. Dua, D. and Graff, C. (2019). UCI Machine Learning Repository. University of California, Irvine. http://archive.ics.uci.edu/ml
2. Sathishkumar V E, et al. (2020). "Using data mining techniques for bike sharing demand prediction." Computer Communications, 153: 353-366.
3. Bock, R.K., et al. (2004). "Methods for multidimensional event classification." Nuclear Instruments and Methods in Physics Research A, 516: 511-528.
4. Charytanowicz, M., et al. (2010). "A Complete Gradient Clustering Algorithm for Features Analysis of X-ray Images." Information Technologies in Biomedicine, Springer-Verlag.

---