# MAGIC Gamma Telescope Classification

A machine learning project for classifying gamma rays versus hadron cosmic rays using data from the MAGIC Gamma Telescope. This project implements and compares multiple classification algorithms, from traditional machine learning models to neural networks.

## Overview

The MAGIC (Major Atmospheric Gamma Imaging Cherenkov) Telescope is a ground-based instrument for detecting high-energy gamma rays from astrophysical sources. The classification task distinguishes between gamma-ray signals (signal) and hadronic showers (background noise) based on imaging features of Cherenkov radiation patterns.

## Dataset

**Source:** UCI Machine Learning Repository  
**Citation:** Dua, D. and Graff, C. (2019). UCI Machine Learning Repository. Irvine, CA: University of California, School of Information and Computer Science.

**Donated by:** P. Savicky, Institute of Computer Science, AS of CR, Czech Republic

The dataset (`magic04.data`) contains 19,020 instances with 10 continuous features and 1 binary class label:

| Feature | Description |
|---------|-------------|
| fLength | Major axis of ellipse (mm) |
| fWidth | Minor axis of ellipse (mm) |
| fSize | 10-log of sum of content of all pixels (photons) |
| fConc | Ratio of sum of two highest pixels over fSize |
| fConc1 | Ratio of highest pixel over fSize |
| fAsym | Distance from highest pixel to center, projected onto major axis (mm) |
| fM3Long | 3rd root of third moment along major axis (mm) |
| fM3Trans | 3rd root of third moment along minor axis (mm) |
| fAlpha | Angle of major axis with vector to origin (deg) |
| fDist | Distance from origin to center of ellipse (mm) |
| class | g = gamma (signal), h = hadron (background) |

### Additional Data Files

- `california_housing_data*.csv` — California housing data from the 1990 US Census. More information: [Documentation](https://docs.google.com/document/d/e/2PACX-1vRhYtsvc5eOR2FWNCwaBiKL6suIOrxJig8LcSBbmCbyYsayia_DvPOOBlXZ4CAlQ5nlDD8kTaIDRwrN/pub)
- `mnist_*.csv` — Small sample of the MNIST handwritten digits database. Details: [MNIST Database](http://yann.lecun.com/exdb/mnist/)
- `anscombe.json` — [Anscombe's quartet](https://en.wikipedia.org/wiki/Anscombe%27s_quartet), originally described in Anscombe, F. J. (1973). "Graphs in Statistical Analysis". *American Statistician*, 27(1): 17–21. Prepared by the [vega_datasets library](https://github.com/altair-viz/vega_datasets).

## Requirements

```
numpy
pandas
matplotlib
scikit-learn
imbalanced-learn
tensorflow
```

Install dependencies:
```bash
pip install numpy pandas matplotlib scikit-learn imbalanced-learn tensorflow
```

## Project Structure

```
├── magic04.data          # Main dataset
├── classification.ipynb  # Main classification script
├── README.md
├── california_housing_data*.csv
├── mnist_*.csv
└── anscombe.json
```

## Methodology

### Data Preprocessing

1. **Label Encoding:** Binary conversion of class labels (gamma → 1, hadron → 0)
2. **Feature Visualization:** Histogram analysis comparing feature distributions between classes
3. **Data Splitting:** 60% training, 20% validation, 20% test
4. **Feature Scaling:** StandardScaler normalization for zero mean and unit variance
5. **Class Balancing:** RandomOverSampler applied to training data to address class imbalance

### Models Implemented

| Model | Library | Key Parameters |
|-------|---------|----------------|
| k-Nearest Neighbors | scikit-learn | n_neighbors=5 |
| Gaussian Naive Bayes | scikit-learn | Default |
| Logistic Regression | scikit-learn | Default |
| Support Vector Machine | scikit-learn | Default (RBF kernel) |
| Neural Network | TensorFlow/Keras | Grid search optimization |

### Neural Network Architecture

The neural network uses a fully connected architecture with hyperparameter tuning:

```
Input Layer → Dense(num_nodes, ReLU) → Dropout → Dense(num_nodes, ReLU) → Dropout → Dense(1, Sigmoid)
```

**Hyperparameter Search Grid:**
- Nodes: [16, 32, 64]
- Dropout probability: [0, 0.2]
- Learning rate: [0.01, 0.005, 0.001]
- Batch size: [32, 64, 128]
- Epochs: 100

The best model is selected based on minimum validation loss.

## Usage

```python
# Load and preprocess data
cols = ["fLength", "fWidth", "fSize", "fConc", "fConc1", 
        "fAsym", "fM3Long", "fM3Trans", "fAlpha", "fDist", "class"]
df = pd.read_csv("magic04.data", names=cols)
df["class"] = (df["class"] == "g").astype(int)

# Split and scale data
train, valid, test = np.split(df.sample(frac=1), [int(0.6*len(df)), int(0.8*len(df))])
train, X_train, y_train = scale_dataset(train, oversample=True)

# Train a model (example: kNN)
from sklearn.neighbors import KNeighborsClassifier
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train, y_train)

# Evaluate
from sklearn.metrics import classification_report
y_pred = knn_model.predict(X_test)
print(classification_report(y_test, y_pred))
```

## Evaluation

All models are evaluated using scikit-learn's `classification_report`, which provides:
- Precision
- Recall
- F1-score
- Support (class distribution)

The neural network training process is visualized with loss and accuracy curves for both training and validation sets.

## Results

Model performance varies based on the algorithm and hyperparameters. The neural network with grid search typically achieves strong results after finding optimal hyperparameters. Run the full script to compare all models on your specific data split.

## License

This project uses the MAGIC Gamma Telescope dataset from the UCI Machine Learning Repository. Please cite appropriately if used in academic work.

## References

1. Dua, D. and Graff, C. (2019). UCI Machine Learning Repository. University of California, Irvine. http://archive.ics.uci.edu/ml
2. Bock, R.K., et al. "Methods for multidimensional event classification: a case study using images from a Cherenkov gamma-ray telescope." Nuclear Instruments and Methods in Physics Research A, 516 (2004) 511-528.