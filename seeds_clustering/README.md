# Wheat Seeds Clustering Analysis

A machine learning project for clustering wheat seed varieties using K-Means algorithm based on geometric kernel measurements. This project implements unsupervised learning techniques to discover natural groupings in seed morphology data.

## Overview

Quality assessment and variety classification of wheat seeds is a critical task in agricultural production and food processing. Traditional manual inspection is time-consuming and subjective, making automated classification methods increasingly valuable. The geometric properties of wheat kernels — such as area, perimeter, and compactness — provide measurable characteristics that can distinguish between different wheat varieties.

This project applies K-Means clustering to wheat seed measurements, comparing algorithm-discovered clusters with known variety labels. The analysis explores both low-dimensional (2 features) and high-dimensional (all 7 features) clustering approaches to understand how geometric properties relate to wheat variety classification.

## Dataset

**Source:** UCI Machine Learning Repository  
**Original Data:** Institute of Agrophysics, Polish Academy of Sciences, Lublin  
**Donated by:** Małgorzata Charytanowicz, Jerzy Niewczas, Piotr Kulczycki, Piotr A. Kowalski, Szymon Łukasik, Sławomir Żak  
**Citation:** Dua, D. and Graff, C. (2019). UCI Machine Learning Repository. Irvine, CA: University of California, School of Information and Computer Science.

The dataset (`seeds_dataset.txt`) contains measurements of geometrical properties of wheat kernels from three different varieties. The dataset includes 210 instances (70 per variety) with 7 continuous features:

| Feature | Description |
|---------|-------------|
| `area` | Area of the kernel (mm²) |
| `perimeter` | Perimeter of the kernel (mm) |
| `compactness` | Compactness, calculated as 4πA/P² |
| `length` | Length of the kernel (mm) |
| `width` | Width of the kernel (mm) |
| `asymmetry` | Asymmetry coefficient |
| `groove` | Length of kernel groove (mm) |
| `class` | Wheat variety: 1 = Kama, 2 = Rosa, 3 = Canadian |

### Measurement Method

All geometric parameters were measured using a soft X-ray imaging technique. The images were processed to extract high-quality visualizations of the internal kernel structure, enabling precise measurement of the seven geometric features.

### Additional Data Files

- `california_housing_data*.csv` — California housing data from the 1990 US Census. More information: [Documentation](https://docs.google.com/document/d/e/2PACX-1vRhYtsvc5eOR2FWNCwaBiKL6suIOrxJig8LcSBbmCbyYsayia_DvPOOBlXZ4CAlQ5nlDD8kTaIDRwrN/pub)
- `mnist_*.csv` — Small sample of the MNIST handwritten digits database. Details: [MNIST Database](http://yann.lecun.com/exdb/mnist/)
- `anscombe.json` — [Anscombe's quartet](https://en.wikipedia.org/wiki/Anscombe%27s_quartet), originally described in Anscombe, F. J. (1973). "Graphs in Statistical Analysis". *American Statistician*, 27(1): 17–21. Prepared by the [vega_datasets library](https://github.com/altair-viz/vega_datasets).

## Requirements

```
numpy
pandas
matplotlib
seaborn
scikit-learn
```

## Project Structure

```
├── seeds_dataset.txt       # Main dataset (whitespace-separated)
├── seeds_clustering.ipynb  # Main clustering script
├── README.md
├── california_housing_data*.csv
├── mnist_*.csv
└── anscombe.json
```

## Methodology

### Exploratory Data Analysis

1. **Data Loading:** Import dataset with whitespace separator and manual column naming
2. **Pairwise Visualization:** Generate scatter plots for all feature pairs (21 combinations) colored by original class labels
3. **Pattern Discovery:** Identify visually separable feature combinations for clustering

### Clustering Approach

1. **Feature Selection:** Test clustering on selected feature pairs and full feature set
2. **Algorithm:** K-Means clustering with k=3 (matching known variety count)
3. **Comparison:** Visual comparison of K-Means clusters vs. original class labels
4. **Dimensionality Analysis:** Compare 2D vs 7D clustering results

### Models Implemented

| Model | Library | Configuration | Features Used |
|-------|---------|---------------|---------------|
| K-Means (2D) | scikit-learn | n_clusters=3 | compactness, asymmetry |
| K-Means (7D) | scikit-learn | n_clusters=3 | All 7 features |

### Clustering Pipeline

```
Data Loading → Feature Selection → K-Means Fit → Label Assignment → Visualization → Comparison
```

## Usage

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

# Load dataset
cols = ["area", "perimeter", "compactness", "length", "width", "asymmetry", "groove", "class"]
df = pd.read_csv("seeds_dataset.txt", names=cols, sep="\s+")

# Exploratory visualization: pairwise scatter plots
for i in range(len(cols)-1):
    for j in range(i+1, len(cols)-1):
        sns.scatterplot(x=cols[i], y=cols[j], data=df, hue='class')
        plt.show()

# 2D Clustering (compactness vs asymmetry)
x, y = "compactness", "asymmetry"
X_2d = df[[x, y]].values
kmeans_2d = KMeans(n_clusters=3).fit(X_2d)

# Visualize 2D clustering results
cluster_df = pd.DataFrame(np.hstack((X_2d, kmeans_2d.labels_.reshape(-1, 1))), 
                          columns=[x, y, "class"])
sns.scatterplot(x=x, y=y, hue='class', data=cluster_df)
plt.title("K-Means Clusters (2D)")
plt.show()

# 7D Clustering (all features)
X_full = df[cols[:-1]].values
kmeans_full = KMeans(n_clusters=3).fit(X_full)

# Compare with original labels
cluster_df_full = pd.DataFrame(np.hstack((X_full, kmeans_full.labels_.reshape(-1, 1))), 
                               columns=df.columns)
sns.scatterplot(x=x, y=y, hue='class', data=cluster_df_full)
plt.title("K-Means Clusters (7D)")
plt.show()
```

## Evaluation

Since this is an unsupervised learning task with known ground truth labels, evaluation can be performed using:

- **Visual Comparison:** Overlay K-Means clusters with original class labels on scatter plots
- **Cluster Purity:** Measure how well clusters align with true variety labels
- **Adjusted Rand Index (ARI):** Quantify similarity between predicted and true labels

```python
from sklearn.metrics import adjusted_rand_score

ari_2d = adjusted_rand_score(df['class'], kmeans_2d.labels_)
ari_full = adjusted_rand_score(df['class'], kmeans_full.labels_)
print(f"ARI (2D): {ari_2d:.4f}")
print(f"ARI (7D): {ari_full:.4f}")
```

### Visualizations Generated

- Pairwise scatter plots: All 21 feature combinations colored by variety
- 2D clustering: Compactness vs Asymmetry with K-Means labels
- 7D clustering: Same visualization projected to 2D for comparison
- Ground truth comparison: Original class labels for reference

## Results

The K-Means algorithm successfully identifies natural groupings in the wheat seed data. Key observations:

- **2D Clustering:** Using compactness and asymmetry provides reasonable separation but may miss patterns visible in other dimensions
- **7D Clustering:** Utilizing all features typically improves cluster alignment with true variety labels
- **Variety Separability:** Some wheat varieties (e.g., Canadian) show more distinct geometric properties than others

Run the full script to generate visualizations and compare clustering performance across different feature configurations.

## License

This project uses the Seeds dataset from the UCI Machine Learning Repository. Please cite appropriately if used in academic work.

## References

1. Dua, D. and Graff, C. (2019). UCI Machine Learning Repository. University of California, Irvine. http://archive.ics.uci.edu/ml
2. Charytanowicz, M., Niewczas, J., Kulczycki, P., Kowalski, P.A., Łukasik, S., and Żak, S. (2010). "A Complete Gradient Clustering Algorithm for Features Analysis of X-ray Images." Information Technologies in Biomedicine, Springer-Verlag, Berlin-Heidelberg, 15-24.
3. UCI Machine Learning Repository. Seeds Dataset. https://archive.ics.uci.edu/ml/datasets/seeds
