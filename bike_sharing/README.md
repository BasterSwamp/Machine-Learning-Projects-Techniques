# Seoul Bike Sharing Demand Prediction

A machine learning project comparing Linear Regression and Neural Network approaches for predicting bike rental demand in Seoul, South Korea. This project implements and compares multiple regression techniques, from simple linear models to deep neural networks.

## Overview

Bike sharing systems have become an essential part of urban transportation infrastructure worldwide. Seoul's public bike sharing system, "Ddareungi" (따릉이), launched in 2015, has grown to become one of Asia's largest bike-sharing networks. Accurate demand prediction is crucial for efficient bike redistribution, station capacity planning, and service optimization.

This project analyzes weather and environmental factors to predict the number of bikes rented at noon, helping understand how conditions like temperature, humidity, and precipitation influence bike rental patterns. The regression task compares traditional statistical methods with modern deep learning approaches.

## Dataset

**Source:** UCI Machine Learning Repository  
**Original Data:** [Seoul Open Data Portal](http://data.seoul.go.kr)  
**Citation:** Dua, D. and Graff, C. (2019). UCI Machine Learning Repository. Irvine, CA: University of California, School of Information and Computer Science.

The dataset (`SeoulBikeData.csv`) contains hourly bike rental data with weather information. After filtering for noon observations, the dataset includes approximately 365 instances with 6 continuous features and 1 target variable:

| Feature | Description |
|---------|-------------|
| `temp` | Temperature (°C) |
| `humidity` | Humidity (%) |
| `dew_pt_temp` | Dew point temperature (°C) |
| `radiation` | Solar radiation (MJ/m²) |
| `rain` | Rainfall (mm) |
| `snow` | Snowfall (cm) |
| `bike_count` | Target variable — Number of bikes rented at noon |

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
imbalanced-learn
tensorflow
```
## Project Structure

```
├── SeoulBikeData.csv       # Main dataset
├── bike_prediction.ipynb   # Main regression script
├── README.md
├── california_housing_data*.csv
├── mnist_*.csv
└── anscombe.json
```

## Methodology

### Data Preprocessing

1. **Column Selection:** Removed `Date`, `Holiday`, `Seasons` columns
2. **Binary Encoding:** Converted `functional` column to binary (Yes → 1, No → 0)
3. **Time Filtering:** Selected only noon observations (hour == 12)
4. **Feature Dropping:** Removed low-impact features (`wind`, `visibility`, `functional`)
5. **Feature Visualization:** Scatter plot analysis comparing each feature vs bike count
6. **Data Splitting:** 60% training, 20% validation, 20% test (randomized)

### Models Implemented

| Model | Library | Key Parameters |
|-------|---------|----------------|
| Simple Linear Regression | scikit-learn | Single feature (temp) |
| Multiple Linear Regression | scikit-learn | All 6 features |
| Neural Network (Single) | TensorFlow/Keras | 3×Dense(32), temp only |
| Neural Network (Multi) | TensorFlow/Keras | 2×Dense(32), all features |

### Neural Network Architecture

**Single Feature Model (Temperature):**
```
Input → Normalization → Dense(32, ReLU) → Dense(32, ReLU) → Dense(32, ReLU) → Dense(1)
```

**Multi-Feature Model (All 6 features):**
```
Input(6) → Normalization → Dense(32, ReLU) → Dense(32, ReLU) → Dense(1)
```

**Training Configuration:**
- Optimizer: Adam
- Learning rate: 0.001 (NN) / 0.1 (simple NN)
- Loss function: Mean Squared Error
- Epochs: 100–1000
- Validation: Early comparison via val_loss monitoring

## Usage

```python
# Load and preprocess data
dataset_cols = ["bike_count", "hour", "temp", "humidity", "wind", 
                "visibility", "dew_pt_temp", "radiation", "rain", "snow", "functional"]
df = pd.read_csv("SeoulBikeData.csv", encoding="ISO-8859-1").drop(["Date", "Holiday", "Seasons"], axis=1)
df.columns = dataset_cols
df["functional"] = (df["functional"] == "Yes").astype(int)
df = df[df["hour"] == 12].drop(["hour", "wind", "visibility", "functional"], axis=1)

# Split data
train, val, test = np.split(df.sample(frac=1), [int(0.6*len(df)), int(0.8*len(df))])

# Extract features and target
def get_xy(dataframe, y_label, x_labels=None):
    if x_labels is None:
        x = dataframe[[c for c in dataframe.columns if c != y_label]].values
    else:
        x = dataframe[x_labels].values
    y = dataframe[y_label].values.reshape(-1, 1)
    return x, y

X_train, y_train = get_xy(train, "bike_count")
X_test, y_test = get_xy(test, "bike_count")

# Train Linear Regression
from sklearn.linear_model import LinearRegression
reg = LinearRegression()
reg.fit(X_train, y_train)
print(f"R² Score: {reg.score(X_test, y_test):.4f}")

# Train Neural Network
model = tf.keras.Sequential([
    tf.keras.layers.Normalization(input_shape=(6,), axis=-1),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1)
])
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='mean_squared_error')
history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=100, verbose=0)
```

## Evaluation

Models are evaluated using the following metrics:

- **R² Score** — Coefficient of determination for Linear Regression models
- **Mean Squared Error (MSE)** — Primary metric for comparing all models

```python
def MSE(y_pred, y_real):
    return (np.square(y_pred - y_real)).mean()
```

### Visualizations Generated

- Scatter plots: Each feature vs bike count (exploratory analysis)
- Regression fit lines: Linear model predictions overlaid on data
- Loss curves: Training and validation MSE across epochs
- Prediction comparison: Scatter plot of actual vs predicted values for both approaches

## Results

Model performance comparison is based on test set MSE. The neural network with multiple features typically outperforms simple linear regression due to its ability to capture non-linear relationships between weather conditions and bike demand. Run the full script to compare all models on your specific data split.

## License

This project uses publicly available data from the UCI Machine Learning Repository and Seoul Open Data Portal. Please cite appropriately if used in academic work.

## References

1. Dua, D. and Graff, C. (2019). UCI Machine Learning Repository. University of California, Irvine. http://archive.ics.uci.edu/ml
2. Seoul Open Data Portal. Seoul Bike Sharing Demand Data. http://data.seoul.go.kr
3. Sathishkumar V E, Jangwoo Park, and Yongyun Cho. "Using data mining techniques for bike sharing demand prediction in metropolitan city." Computer Communications, 153 (2020): 353-366.