# Stock Market Classification & Model Comparison

This project performs exploratory data analysis (EDA) and builds a binary classification pipeline on stock market data (`stock_data.csv`). It compares **Logistic Regression** and **K-Nearest Neighbors (KNN)** to determine which model achieves higher accuracy in predicting the binary target variable (`Target`) using market prices, technical indicators, sentiment metrics, and macroeconomic features.

## Dataset Overview

The dataset (`stock_data.csv`) contains **10,000 rows** and **13 columns** with **no missing values**[cite: 1]. All feature columns are normalized floats (`0.0` to `1.0`), and the target column is binary (`0` or `1`)[cite: 1].

### Features
* **Price & Volume:** `Open`, `Close`, `High`, `Low`, `Volume`
* **Technical Indicators:** `RSI`, `MACD`, `Bollinger_Upper`, `Bollinger_Lower`
* **Sentiment & Macroeconomic Factors:** `Sentiment_Score`, `GDP_Growth`, `Inflation_Rate`
* **Target Variable:** `Target` (binary classification label; class mean is `0.0595`, indicating ~5.95% positive class instances)[cite: 1]

### Summary Statistics
* **Null Values:** `0` across all 13 columns
* **Data Types:** 12 `float64` feature columns, 1 `int64` target column
* **Memory Usage:** ~1.0 MB[cite: 1]

## Tech Stack & Libraries

* **Data Manipulation:** `numpy`, `pandas`
* **Visualization:** `matplotlib`, `seaborn`
* **Machine Learning:** `scikit-learn`
  * Preprocessing & Splitting: `train_test_split`, `StandardScaler`
  * Models: `LogisticRegression`, `KNeighborsClassifier`
  * Evaluation: `metrics`, `ConfusionMatrixDisplay`[cite: 1]

## Workflow
1. **Library Imports:** Load data science, plotting, and `scikit-learn` classification modules.
2. **Data Loading:** Read `stock_data.csv` into a Pandas DataFrame.
3. **Initial Inspection:** Check shape (`(10000, 13)`), column data types, missing values, and descriptive statistics[cite: 1].
4. **Visualization & Model Comparison:** Explore feature distributions, scale the data with `StandardScaler`, train both Logistic Regression and KNN classifiers, and compare their performance using accuracy metrics and confusion matrices to identify the more accurate model.

## Model Comparison & Results

Both **Logistic Regression** and **K-Nearest Neighbors (KNN)** were evaluated on the validation set across five key classification metrics[cite: 2]:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.9900** | **0.8571** | **1.0000** | **0.9231** | **1.0000** |
| KNN | 0.9700 | 0.8571 | 0.6000 | 0.7059 | 0.9762[cite: 2] |

![Logistic Regression vs KNN](model_comparison.png)

### Key Takeaways
* **Winner:** **Logistic Regression** outperformed KNN across every metric (tying only on Precision at `0.8571`).
* **Imbalanced Class Handling:** Because the positive class makes up only ~5.95% of the dataset, **Recall** and **F1-Score** are especially important—Logistic Regression achieved a perfect `1.0000` Recall compared to KNN's `0.6000`, meaning it caught all positive instances without missing any.
* **Overall Accuracy:** Logistic Regression achieved **99.0% accuracy** with a perfect **1.0000 ROC-AUC**, making it the clear choice for this dataset[cite: 2].

## Getting Started

### 1. Clone the repository
```bash
git clone [https://github.com/](https://github.com/)<your-username>/stock-market-classification.git
cd stock-market-classification
```

### 2. Install dependencies
```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### 3. Run the notebook
Ensure `stock_data.csv` is in the same directory as the notebook, then launch Jupyter:
```bash
jupyter notebook
```

## License
This project is open source and available under the [MIT License](LICENSE).
```
