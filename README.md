
# Stock Market Classification & Exploratory Data Analysis

This project performs exploratory data analysis (EDA) and prepares a binary classification pipeline on stock market data (`stock_data.csv`). It includes market price data, technical indicators, sentiment metrics, and macroeconomic features to predict a binary target variable (`Target`).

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

## Getting Started

### 1. Clone the repository
```bash
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
cd <your-repo-name>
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

## Current Workflow
1. **Library Imports:** Load data science, plotting, and `scikit-learn` classification modules.
2. **Data Loading:** Read `stock_data.csv` into a Pandas DataFrame.
3. **Initial Inspection:** Check shape (`(10000, 13)`), column data types, missing values, and descriptive statistics[cite: 1].
4. **Visualization & Modeling (In Progress):** Feature distributions, scaling, and training/evaluating Logistic Regression and KNN classifiers.

## License
This project is open source and available under the [MIT License](LICENSE).
```

---

If you'd like this generated as a downloadable `README.md` file or want to add the evaluation metrics from the rest of your notebook, just let me know.
