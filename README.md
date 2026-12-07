# Skincare & Body Care Retail Price Benchmarking: ML & Deep Learning Study

**Author:** Ndeye Ndiaye (Solo)  
**Course:** CISB 60 – Machine Learning and Deep Learning (Fall 2026)  
**Business Context:** Body Butter Lady

---

## Project Overview & Business Problem

Body Butter Lady needs a data-driven way to benchmark a new moisturizer against comparable products before setting its retail price (`price_usd`). This project investigates whether a machine learning or deep learning model can estimate listed prices in US dollars from a product's **ingredient list** and **size/volume**.

To build a stronger training sample across moisturizing formulations, the project pulls from four categories:
* Body lotions and oils
* Hand and foot creams
* Facial moisturizers and oils
* Night creams

Because **body products** (body lotions/oils and hand/foot creams) sit closest to Body Butter Lady's core line, they are evaluated in a dedicated test-set slice alongside the full moisturizer dataset.

---

## Dataset

* **Source:** Kaggle — *Sephora Products and Skincare Reviews* (`product_info.csv`)
* **Target Variable:** `price_usd` (listed retail price in USD)
* **Key Inputs & Engineered Features:**
  * **Ingredients:** Cleaned `ingredients` text vectorized with `TfidfVectorizer` (fitted strictly on the training split to prevent data leakage).
  * **Size & Volume:** Container size parsed into ounces (`volume_oz`, converting `mL` and `g` to approximate ounces when needed), transformed via `log1p` (`log_volume_oz`) and scaled (`StandardScaler`), plus `price_per_oz` for exploratory unit-price analysis.
  * **Slice Indicator:** `is_body_product` flag isolating body lotions/oils and hand/foot creams for dedicated evaluation.

---

## Methodology & Models

1. **Exploratory Data Analysis (EDA) & Preprocessing:**
   * Filter to target moisturizer and body care categories, parse container volume, clean ingredient strings, and inspect price distributions and price-per-ounce patterns.
   * Split data into training and testing sets (`80/20`) and fit preprocessing transformers (`TfidfVectorizer`, median volume imputation, and `StandardScaler`) exclusively on the training set.
2. **Machine Learning Model (`KNeighborsRegressor`):**
   * Predicts continuous retail prices based on similarity in the combined ingredient TF-IDF and scaled volume feature space.
3. **Deep Learning Model (`tf.keras` Multi-Layer Perceptron):**
   * Sequential dense neural network with `ReLU` hidden layers, `Dropout` regularization, and a linear output layer trained with MSE loss, `Adam`, and `EarlyStopping` on validation loss.
4. **Hyperparameter Tuning & Optimization:**
   * Tunes `KNeighborsRegressor` (`n_neighbors`, `weights`, and distance `metric`) via cross-validation (`GridSearchCV`) and compares baseline vs. tuned metrics (`MAE`, `RMSE`, and `R²`) across both all test products and the body-products slice.

---

## Repository Contents

* `CISB_60_Body_Butter_Lady_Pricing.ipynb` — Completed Jupyter/Colab notebook with Markdown documentation, EDA plots, KNN model, Keras MLP model, hyperparameter tuning, and outputs saved.
* `product_info.csv` — Dataset used for modeling (or download instructions if kept outside Git due to file size).
* `README.md` — Project summary, dataset notes, modeling workflow, and setup instructions.

---

## Installation & Usage

```bash
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow