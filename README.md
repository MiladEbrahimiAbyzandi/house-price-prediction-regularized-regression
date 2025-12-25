# 🏠 House Price Prediction with Regularized Regression

**Course:** DATA 6100 — Introduction to Data Science  
**Author:** Milad Ebrahimi Abyazandi  
**Type:** University Project 1 (Applied Statistical Learning)

---

## 📌 Project Overview

This project develops a **predictive model for residential house prices** using a dataset with 82 variables, including a mix of numeric and categorical features, substantial missing values, and several extreme observations.

The primary goal was to balance **predictive accuracy with interpretability**, applying principled methods of **data preprocessing**, **feature engineering**, and **model selection** guided by statistical reasoning and domain expertise.

---

## 🧠 Key Questions

- How should missing values be handled when they represent absence rather than noise?  
- Which categorical variables genuinely behave as ordinal features?  
- Does transforming the target variable improve model performance and assumptions?  
- How do different regularization methods trade off bias and variance?

---

## 📊 Data Description

- **Target variable:** `SalePrice`  
- **Predictors:** 82 housing-related features (numeric & categorical)

### Challenges
- Extensive missingness  
- High-cardinality categorical variables  
- Outliers and skewed distributions  

---

## 🧹 Data Preprocessing

### Variable Type Corrections
Several variables required reinterpretation:

- `MSSubClass`: treated as **categorical**, not numeric.  
- `OverallQual` and `OverallCond`: treated as **ordinal** features.  
- Of 19 ordinal candidates, only 5 showed clear monotonic relationships with the target:
  - `OverallQual`
  - `ExterQual`
  - `BsmtQual`
  - `KitchenQual`
  - `GarageFinish`

Only these five were encoded ordinally; all others were treated as nominal.

### Missing Value Treatment (Context-Aware)

Missing values were handled based on context, not convenience:

| Feature Group | Treatment |
|----------------|------------|
| `LotFrontage` | Imputed using neighborhood median |
| `Alley`, `Basement`, `Garage`, `Pool`, `Fence`, etc. | Missing = absence (e.g., `NoBasement`, `NoGarage`) |
| `MasVnrType` / `MasVnrArea` | Filled with `None` / `0` |
| `Electrical` | Single missing value imputed with mode |

### Outlier Handling

- IQR method applied across numeric features.  
- Each observation counted for number of outlier flags.  
- Only rows flagged as outliers in **≥4 features** were removed.  
- Result: **41 extreme observations removed**, preserving legitimate high-value properties.

### Feature Scaling
Scaling implemented within model pipelines (to prevent data leakage):

- **Scaler:** `RobustScaler`  
- Motivation:
  - Handles right-skewed distributions  
  - Less sensitive to outliers

---

## 🧪 Feature Engineering

Four new features were created using domain knowledge:

| Feature | Definition |
|----------|-------------|
| `TotalSF` | Total square footage (basement + first + second floor) |
| `TotalBath` | Weighted total bathrooms (half baths = 0.5) |
| `HouseAge` | Years since construction |
| `RemodAge` | Years since last remodel |

These engineered variables enhance structural and temporal insights.

---

## 🧠 Modeling Strategy

### Target Transformation

- Target variable `SalePrice` exhibited **right skewness**.  
- Models trained on both original and **log-transformed targets**.  
- Log transformation improved linearity and homoscedasticity.

### Models Evaluated

Eight models were trained in total:

| Model Type | Target | Description |
|-------------|---------|-------------|
| Forward Selection Regression | SalePrice / log(SalePrice) | Stepwise feature inclusion |
| Ridge Regression | SalePrice / log(SalePrice) | L2 penalty |
| Lasso Regression | SalePrice / log(SalePrice) | L1 penalty |
| Elastic Net Regression | SalePrice / log(SalePrice) | Combination of L1 + L2 |

### Hyperparameter Tuning
- **Forward Selection:** 5-fold cross-validation via `mlxtend`.  
- **Ridge, Lasso, Elastic Net:** grid search (`GridSearchCV`, cv=5).  
- Alpha and `l1_ratio` tuned jointly for Elastic Net.

---

## 📈 Model Performance

### Effect of Log Transformation

| Model Variant | RMSE (Test Set) |
|----------------|----------------|
| Raw target | ~20,000–22,000 |
| Log target | ~17,800–20,800 |

- RMSE of 0.10 on the log scale ≈ **10% prediction error**  
  (e.g., ±\$18,000 for a \$180,000 home).

### Final Model Selection

🏆 **Best Model:** Elastic Net Regression (log-transformed target)  
**Test RMSE:** 17,822  

- Best balance of bias and variance  
- Superior generalization vs. Ridge and Lasso  

### Performance Note 
According to instructor feedback, this was the strongest performance observed on this dataset across all offerings of the course to date and was awarded a bonus evaluation.

---

## ⚖️ Overfitting vs Underfitting Analysis

Ridge regression retrained with varied α (0.001 → 1000):

| Alpha | Observation |
|--------|--------------|
| Small α | Overfitting (large train–validation gap) |
| Large α | Underfitting (high error on both train/test) |
| Optimal α ≈ 14 | Matches tuned model |

This clearly demonstrates the **U-shaped error curve** predicted by theory.

---

## 🔍 Key Takeaways

- Context-aware preprocessing yields interpretable, stable models  
- Log-transforming skewed targets enhances linear assumptions  
- Elastic Net offers a robust bias–variance compromise  
- Regularization directly controls overfitting and underfitting  

---

## 🚧 Limitations & Future Work

- Linear models cannot fully capture nonlinear interactions  
- Tree-based or boosting models (e.g., XGBoost, LightGBM) could improve accuracy  
- Further feature interactions or polynomial terms might enhance performance  

---

## ▶️ How to Run

1. **Install dependencies**

`pip install -r requirements.txt`


2. **Open the main notebook**

`notebooks/Assignment_1.ipynb`

---

## ⭐ Project Context

This project was part of **graduate-level coursework (DATA 6100)** and focuses on:

- Statistical rigor  
- Model interpretability  
- Sound, principle-driven decisions (not production deployment)

---

**Author:** Milad Ebrahimi Abyazandi  
**University of Guelph — Master of Data Science**
