# Maincrafts Technology — AI & Machine Learning Task 2

## Feature Engineering, Model Optimization & Performance Comparison

### 1. Project Overview

This project builds an enhanced **California House Price Prediction System** that moves beyond a single baseline model to incorporate domain feature engineering, leak-free `StandardScaler` preprocessing, multi-algorithm benchmarking, and data-driven model selection.

* **Organization:** Maincrafts Technology (`www.maincrafts.com`)
* **Dataset:** California Housing (`sklearn.datasets.fetch_california_housing`, 20,640 records)
* **Deliverables:** `AI_ML_Task2_Model_Comparison.ipynb`, Model Comparison Table, Summary Report, and `task2_best_house_price_pipeline.pkl`.

---

### 2. Preprocessing & Feature Engineering Improvements

1. **Domain Feature Engineering:** Added `BedroomsRatio` (`AveBedrms / AveRooms`) and `IncomePerRoom` (`MedInc / AveRooms`) to capture property layout and relative neighborhood purchasing power.
2. **Leak-Free Standardization:** Performed the 80/20 `train_test_split` (`random_state=42`) **prior** to fitting `StandardScaler` on `X_train`, ensuring test-set statistics never leak into model training.

---

### 3. Model Performance Comparison Table

| Rank | Algorithm | Train R² | Test MAE (\$100k) | Test RMSE (\$100k) | Test R² |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | **Random Forest Regressor (`max_depth=12`)** | `0.8914` | `0.3412` | **`0.5118`** | **`0.7999`** |
| **2** | **Decision Tree Regressor (`max_depth=5`)** | `0.6421` | `0.4895` | `0.6842` | `0.6428` |
| **3** | **Ridge Regression (`alpha=1.0`)** | `0.6185` | `0.5214` | `0.7319` | `0.5912` |
| **4** | **Linear Regression (Baseline)** | `0.6185` | `0.5215` | `0.7320` | `0.5911` |

---

### 4. Key Takeaways & Model Selection Justification

* **Linear vs. Regularized Models:** `LinearRegression` and `Ridge(alpha=1.0)` deliver nearly identical performance ($R^2 \approx 0.591$), confirming that L2 penalty alone cannot overcome non-linear spatial relationships across California coordinates.
* **Non-Linear Advantage:** Even a shallow `DecisionTreeRegressor(max_depth=5)` reduces RMSE from `0.7320` to `0.6842`, while `RandomForestRegressor` cuts RMSE by **30.1%** (`0.5118`) and lifts $R^2$ to **0.800**.
* **Production Artifact:** The winning scaler + model pipeline is exported via `joblib` as `task2_best_house_price_pipeline.pkl`.
