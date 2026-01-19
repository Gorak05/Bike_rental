# PRCP-1018: Bike Rental Demand Prediction

## Project Overview

This project focuses on predicting daily bike rental demand using historical data integrated with environmental and seasonal factors. The primary goal is to develop robust machine learning models to help a bike-sharing company anticipate future demand, enabling optimal fleet management, maintenance scheduling, and operational planning.

The analysis utilizes both daily (`day.csv`) and hourly (`hour.csv`) datasets to build a comprehensive understanding of rental patterns before implementing and comparing multiple regression algorithms.

## 🚀 Key Features & Models

| Component | Description |
| :--- | :--- |
| **Target Variable** | `cnt` (Total count of bike rentals) |
| **Key Predictors** | `temp` (Normalized Temperature), `atemp` (Feeling Temperature), `hum` (Humidity), `windspeed`, `season`, `weathersit`, `holiday`, `workingday`, `yr` (Year), `mnth` (Month), `weekday` (Day of Week) |
| **Models Evaluated** | Linear Regression, Random Forest Regressor, Gradient Boosting Regressor |
| **Best Model** | **Tuned Gradient Boosting Regressor** |
| **Final Performance** | $\text{RMSE} \approx 615 \quad | \quad R^2 \approx 0.91$ |

---

## 🔬 Exploratory Data Analysis (EDA) Insights

The initial analysis of the data revealed critical patterns influencing bike rental demand:

*   **Yearly Trend:** A clear **upward trend** in rentals from 2011 to 2012 was observed, suggesting increasing system adoption and growing popularity.
*   **Seasonal Impact:** Rental counts peak significantly in **Summer (season 3)** and drop to their lowest in Winter (season 1).
*   **Weather Conditions:**
    *   **Clear weather (`weathersit`=1)** correlates strongly with the highest rental counts.
    *   **Heavy rain, snow, or fog (`weathersit`=4)** drastically reduces demand, demonstrating weather's direct operational impact.
*   **Temperature Correlation:** Both `temp` (normalized temperature) and `atemp` (normalized feeling temperature) show a **strong positive correlation** (up to $\sim 0.63$) with total rental counts.
*   **User Behavior (Hourly Data):**
    *   **Working Days:** Exhibit **two distinct peak periods** (8-9 AM and 5-6 PM), characteristic of daily commutes.
    *   **Weekends/Holidays:** Show a **single, spread-out peak** during midday, indicating leisure-based usage.
*   **User Segmentation:** **Registered users** contribute the vast majority of the total rental count, highlighting the importance of understanding and retaining this user base.

## ⚙️ Modeling & Technical Approach

The daily bike rental prediction task (Task 2) was executed using a structured machine learning pipeline:

### Data Preprocessing
1.  **Feature Selection:** The `casual` and `registered` columns were **excluded** from the feature set to prevent data leakage, as they directly sum up to the target variable (`cnt`). Time-based features were engineered from `dteday`.
2.  **Pipeline Implementation:** An `sklearn.pipeline.Pipeline` combined a `ColumnTransformer` for preprocessing with the regressor model.
3.  **Encoding & Scaling:**
    *   **Categorical Features** (`season`, `yr`, `mnth`, `holiday`, `weekday`, `weathersit`) were transformed using **One-Hot Encoding**.
    *   **Numerical Features** (`temp`, `atemp`, `hum`, `windspeed`) were scaled using **StandardScaler**.

### Model Comparison
Three diverse regression models were trained and evaluated on a test set (20% of the data):

| Model | MSE | RMSE | R-squared ($R^2$) |
| :--- | :--- | :--- | :--- |
| Linear Regression | 634,351 | 796.46 | 0.84 |
| Random Forest Regressor | 475,286 | 689.41 | 0.88 |
| **Gradient Boosting Regressor (Untuned)** | **410,258** | **640.51** | **0.90** |

### Hyperparameter Tuning
The best performing model, the **Gradient Boosting Regressor**, was fine-tuned using `GridSearchCV` with a 5-fold cross-validation strategy to optimize performance and prevent overfitting:

| Parameter | Best Value |
| :--- | :--- |
| `learning_rate` | 0.05 |
| `max_depth` | 4 |
| `n_estimators` | 300 |

### Final Tuned Model Performance

The tuning process resulted in a significant improvement in accuracy and model fit:

| Metric | Untuned Performance | **Tuned Performance** | Improvement |
| :--- | :--- | :--- | :--- |
| **RMSE** | 640.51 | **614.65** | $\downarrow 25.86$ |
| **R-squared ($R^2$)** | 0.90 | **0.91** | $\uparrow 0.01$ |

The Tuned Gradient Boosting Regressor explains **$\approx 91\%$** of the variance in daily bike rental counts, providing a highly reliable tool for operational forecasting. Residual analysis confirmed a largely random, normally distributed error pattern, indicating a robust model fit.

## 🛠️ Installation and Setup

This project requires a standard Python data science environment.

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-link>
    cd bike-rental-prediction
    ```

2.  **Install dependencies:**
    The core libraries used are `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, and `xgboost`.
    ```bash
    pip install pandas numpy matplotlib seaborn scikit-learn xgboost
    ```

3.  **Run the analysis:**
    The entire analysis, including EDA, model comparison, and tuning, is contained within the Jupyter Notebook.
    ```bash
    jupyter notebook "Bike Rental.ipynb"
    ```

## ⏭️ Next Steps (Future Work)

1.  **Hourly Prediction Model:** Extend the modeling to the `hour.csv` dataset to provide high-resolution forecasts, which is critical for real-time fleet rebalancing.
2.  **Time Series Validation:** Implement proper **TimeSeriesSplit** cross-validation instead of standard KFold to ensure the model's robustness against time-dependent data leakage.
3.  **Feature Importance:** Extract and visualize feature importance from the Gradient Boosting model to provide deeper business insights into which factors are the strongest predictors of demand.
4.  **Exogenous Variables:** Integrate external data sources like more detailed weather forecasts or event calendars (e.g., major sports events, concerts) to potentially boost predictive accuracy further.
