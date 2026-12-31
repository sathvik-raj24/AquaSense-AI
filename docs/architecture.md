# AquaSense AI – System Architecture

## 1. Project Overview

AquaSense AI is a machine-learning-based water quality forecasting platform. It uses historical water-quality measurements to estimate the next-day normalized water-quality target.

## 2. System Architecture

```mermaid
flowchart TD
    A["UCI Water Quality Dataset"] --> B["Data Loading"]
    B --> C["Data Preprocessing"]
    C --> D["Training and Validation Split"]
    D --> E["Model Training"]

    E --> F["Random Forest"]
    E --> G["Extra Trees"]
    E --> H["HistGradientBoosting"]
    E --> I["Ridge Regression"]

    F --> J["Model Evaluation"]
    G --> J
    H --> J
    I --> J

    J --> K["Selected Model"]
    K --> L["Streamlit Web Application"]

    L --> M["11 Normalized Input Measurements"]
    M --> N["Next-Day Prediction"]
    N --> O["Prediction Result"]
    O --> P["Prediction History"]
```

## 3. Architecture Components

### Data Source
The project uses the Water Quality Prediction Dataset from the UCI Machine Learning Repository.

### Data Preprocessing
The dataset is loaded and organized into input features and the target variable. The model pipeline also handles missing input values.

### Machine Learning
Four algorithms are trained and evaluated:

- Random Forest
- Extra Trees
- HistGradientBoosting
- Ridge Regression

### Model Evaluation
Models are evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

### Web Application
The Streamlit interface provides:

- Dashboard
- Water Quality Prediction
- Prediction History
- Model Validation
- About Project

## 4. Prediction Workflow

1. User opens the AquaSense AI application.
2. User enters 11 normalized water measurement values.
3. Input values are passed to the selected trained model.
4. The model estimates the next-day normalized target.
5. The result is displayed in the application.
6. The prediction can be viewed in prediction history.

## 5. Important Limitation

The model predicts a normalized target value, not an actual pH measurement. It is an experimental forecasting and screening tool and does not certify drinking-water safety.