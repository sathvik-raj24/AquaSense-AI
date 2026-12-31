# AquaSense AI 🌊

**AI-powered next-day water-quality forecasting and screening dashboard.**

## 🚀 Live Demo

[Launch AquaSense AI](https://aquasense-intelligence.streamlit.app/)

## Overview

AquaSense AI is an educational machine-learning application that estimates a next-day pH-related target using historical water-quality measurements.

It provides an interactive dashboard for entering 11 normalized measurement features, reviewing model performance and exploring predictions.

> **Important:** Predictions are in normalized dataset units, not physical pH units. This application does not certify drinking-water safety.

## Application Screenshots

### 1. Dashboard
![AquaSense AI Dashboard](screenshots/dashboard.png)

### 2. Water Quality Prediction
![Make Prediction](screenshots/prediction.png)

### 3. Model Validation
![Model Validation](screenshots/model-validation.png)

### 4. Prediction History
![Prediction History](screenshots/prediction-history.png)

## Key Features

- Interactive Streamlit dashboard.
- Next-day water-quality target estimation.
- Comparison of four machine-learning algorithms.
- Model evaluation using MAE, RMSE and R².
- Prediction history within the current session.
- Model validation and feature-importance views.
- Automatic dataset retrieval from UCI.

## Machine Learning Models

1. Ridge Regression
2. Random Forest
3. Extra Trees
4. Histogram-based Gradient Boosting

### Model Evaluation

Results from the local `python train.py` run:

| Model | Validation MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| Gradient Boosting | 0.00759 | 0.00636 | 0.01118 | 0.85575 |
| Extra Trees | 0.00777 | 0.00651 | 0.01134 | 0.85152 |
| Random Forest | 0.00785 | 0.00657 | 0.01149 | 0.84756 |
| Ridge Regression | 0.00889 | 0.00721 | 0.01246 | 0.82075 |

These results apply to the dataset and evaluation split used in this project.

## Technology Stack

- Python
- NumPy and pandas
- SciPy
- scikit-learn
- Streamlit
- Plotly
- UCI Machine Learning Repository

## Dataset and Attribution

**UCI Water Quality Prediction Dataset**

https://archive.ics.uci.edu/dataset/733/water+quality+prediction-1

Licence: Creative Commons Attribution 4.0 International (CC BY 4.0).

Associated publication:

Liang Zhao, Olga Gkountouna, and Dieter Pfoser (2019). Spatial Auto-regressive Dependency Interpretable Learning Based on Spatial Topological Constraints. ACM Transactions on Spatial Algorithms and Systems, 5(3), Article 19.

https://doi.org/10.1145/3339823

The raw dataset is not stored in this GitHub repository. The application retrieves it from UCI when needed.

## Run Locally

Clone the repository:

```bash
git clone https://github.com/sathvik-raj24/AquaSense-AI.git
cd AquaSense-AI
```

Create a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the models:

```bash
python train.py
```

Run the application:

```bash
streamlit run app.py
```

Run tests:

```bash
pytest -q
```

See [SETUP_GUIDE.md](SETUP_GUIDE.md) for complete instructions.

## Project Structure

```text
AquaSense-AI/
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── SETUP_GUIDE.md
├── src/
│   ├── __init__.py
│   ├── alerts.py
│   └── model.py
├── tests/
│   ├── test_alerts.py
│   └── test_model.py
└── data/
```

## Limitations

- Predictions are normalized target estimates, not calibrated physical pH readings.
- pH alone cannot establish drinking-water safety.
- The dataset is based on monitoring locations in Georgia, USA.
- Performance on other regions and unseen conditions is not guaranteed.
- Prediction history is temporary and stored in session state.
- This is an educational forecasting application, not a certified water-safety system.

## Author

**Sathvik Raj T G**

GitHub: https://github.com/sathvik-raj24
