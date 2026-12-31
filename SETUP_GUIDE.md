# AquaSense AI — Setup and Installation Guide

## 1. Project Requirements

- Python 3.12 (recommended)
- Internet connection for downloading the UCI dataset
- Git
- Web browser
- Windows, Linux or macOS

## 2. Get the Source Code

Clone the GitHub repository:

```bash
git clone https://github.com/sathvik-raj24/AquaSense-AI.git
cd AquaSense-AI
```

Alternatively, download the repository as a ZIP file and extract it.

## 3. Create a Virtual Environment

**Windows PowerShell:**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

## 4. Install Dependencies

Upgrade pip and install the required packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Dataset

AquaSense AI uses the Water Quality Prediction Dataset (UCI Machine Learning Repository, Dataset ID: 733).

Dataset URL:
https://archive.ics.uci.edu/dataset/733/water+quality+prediction-1

The project downloads the dataset automatically when the local dataset file is unavailable. An internet connection is required.

No API key is required.

## 6. Train the Machine Learning Models

Run:

```bash
python train.py
```

The training process evaluates four machine learning models:

- Ridge Regression
- Random Forest
- Extra Trees
- HistGradientBoosting

The script displays the evaluation metrics, including MAE, RMSE and R².

Use the actual output from your training run when reporting model performance.

## 7. Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal, normally:

http://localhost:8501

## 8. Run Automated Tests

Execute:

```bash
python -m pytest -v
```

The tests check dataset loading, feature validation, model training, prediction outputs and screening alerts.

## 9. Free Deployment — Streamlit Community Cloud

1. Push the project to your public GitHub repository.
2. Visit https://share.streamlit.io/.
3. Sign in using GitHub.
4. Create a new application.
5. Select the AquaSense-AI repository.
6. Select the `main` branch.
7. Set the main application file to `app.py`.
8. Deploy the application.
9. Test the deployed application.

Live application:

https://aquasense-intelligence.streamlit.app/

No paid API key or cloud billing account is required for this deployment route. Free-tier availability and limits may change.

## 10. GitHub Actions — Automated Testing

The repository includes a GitHub Actions workflow at:

`.github/workflows/tests.yml`

It automatically executes the test suite when code is pushed to the `main` branch or a pull request targets that branch.

Check the workflow results under the GitHub repository's Actions tab.

## 11. Troubleshooting

**Module not found:**
Activate the virtual environment and reinstall dependencies.

**Dataset download failure:**
Check your internet connection and try again.

**Application takes time to load:**
The application may need to download the dataset and train models during startup.

**Pytest import error:**
Run tests from the project root using:

```powershell
python -m pytest -v
```

**Streamlit deployment failure:**
Check the deployment logs, Python version and dependency compatibility.

## 12. Reproducibility

For reproducible experiments:

- Use the same dataset version.
- Record Python and library versions.
- Keep the configured random seed (`random_state=42`) where applicable.
- Record the training date.
- Preserve the actual evaluation metrics.
- Avoid changing the test dataset during model development.

## 13. Important Limitations and Safety

AquaSense AI is an educational water-quality forecasting and screening application.

- The model predicts a normalized next-day pH target.
- Predictions should not be interpreted directly as physical pH readings.
- The application does not certify drinking-water safety.
- Model performance may vary across locations and datasets.
- Actual water-quality decisions require appropriate laboratory testing and applicable standards.

## 14. Project Repository

GitHub:
https://github.com/sathvik-raj24/AquaSense-AI

Live Demo:
https://aquasense-intelligence.streamlit.app/