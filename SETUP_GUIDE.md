# AquaSense AI — Setup Guide

## Requirements
Python 3.10+, internet connection for fetching the UCI dataset, and a browser.

## Get the code
```bash
git clone <YOUR_REPOSITORY_URL>
cd AquaSense_AI
```
Or extract the downloaded ZIP and open a terminal in that folder.

## Virtual environment
Windows PowerShell:
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```
macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

## Install
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Dataset
The project fetches UCI dataset 733 through `ucimlrepo`; no API key is required. Internet is required.
https://archive.ics.uci.edu/dataset/733/water+quality+prediction-1

## Train and inspect metrics
```bash
python train.py
```
Record the actual metrics printed by your run. Do not invent or copy unverified performance numbers into the report.

## Run the app
```bash
streamlit run app.py
```
Open the local URL shown in the terminal, normally http://localhost:8501.

## Tests
```bash
pytest -q
```

## Free deployment: Streamlit Community Cloud
1. Push the project to a public GitHub repository.
2. Sign in at https://share.streamlit.io/ using GitHub.
3. Create an app and select the repository, branch and `app.py`.
4. Deploy and test the live URL.
5. Add the URL to README.
No paid API key or cloud billing account is required for this route. Free-tier availability and limits can change.

## Troubleshooting
- Missing module: activate `.venv`, then reinstall requirements.
- Dataset fetch fails: check internet and retry.
- Slow first load: the app downloads the dataset and trains models on startup.
- Pytest import error: run pytest from the project root.

## Reproducibility
The training split uses `random_state=42`. Record your Python/library versions, run date and actual output metrics.

## Safety
This is an educational pH forecasting demonstration, not a drinking-water safety determination. Use suitable laboratory testing and applicable local standards for actual decisions.
