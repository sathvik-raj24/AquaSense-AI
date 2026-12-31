# AquaSense AI 🌊

Next-day water pH forecasting and screening alerts using Python, scikit-learn and Streamlit.

## Features
- Fetches UCI water-quality dataset 733.
- Compares Ridge Regression, Random Forest, Extra Trees and Histogram Gradient Boosting.
- Reports MAE, RMSE and R² on a held-out random split.
- Interactive next-day pH estimate from 11 measurements.
- Cautious screening messages.

## Dataset and attribution
Zhao, L. (2019). *Water Quality Prediction* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.1145/3339823  
Dataset: https://archive.ics.uci.edu/dataset/733/water+quality+prediction-1  
Licence: Creative Commons Attribution 4.0 International (CC BY 4.0).

## Limitations
The dataset has 705 observations from 36 monitoring sites in Georgia, USA. It predicts next-day pH, not overall drinking-water potability. It is not a representative survey of Indian water sources. A pH estimate alone cannot establish water safety. The random split is a baseline; site-held-out and time-ordered evaluation should be explored before making generalisation claims.

## Run
See [SETUP_GUIDE.md](SETUP_GUIDE.md).
