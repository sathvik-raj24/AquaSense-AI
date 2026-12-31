
import numpy as np
import pandas as pd
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from scipy.io import loadmat

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor
)

from sklearn.linear_model import Ridge

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


FEATURE_NAMES = [
    "Specific conductance maximum",
    "pH maximum",
    "pH minimum",
    "Specific conductance minimum",
    "Specific conductance mean",
    "Dissolved oxygen maximum",
    "Dissolved oxygen mean",
    "Dissolved oxygen minimum",
    "Water temperature mean",
    "Water temperature minimum",
    "Water temperature maximum"
]



def load_data():

    dataset_path = Path("data/raw/water_dataset.mat")

    if dataset_path.exists():

        # Use the local dataset when available
        data = loadmat(
            str(dataset_path),
            simplify_cells=True
        )

    else:

        # Download the official UCI dataset
        dataset_url = (
            "https://archive.ics.uci.edu/static/public/733/"
            "water%2Bquality%2Bprediction-1.zip"
        )

        try:
            with urlopen(dataset_url, timeout=60) as response:
                zip_content = response.read()

            with ZipFile(BytesIO(zip_content)) as archive:

                mat_files = [
                    name for name in archive.namelist()
                    if name.endswith("water_dataset.mat")
                ]

                if not mat_files:
                    raise FileNotFoundError(
                        "water_dataset.mat was not found in the UCI archive."
                    )

                mat_content = archive.read(mat_files[0])

                data = loadmat(
                    BytesIO(mat_content),
                    simplify_cells=True
                )

        except Exception as error:
            raise RuntimeError(
                "Unable to download the water-quality dataset "
                "from UCI. Check the deployment internet connection."
            ) from error

    X_train = data["X_tr"]
    X_test = data["X_te"]

    y_train = data["Y_tr"]
    y_test = data["Y_te"]

    def prepare_table(X, y):

        rows = []

        for day in range(len(X)):

            daily_features = np.asarray(X[day])
            daily_targets = np.asarray(y[:, day])

            for location in range(daily_features.shape[0]):

                row = daily_features[location].tolist()
                row.append(float(daily_targets[location]))

                rows.append(row)

        columns = FEATURE_NAMES + ["target"]

        return pd.DataFrame(rows, columns=columns)

    train_df = prepare_table(X_train, y_train)
    test_df = prepare_table(X_test, y_test)

    return train_df, test_df

    def prepare_table(X, y):

        rows = []

        for day in range(len(X)):

            daily_features = np.asarray(X[day])
            daily_targets = np.asarray(y[:, day])

            for location in range(daily_features.shape[0]):

                row = daily_features[location].tolist()

                row.append(
                    float(daily_targets[location])
                )

                rows.append(row)

        columns = FEATURE_NAMES + ["target"]

        return pd.DataFrame(
            rows,
            columns=columns
        )

    train_df = prepare_table(X_train, y_train)
    test_df = prepare_table(X_test, y_test)

    return train_df, test_df


def create_models():

    return {

        "Ridge Regression": Ridge(
            alpha=1.0
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            min_samples_leaf=2,
            n_jobs=-1
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=200,
            random_state=42,
            min_samples_leaf=2,
            n_jobs=-1
        ),

        "Gradient Boosting": HistGradientBoostingRegressor(
            random_state=42
        )
    }


def create_pipeline(model):

    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "model",
            model
        )
    ])


def train_models(train_df, test_df):

    # ==========================================
    # 1. PREPARE DATA
    # ==========================================

    X = train_df[FEATURE_NAMES]
    y = train_df["target"]

    X_test = test_df[FEATURE_NAMES]
    y_test = test_df["target"]

    # ==========================================
    # 2. CHRONOLOGICAL VALIDATION SPLIT
    # ==========================================

    split_index = int(len(train_df) * 0.80)

    X_train = X.iloc[:split_index]
    y_train = y.iloc[:split_index]

    X_validation = X.iloc[split_index:]
    y_validation = y.iloc[split_index:]

    print(
        "Training observations:",
        len(X_train)
    )

    print(
        "Validation observations:",
        len(X_validation)
    )

    # ==========================================
    # 3. TRAIN AND SELECT MODELS
    # ==========================================

    models = create_models()

    results = {}

    for name, model in models.items():

        # Train only on the earlier observations
        selection_pipeline = create_pipeline(model)

        selection_pipeline.fit(
            X_train,
            y_train
        )

        # Evaluate on later validation observations
        validation_predictions = (
            selection_pipeline.predict(X_validation)
        )

        validation_mae = mean_absolute_error(
            y_validation,
            validation_predictions
        )

        # ======================================
        # 4. RETRAIN ON COMPLETE TRAINING DATA
        # ======================================

        final_pipeline = create_pipeline(model)

        final_pipeline.fit(
            X,
            y
        )

        # ======================================
        # 5. FINAL TEST EVALUATION
        # ======================================

        test_predictions = final_pipeline.predict(
            X_test
        )

        test_mae = mean_absolute_error(
            y_test,
            test_predictions
        )

        test_rmse = np.sqrt(
            mean_squared_error(
                y_test,
                test_predictions
            )
        )

        test_r2 = r2_score(
            y_test,
            test_predictions
        )

        results[name] = {

            # Model trained on complete training data
            "pipeline": final_pipeline,

            # Model used for validation and explainability
            "selection_pipeline": selection_pipeline,

            # Validation performance for model selection
            "validation_mae": validation_mae,

            # Final test performance
            "mae": test_mae,
            "rmse": test_rmse,
            "r2": test_r2,

            # Validation data for feature importance
            "validation_X": X_validation,
            "validation_y": y_validation
        }

    return results


def get_feature_defaults(train_df):

    return (
        train_df[FEATURE_NAMES]
        .median()
        .to_dict()
    )
