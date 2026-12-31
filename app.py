
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from datetime import datetime
from sklearn.inspection import permutation_importance

from src.model import load_data, train_models, FEATURE_NAMES, get_feature_defaults


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AquaSense AI",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM DESIGN
# =========================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #071925;
        color: #e7f3fa;
    }

    [data-testid="stSidebar"] {
        background-color: #10212b;
        border-right: 1px solid #24404d;
    }

    .hero {
        background: linear-gradient(120deg, #075985, #0f766e);
        padding: 45px 25px;
        border-radius: 22px;
        text-align: center;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        font-size: 42px;
        margin-bottom: 12px;
    }

    .hero p {
        color: #d1e7f0;
        font-size: 20px;
        margin: 0;
    }

    .metric-card {
        background: linear-gradient(135deg, #123449, #102b3b);
        border: 1px solid #245064;
        padding: 22px;
        border-radius: 17px;
        min-height: 120px;
    }

    .metric-label {
        color: #b7d0df;
        font-size: 15px;
    }

    .metric-value {
        color: #e5f5ff;
        font-size: 30px;
        font-weight: 600;
        margin-top: 8px;
    }

    .info-card {
        background-color: #152b3a;
        border: 1px solid #294658;
        padding: 20px;
        border-radius: 15px;
        margin-bottom: 15px;
    }

    .section-title {
        color: #e5f4ff;
        font-size: 28px;
        font-weight: 700;
        margin-top: 15px;
        margin-bottom: 20px;
    }

    div[data-testid="stMetric"] {
        background-color: #123449;
        border: 1px solid #245064;
        padding: 18px;
        border-radius: 15px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# HERO SECTION
# =========================================================

def show_hero():

    st.markdown(
        """
        <div class="hero">
            <h1>🌊 AquaSense AI</h1>
            <p>
                Intelligent Water Quality Forecasting
                &amp; Analytics Platform
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# LOAD DATA AND TRAIN MODELS
# =========================================================

@st.cache_data(show_spinner="Loading water-quality dataset...")
def get_dataset():

    train_df, test_df = load_data()

    return train_df, test_df


@st.cache_resource(show_spinner="Training machine learning models...")
def get_trained_models():

    train_df, test_df = get_dataset()

    results = train_models(train_df, test_df)

    return results


try:

    train_df, test_df = get_dataset()

    results = get_trained_models()

except Exception as error:

    st.error("Unable to load the dataset or train the models.")

    st.exception(error)

    st.stop()


# =========================================================
# SELECT MODEL
# =========================================================

# Gradient Boosting was the best-performing model
# in the results previously observed for this project.

if "Gradient Boosting" in results:

    selected_model_name = "Gradient Boosting"

else:

    selected_model_name = min(
        results,
        key=lambda name: results[name]["mae"]
    )


selected_result = results[selected_model_name]
selected_model = selected_result["pipeline"]

feature_defaults = get_feature_defaults(train_df)


# =========================================================
# SESSION STATE
# =========================================================

if "prediction_history" not in st.session_state:

    st.session_state.prediction_history = []


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def metric_card(label, value):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def section_title(title):

    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True
    )


def get_model_table():

    rows = []

    for name, result in results.items():

        rows.append({
            "Model": name,
            "Test MAE": result["mae"],
            "Test RMSE": result["rmse"],
            "Test R²": result["r2"]
        })

    return pd.DataFrame(rows).sort_values("Test MAE")


def get_predictions():

    return selected_model.predict(
        test_df[FEATURE_NAMES]
    )


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.markdown(
    """
    <h2>🌊 AquaSense AI</h2>
    <p style="color:#a8c3d2;">Water Quality Intelligence</p>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()

st.sidebar.subheader("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Make Prediction",
        "Prediction History",
        "Model Validation",
        "About Project"
    ],
    label_visibility="collapsed"
)

st.sidebar.divider()

st.sidebar.subheader("Model Information")

st.sidebar.write(
    f"**Selected model:** {selected_model_name}"
)

st.sidebar.write(
    f"**Algorithms:** {len(results)}"
)

st.sidebar.write(
    f"**Features:** {len(FEATURE_NAMES)}"
)

st.sidebar.write(
    "**Monitoring locations:** 37"
)


# =========================================================
# DASHBOARD
# =========================================================

if page == "Dashboard":

    show_hero()

    st.warning(
        "Predictions are in normalized target units, not physical "
        "pH units. This model does not certify drinking-water safety."
    )

    section_title("📊 Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        metric_card(
            "Training records",
            f"{len(train_df):,}"
        )

    with col2:

        metric_card(
            "Testing records",
            f"{len(test_df):,}"
        )

    with col3:

        metric_card(
            "Input features",
            str(len(FEATURE_NAMES))
        )

    with col4:

        metric_card(
            "Monitoring locations",
            "37"
        )

    st.divider()

    section_title("⚙️ Model Performance")

    st.info(
        f"Selected model: **{selected_model_name}**"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Test MAE",
            f"{selected_result['mae']:.5f}"
        )

    with col2:

        st.metric(
            "Test RMSE",
            f"{selected_result['rmse']:.5f}"
        )

    with col3:

        st.metric(
            "Test R²",
            f"{selected_result['r2']:.5f}"
        )

    st.divider()

    section_title("📈 Model Comparison")

    model_table = get_model_table()

    st.dataframe(
        model_table,
        use_container_width=True,
        hide_index=True
    )

    fig = px.bar(
        model_table,
        x="Model",
        y="Test MAE",
        color="Model",
        title="Test Mean Absolute Error Comparison"
    )

    fig.update_layout(
        template="plotly_dark",
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    section_title("🔍 Prediction Overview")

    actual = test_df["target"].values
    predicted = get_predictions()

    comparison_df = pd.DataFrame({
        "Actual": actual,
        "Predicted": predicted
    })

    fig = px.scatter(
        comparison_df,
        x="Actual",
        y="Predicted",
        title="Actual vs Predicted Water Quality Target",
        opacity=0.6
    )

    minimum = min(actual.min(), predicted.min())
    maximum = max(actual.max(), predicted.max())

    fig.add_trace(
        go.Scatter(
            x=[minimum, maximum],
            y=[minimum, maximum],
            mode="lines",
            name="Perfect prediction",
            line=dict(
                color="#f4c542",
                dash="dash"
            )
        )
    )

    fig.update_layout(
        template="plotly_dark"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# =========================================================
# MAKE PREDICTION
# =========================================================

elif page == "Make Prediction":

    show_hero()

    section_title("💧 Water Quality Prediction")

    st.write(
        "Enter the 11 normalized water measurement values "
        "to estimate the next-day normalized water-quality target."
    )

    st.info(
        "Default values are the median values of the training dataset. "
        "Replace them with your own measurements."
    )

    with st.form("prediction_form"):

        st.subheader("Water Measurement Parameters")

        input_values = {}

        columns = st.columns(2)

        for index, feature in enumerate(FEATURE_NAMES):

            with columns[index % 2]:

                input_values[feature] = st.number_input(
                    feature,
                    value=float(feature_defaults[feature]),
                    format="%.6f",
                    key=f"input_{index}"
                )

        submitted = st.form_submit_button(
            "🔍 Predict Water Quality",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame(
            [input_values],
            columns=FEATURE_NAMES
        )

        prediction = float(
            selected_model.predict(input_df)[0]
        )

        st.success("Prediction completed successfully!")

        st.metric(
            "Predicted normalized water-quality target",
            f"{prediction:.6f}"
        )

        st.caption(
            "This is a model estimate in the dataset's normalized "
            "target units. It is not a direct drinking-water safety result."
        )

        history_record = {
            "Timestamp": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "Prediction": prediction,
            "Model": selected_model_name
        }

        history_record.update(input_values)

        st.session_state.prediction_history.append(
            history_record
        )

        st.info(
            "Your prediction has been saved in Prediction History."
        )


# =========================================================
# PREDICTION HISTORY
# =========================================================

elif page == "Prediction History":

    show_hero()

    section_title("📜 Prediction History")

    if len(st.session_state.prediction_history) == 0:

        st.info(
            "No predictions have been recorded yet. "
            "Go to Make Prediction to create your first prediction."
        )

    else:

        history_df = pd.DataFrame(
            st.session_state.prediction_history
        )

        col1, col2 = st.columns(2)

        with col1:

            metric_card(
                "Total predictions",
                str(len(history_df))
            )

        with col2:

            metric_card(
                "Latest prediction",
                f"{history_df.iloc[-1]['Prediction']:.6f}"
            )

        st.divider()

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Download Prediction History",
            data=csv_data,
            file_name="aquasense_prediction_history.csv",
            mime="text/csv",
            use_container_width=True
        )

        if st.button(
            "Clear Prediction History",
            type="secondary"
        ):

            st.session_state.prediction_history = []

            st.rerun()


# =========================================================
# MODEL VALIDATION
# =========================================================

elif page == "Model Validation":

    show_hero()

    section_title("🧪 Model Validation")

    st.write(
        "Evaluating the selected model using the independent test dataset."
    )

    actual = test_df["target"].values
    predicted = get_predictions()

    residuals = actual - predicted

    mae = selected_result["mae"]
    rmse = selected_result["rmse"]
    mean_residual = float(np.mean(residuals))

    col1, col2, col3 = st.columns(3)

    with col1:

        metric_card(
            "Test MAE",
            f"{mae:.5f}"
        )

    with col2:

        metric_card(
            "Test RMSE",
            f"{rmse:.5f}"
        )

    with col3:

        metric_card(
            "Mean Residual",
            f"{mean_residual:.5f}"
        )

    st.divider()

    section_title("Actual vs Predicted Values")

    validation_df = pd.DataFrame({
        "Actual": actual,
        "Predicted": predicted
    })

    fig = px.scatter(
        validation_df,
        x="Actual",
        y="Predicted",
        opacity=0.55,
        title="Actual vs Predicted Water Quality Target"
    )

    minimum = min(actual.min(), predicted.min())
    maximum = max(actual.max(), predicted.max())

    fig.add_trace(
        go.Scatter(
            x=[minimum, maximum],
            y=[minimum, maximum],
            mode="lines",
            name="Perfect prediction",
            line=dict(
                color="#f4c542",
                dash="dash",
                width=2
            )
        )
    )

    fig.update_layout(
        template="plotly_dark"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    section_title("Residual Analysis")

    residual_df = pd.DataFrame({
        "Residual": residuals
    })

    fig = px.histogram(
        residual_df,
        x="Residual",
        nbins=40,
        title="Distribution of Prediction Residuals"
    )

    fig.update_layout(
        template="plotly_dark"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Residual = Actual value − Predicted value. "
        "Values near zero indicate smaller prediction errors."
    )

    st.divider()

    section_title("Permutation Feature Importance")

    st.write(
        "This analysis measures how much prediction error increases "
        "when each input feature is randomly shuffled."
    )

    try:

        with st.spinner("Calculating feature importance..."):

            sample_size = min(1000, len(test_df))

            sample_df = test_df.sample(
                n=sample_size,
                random_state=42
            )

            importance = permutation_importance(
                selected_model,
                sample_df[FEATURE_NAMES],
                sample_df["target"],
                n_repeats=3,
                random_state=42,
                scoring="neg_mean_absolute_error",
                n_jobs=-1
            )

            importance_df = pd.DataFrame({
                "Feature": FEATURE_NAMES,
                "Importance": importance.importances_mean,
                "Standard Deviation": importance.importances_std
            }).sort_values(
                "Importance",
                ascending=True
            )

            fig = px.bar(
                importance_df,
                x="Importance",
                y="Feature",
                orientation="h",
                error_x="Standard Deviation",
                title="Permutation Feature Importance"
            )

            fig.update_layout(
                template="plotly_dark",
                xaxis_title="Increase in prediction error",
                yaxis_title="Water Quality Feature"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    except Exception as error:

        st.error(
            "Unable to calculate feature importance."
        )

        st.exception(error)


# =========================================================
# ABOUT PROJECT
# =========================================================

elif page == "About Project":

    show_hero()

    section_title("ℹ️ About AquaSense AI")

    st.subheader("Project Description")

    st.write(
        """
        AquaSense AI is a machine-learning-based water-quality
        forecasting application. It uses historical measurements
        from multiple monitoring locations to estimate a
        next-day normalized water-quality target.
        """
    )

    st.subheader("Project Objectives")

    st.markdown(
        """
        - Analyze historical water-quality measurements.
        - Apply machine learning to water-quality forecasting.
        - Compare different regression algorithms.
        - Evaluate model performance using independent test data.
        - Identify important water-quality parameters.
        - Provide an interactive prediction interface.
        """
    )

    st.divider()

    st.subheader("Machine Learning Algorithms")

    st.markdown(
        """
        1. Ridge Regression
        2. Random Forest Regressor
        3. Extra Trees Regressor
        4. HistGradientBoosting Regressor
        """
    )

    st.divider()

    st.subheader("Input Features")

    for index, feature in enumerate(FEATURE_NAMES, start=1):

        st.write(f"{index}. {feature}")

    st.divider()

    st.subheader("Technology Stack")

    st.markdown(
        """
        - **Programming:** Python
        - **Data Processing:** NumPy and Pandas
        - **Machine Learning:** Scikit-learn
        - **Interface:** Streamlit
        - **Visualization:** Plotly
        - **Dataset Format:** MATLAB MAT file
        """
    )

    st.divider()

    st.subheader("Important Limitations")

    st.warning(
        """
        The application estimates a normalized dataset target.
        It does not directly measure physical water-quality values,
        certify drinking-water safety, or replace laboratory testing.
        """
    )

    st.info(
        f"Currently selected model: {selected_model_name}"
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#9bb7c7; padding:15px;">
        🌊 <b>AquaSense AI</b> |
        Intelligent Water Quality Forecasting Platform
        <br>
        Built using Python, Machine Learning and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
