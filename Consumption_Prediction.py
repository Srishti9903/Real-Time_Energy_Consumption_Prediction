
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
import joblib
import os

# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Real-Time Smart Building Energy Consumption Prediction",
    page_icon="⚡",
    layout="wide"
)

# --------------------------------
# 2. CUSTOM CSS
# --------------------------------

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
h1 {
    color: #17365D;
}
h2, h3 {
    color: #24527A;
}
[data-testid="stMetric"] {
    background-color: #ffffff;
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #e1e7ef;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------
# 3. FILE PATHS
# --------------------------------

DATA_PATH = "realtime_energy_consumption_100k.csv"

MODEL_PATH = "smart_building_energy_ann.keras"

PREPROCESSOR_PATH = "energy_preprocessor.pkl"

RESULT_PATH = "energy_prediction_results.csv"

METRICS_PATH = "model_evaluation_report.csv"


# --------------------------------
# 4. LOAD DATASET
# --------------------------------

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


# --------------------------------
# 5. LOAD TRAINED MODEL
# --------------------------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_resource
def load_preprocessor():
    return joblib.load(PREPROCESSOR_PATH)


# --------------------------------
# 6. LOAD PROJECT FILES
# --------------------------------

try:
    df = load_data()
    model = load_model()
    preprocessor = load_preprocessor()

except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.info(
        "Check that your dataset, ANN model "
        "and preprocessing file exist in the correct folders."
    )
    st.stop()


# --------------------------------
# 7. SIDEBAR
# --------------------------------

st.sidebar.title("⚡ Smart Building AI")

st.sidebar.write(
    "Energy Consumption Prediction System"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Dataset Explorer",
        "Data Visualization",
        "Model Performance",
        "Energy Prediction"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Developed using Python, "
    "TensorFlow and Streamlit."
)


# =================================
# PAGE 1: DASHBOARD
# =================================

if page == "Dashboard":

    st.title("⚡ Real-Time Smart Building Energy Consumption Prediction")

    st.write(
        "Artificial Neural Network based "
        "Energy Consumption Prediction"
    )

    st.markdown("---")

    # KPI CARDS

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Records",
            f"{len(df):,}"
        )

    with col2:
        st.metric(
            "Building Types",
            df["building_type"].nunique()
        )

    with col3:
        st.metric(
            "Average Energy",
            f"{df['energy_consumption_kwh'].mean():.2f} kWh"
        )

    with col4:
        st.metric(
            "Maximum Energy",
            f"{df['energy_consumption_kwh'].max():.2f} kWh"
        )

    st.markdown("---")

    st.subheader("Dataset Overview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.subheader("Building Type Distribution")

    building_count = df["building_type"].value_counts()

    st.bar_chart(building_count)

    st.subheader("Average Energy Consumption")

    energy = df.groupby(
        "building_type"
    )["energy_consumption_kwh"].mean()

    st.bar_chart(energy)


# =================================
# PAGE 2: DATASET EXPLORER
# =================================

elif page == "Dataset Explorer":

    st.title("Dataset Explorer")

    st.write(
        "Explore the smart building energy dataset."
    )

    st.subheader("Dataset Shape")

    st.write(df.shape)

    st.subheader("Dataset Information")

    st.write(
        pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isnull().sum().values
        })
    )

    st.subheader("Complete Dataset")

    st.dataframe(
        df,
        use_container_width=True
    )

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )

    st.subheader("Download Dataset")

    st.download_button(
        "Download CSV",
        df.to_csv(index=False),
        file_name="energy_dataset.csv",
        mime="text/csv"
    )


# =================================
# PAGE 3: DATA VISUALIZATION
# =================================

elif page == "Data Visualization":

    st.title("Energy Consumption Analysis")

    st.subheader("Energy Consumption Distribution")

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.histplot(
        df["energy_consumption_kwh"],
        kde=True,
        bins=40,
        ax=ax
    )

    ax.set_xlabel("Energy Consumption (kWh)")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Building Type Comparison")

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.barplot(
        data=df,
        x="building_type",
        y="energy_consumption_kwh",
        estimator="mean",
        ax=ax
    )

    ax.set_ylabel("Average Energy Consumption (kWh)")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Equipment Usage vs Energy Consumption")

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.scatterplot(
        data=df.sample(min(3000, len(df)), random_state=42),
        x="equipment_usage_kw",
        y="energy_consumption_kwh",
        hue="building_type",
        alpha=0.6,
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Correlation Heatmap")

    numeric_df = df.select_dtypes(
        include=np.number
    )

    fig, ax = plt.subplots(figsize=(11, 7))

    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)


# =================================
# PAGE 4: MODEL PERFORMANCE
# =================================

elif page == "Model Performance":

    st.title("ANN Model Performance")

    st.write(
        "Evaluation of the trained ANN regression model."
    )

    if os.path.exists(METRICS_PATH):

        metrics = pd.read_csv(METRICS_PATH)

        st.subheader("Evaluation Metrics")

        cols = st.columns(len(metrics))

        for col, (_, row) in zip(
            cols,
            metrics.iterrows()
        ):

            col.metric(
                str(row["Metric"]),
                f"{row['Value']:.4f}"
            )

    else:

        st.warning(
            "Evaluation report not found. "
            "Run the evaluation cell in Jupyter first."
        )

    st.subheader("Actual vs Predicted Energy")

    if os.path.exists(RESULT_PATH):

        results = pd.read_csv(RESULT_PATH)

        st.dataframe(
            results.head(20),
            use_container_width=True
        )

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.scatter(
            results["Actual Energy Consumption"],
            results["Predicted Energy Consumption"],
            alpha=0.5
        )

        minimum = min(
            results["Actual Energy Consumption"].min(),
            results["Predicted Energy Consumption"].min()
        )

        maximum = max(
            results["Actual Energy Consumption"].max(),
            results["Predicted Energy Consumption"].max()
        )

        ax.plot(
            [minimum, maximum],
            [minimum, maximum],
            "r--"
        )

        ax.set_xlabel("Actual Energy (kWh)")
        ax.set_ylabel("Predicted Energy (kWh)")

        st.pyplot(fig)
        plt.close(fig)

    else:

        st.warning(
            "Prediction results file not found."
        )


# =================================
# PAGE 5: ENERGY PREDICTION
# =================================

elif page == "Energy Prediction":

    st.title("⚡ Energy Consumption Prediction")

    st.write(
        "Enter building sensor details to predict "
        "energy consumption using the trained ANN model."
    )

    st.markdown("---")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            building_type = st.selectbox(
                "Building Type",
                [
                    "Residential",
                    "Commercial",
                    "Industrial",
                    "Educational"
                ]
            )

            temperature = st.number_input(
                "Ambient Temperature (°C)",
                min_value=8.0,
                max_value=40.0,
                value=25.0
            )

            humidity = st.number_input(
                "Humidity (%)",
                min_value=0.0,
                max_value=100.0,
                value=60.0
            )

            occupancy = st.number_input(
                "Occupancy Count",
                min_value=0,
                max_value=350,
                value=50
            )

            hvac = st.number_input(
                "HVAC Load (%)",
                min_value=0.0,
                max_value=100.0,
                value=45.0
            )

        with col2:

            lighting = st.number_input(
                "Lighting Level (%)",
                min_value=0.0,
                max_value=100.0,
                value=55.0
            )

            equipment = st.number_input(
                "Equipment Usage (kW)",
                min_value=0.0,
                value=35.0
            )

            voltage = st.number_input(
                "Grid Voltage (V)",
                min_value=200.0,
                max_value=250.0,
                value=230.0
            )

            hour = st.slider(
                "Hour of Day",
                0,
                23,
                14
            )

            day = st.selectbox(
                "Day of Week",
                list(range(7)),
                format_func=lambda x: [
                    "Monday",
                    "Tuesday",
                    "Wednesday",
                    "Thursday",
                    "Friday",
                    "Saturday",
                    "Sunday"
                ][x]
            )

        is_weekend = 1 if day >= 5 else 0

        submit = st.form_submit_button(
            "Predict Energy Consumption",
            use_container_width=True
        )

    if submit:

        input_data = pd.DataFrame({

            "building_type": [building_type],

            "ambient_temp_c": [temperature],

            "humidity_pct": [humidity],

            "occupancy_count": [occupancy],

            "hvac_load_pct": [hvac],

            "lighting_level_pct": [lighting],

            "equipment_usage_kw": [equipment],

            "grid_voltage_v": [voltage],

            "hour": [hour],

            "day_of_week": [day],

            "is_weekend": [is_weekend]

        })

        try:

            processed_data = preprocessor.transform(
                input_data
            )

            prediction = model.predict(
                processed_data,
                verbose=0
            )

            predicted_energy = float(
                prediction[0][0]
            )

            st.success(
                "Energy prediction completed!"
            )

            st.markdown("### Predicted Energy Consumption")

            st.metric(
                "Predicted Energy",
                f"{predicted_energy:.2f} kWh"
            )

            st.write("Input Sensor Details")

            st.dataframe(
                input_data,
                use_container_width=True
            )

        except Exception as e:

            st.error(
                f"Prediction error: {e}"
            )


# =================================
# FOOTER
# =================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:gray;">
    Smart Building Energy Consumption Prediction |
    Deep Learning ANN Project
    </div>
    """,
    unsafe_allow_html=True
)
