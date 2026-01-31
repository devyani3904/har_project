import streamlit as st
import numpy as np
from data_loader import load_har_dataset
from visualize import plot_activity_distribution, plot_pca, plot_confusion
from realtime import RealTimeHAR
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib

st.set_page_config(page_title="HAR Web App", layout="wide")

st.title("📱 Human Activity Recognition (HAR) Web App")
st.markdown("Using smartphone accelerometer + gyroscope data")

# ----------------------------
# Sidebar Navigation
# ----------------------------
page = st.sidebar.radio("Navigation", [
    "Dataset Visualization",
    "Model Testing",
    "Upload Prediction",
    "Real-Time HAR"
])

# Load dataset
try:
    X_train, X_test, y_train, y_test = load_har_dataset()
    # Sample smaller dataset for faster app loading
    sample_size = 2000
    X_train = X_train.sample(n=sample_size, random_state=42)
    y_train = y_train.loc[X_train.index]
    X_test = X_test.sample(n=min(500, len(X_test)), random_state=42)
    y_test = y_test.loc[X_test.index]
    st.sidebar.success("Dataset loaded successfully (sampled for speed)")
except Exception as e:
    st.sidebar.error(f"Error loading dataset: {e}")
    st.stop()

# Load or train model
try:
    model = joblib.load("har_model.pkl")
    st.sidebar.success("Model loaded from har_model.pkl")
except FileNotFoundError:
    st.sidebar.info("Training model... (this may take a minute)")
    try:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train_scaled, y_train)
        joblib.dump(model, "har_model.pkl")
        st.sidebar.success("Model trained and saved")
    except Exception as e:
        st.sidebar.error(f"Error training model: {e}")
        st.stop()
except Exception as e:
    st.sidebar.error(f"Error loading model: {e}")
    st.stop()

# -----------------------------------------
# 1. Dataset Visualization
# -----------------------------------------
if page == "Dataset Visualization":
    st.header("📊 Dataset Visualization")

    st.subheader("Activity Distribution")
    fig = plot_activity_distribution(y_train)
    st.pyplot(fig)

    st.subheader("PCA Projection")
    fig = plot_pca(X_train, y_train)
    st.pyplot(fig)

# -----------------------------------------
# 2. Model Testing (Confusion Matrix)
# -----------------------------------------
elif page == "Model Testing":
    st.header("🧪 Model Evaluation")

    # Simple example: Random Forest
    clf = RandomForestClassifier(n_estimators=200)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    st.subheader("Confusion Matrix")
    fig = plot_confusion(y_test, y_pred)
    st.pyplot(fig)

    accuracy = np.mean(y_pred == y_test)
    st.success(f"Accuracy: {accuracy:.2%}")

# -----------------------------------------
# 3. Upload Prediction
# -----------------------------------------
elif page == "Upload Prediction":
    st.header("📤 Upload Sensor Data for Prediction")

    uploaded = st.file_uploader("Upload a .txt file containing 128×9 IMU window")

    if uploaded:
        data = np.loadtxt(uploaded).reshape(1,128,9)
        pred = np.argmax(model.predict(data))
        st.success(f"Predicted Activity: {pred + 1}")

# -----------------------------------------
# 4. Real-Time HAR
# -----------------------------------------
elif page == "Real-Time HAR":
    st.header("📡 Real-Time Smartphone HAR")

    st.info("""
        Use a smartphone app (e.g., Sensor Stream IMU+)  
        Send UDP packets to port **5005** in JSON format:
        ```
        {"ax":0.1, "ay":0.0, "az":9.8,
         "gx":0.01, "gy":0.01, "gz":0.02}
        ```
    """)

    if st.button("Start Listening"):
        har = RealTimeHAR(model=model)

        st.write("Listening for IMU data...")

        placeholder = st.empty()

        while True:
            label = har.listen_step()
            if label is not None:
                placeholder.success(f"Activity: **{label + 1}**")

