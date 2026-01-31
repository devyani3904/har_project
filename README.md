#  Human Activity Recognition (HAR) using Smartphones

This repository contains a **Human Activity Recognition (HAR)** system that classifies human activities using **smartphone accelerometer and gyroscope sensor data**.  
The project includes **data visualization, machine learning model training, evaluation, a web interface, and real-time activity prediction**.



##  Features

-  Dataset visualization (activity distribution & PCA projection)
-  Machine Learning model using **Random Forest**
-  Model evaluation with **confusion matrix & accuracy**
-  Upload sensor data for activity prediction
-  **Real-time HAR** using live smartphone sensor data
-  Interactive **Streamlit Web Application**



##  Activities Recognized

The model predicts the following human activities:

1. Walking  
2. Walking Upstairs  
3. Walking Downstairs  
4. Sitting  
5. Standing  
6. Laying  



##  Project Structure

```text
har_project/
│
├── app.py               # Streamlit web application
├── data_loader.py       # Dataset loading utilities
├── visualize.py         # Visualization functions (PCA, confusion matrix)
├── realtime.py          # Real-time HAR using UDP sensor data
├── har.py               # Model training & experimentation
├── har_model.pkl        # Trained Random Forest model
├── requirements.txt     # Project dependencies
└── README.md            # Project documentation



## Dataset

Dataset Name: UCI Human Activity Recognition Using Smartphones

Sensors Used: Accelerometer & Gyroscope

Window Size: 128 timesteps

Features: 561 engineered features (and raw IMU signals for real-time prediction)

Dataset link:
https://archive.ics.uci.edu/ml/datasets/human+activity+recognition+using+smartphones

## Technologies Used

Programming Language: Python

Libraries:

NumPy

Pandas

Scikit-learn

Matplotlib

Seaborn

Streamlit

Joblib

## How to Run the Project
1️⃣ Clone the Repository
git clone https://github.com/your-username/har_project.git
cd har_project

2️⃣ Install Dependencies
pip install -r requirements.txt

3️⃣ Run the Streamlit App
streamlit run app.py

## Streamlit App Modules
🔹 Dataset Visualization

Activity distribution plot

PCA projection of features

🔹 Model Testing

Confusion matrix

Accuracy calculation

🔹 Upload Prediction

Upload a .txt file containing a 128 × 9 IMU window

Get predicted activity

🔹 Real-Time HAR

Receives live sensor data via UDP

Predicts activity in real time

## Real-Time Sensor Data Format

Send UDP packets (port 5005) in JSON format:

{
  "ax": 0.1,
  "ay": 0.0,
  "az": 9.8,
  "gx": 0.01,
  "gy": 0.01,
  "gz": 0.02
}


You can use smartphone apps like Sensor Stream IMU+ to stream data.

## Model Performance

Algorithm: Random Forest Classifier

Accuracy: ~90%+ (varies with sampling)

Evaluation Metrics:

Accuracy

Confusion Matrix

Classification Report

## Applications

Fitness tracking

Smart healthcare monitoring

Activity-aware mobile applications

Human behavior analysis

IoT and wearable systems

## Author

Devyani Parate
Machine Learning & Data Analytics Enthusiast


