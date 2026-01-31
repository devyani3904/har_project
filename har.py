import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
import os

print("Starting Human Activity Recognition with Random Forest...")
...
DATASET = r"C:\Users\Admin\Downloads\human+activity+recognition+using+smartphones"

# Use the provided 561-feature dataset instead:
X_train = pd.read_csv(os.path.join(DATASET, "train", "X_train.txt"), sep=r'\s+', header=None)
X_test  = pd.read_csv(os.path.join(DATASET, "test", "X_test.txt"),  sep=r'\s+', header=None)

y_train = pd.read_csv(os.path.join(DATASET, "train", "y_train.txt"), header=None)[0]
y_test  = pd.read_csv(os.path.join(DATASET, "test", "y_test.txt"),  header=None)[0]

# Sample a smaller subset for faster execution
sample_size = 1000
X_train = X_train.sample(n=sample_size, random_state=42)
y_train = y_train.loc[X_train.index]
X_test = X_test.sample(n=min(500, len(X_test)), random_state=42)
y_test = y_test.loc[X_test.index]

# --------------------------------------------------------
# Preprocess Data
# --------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --------------------------------------------------------
# Train Model
# --------------------------------------------------------
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# --------------------------------------------------------
# Predict and Evaluate
# --------------------------------------------------------
y_pred = model.predict(X_test_scaled)

print("Classification Report:")
print(classification_report(y_test, y_pred))
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# --------------------------------------------------------
# Load raw inertial signals (128 timesteps x 9 signals)
# --------------------------------------------------------
def load_signal_group(group):
    signals = []
    for signal in group:
        signals.append(load_signals(signal))
    return np.transpose(np.array(signals), (1, 2, 0))   # (samples, timesteps, channels)

# List of 9 inertial signals
INPUT_SIGNALS = [
    "body_acc_x_", "body_acc_y_", "body_acc_z_",
    "body_gyro_x_", "body_gyro_y_", "body_gyro_z_",
    "total_acc_x_", "total_acc_y_", "total_acc_z_"
]

TRAIN = [f"UCI HAR Dataset/train/Inertial Signals/{s}train.txt" for s in INPUT_SIGNALS]
TEST  = [f"UCI HAR Dataset/test/Inertial Signals/{s}test.txt" for s in INPUT_SIGNALS]

X_train = load_signal_group(TRAIN)
X_test  = load_signal_group(TEST)

y_train = load_labels("UCI HAR Dataset/train/y_train.txt") - 1
y_test  = load_labels("UCI HAR Dataset/test/y_test.txt") - 1

y_train_cat = to_categorical(y_train)
y_test_cat  = to_categorical(y_test)

# --------------------------------------------------------
# LSTM Model
# --------------------------------------------------------
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(128, 9)),
    Dropout(0.5),
    LSTM(32),
    Dropout(0.3),
    Dense(6, activation='softmax')
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

# --------------------------------------------------------
# Train
# --------------------------------------------------------
history = model.fit(X_train, y_train_cat, epochs=20, batch_size=64,
                    validation_split=0.2, verbose=1)

# --------------------------------------------------------
# Evaluate
# --------------------------------------------------------
loss, acc = model.evaluate(X_test, y_test_cat)
print("Test Accuracy:", acc)

# -----------------------------
# 1. Activity distribution
# -----------------------------
plt.figure(figsize=(10,4))
sns.countplot(x=y_train)
plt.title("Training Activity Count")
plt.show()

plt.figure(figsize=(10,4))
sns.countplot(x=y_test)
plt.title("Test Activity Count")
plt.show()

# -----------------------------
# 2. PCA projection (train)
# -----------------------------
pca = PCA(n_components=2)
X2 = pca.fit_transform(X_train)

plt.figure(figsize=(6,6))
plt.scatter(X2[:,0], X2[:,1], c=y_train, cmap='viridis', s=8)
plt.title("PCA Projection of Training Data")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.colorbar()
plt.show()

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
import seaborn as sns
import numpy as np

clf = RandomForestClassifier(n_estimators=200)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=[1,2,3,4,5,6],
            yticklabels=[1,2,3,4,5,6])
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix - Random Forest")
plt.show()

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# Convert to PyTorch tensors
X_train_t = torch.tensor(X_train, dtype=torch.float32)
X_test_t  = torch.tensor(X_test, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)
y_test_t  = torch.tensor(y_test, dtype=torch.long)

train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=64, shuffle=True)
test_loader  = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=64)

# -----------------------------
# CNN + LSTM Model
# -----------------------------
class CNN_LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(9, 64, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        self.lstm = nn.LSTM(128, 64, batch_first=True)
        self.fc = nn.Linear(64, 6)

    def forward(self, x):
        x = x.permute(0,2,1)          # (batch, channels, timesteps)
        x = self.cnn(x)
        x = x.permute(0,2,1)          # (batch, seq, features)
        _, (h, _) = self.lstm(x)
        return self.fc(h[-1])
    
model = CNN_LSTM()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# -----------------------------
# Training
# -----------------------------
for epoch in range(10):
    model.train()
    for xb, yb in train_loader:
        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1} | Loss: {loss.item():.4f}")

# -----------------------------
# Evaluation
# -----------------------------
model.eval()
correct = total = 0
with torch.no_grad():
    for xb, yb in test_loader:
        pred = model(xb)
        correct += (pred.argmax(1) == yb).sum().item()
        total += yb.size(0)

print("PyTorch CNN-LSTM Accuracy:", correct / total)