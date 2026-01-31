import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix

def plot_activity_distribution(y):
    fig, ax = plt.subplots(figsize=(7,4))
    sns.countplot(x=y, ax=ax)
    ax.set_title("Activity Count Distribution")
    return fig

def plot_pca(X, y):
    X2 = PCA(n_components=2).fit_transform(X)
    fig, ax = plt.subplots(figsize=(6,6))
    scatter = ax.scatter(X2[:,0], X2[:,1], c=y, cmap='viridis', s=8)
    ax.set_title("PCA Projection of HAR Features")
    return fig

def plot_confusion(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title("Confusion Matrix")
    return fig
