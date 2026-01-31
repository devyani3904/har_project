import numpy as np
import pandas as pd

def load_har_dataset(path=r"C:\Users\Admin\Downloads\human+activity+recognition+using+smartphones/"):
    X_train = pd.read_csv(path + "train/X_train.txt", sep=r'\s+', header=None)
    X_test  = pd.read_csv(path + "test/X_test.txt",  sep=r'\s+', header=None)
    y_train = pd.read_csv(path + "train/y_train.txt", header=None)[0]
    y_test  = pd.read_csv(path + "test/y_test.txt",  header=None)[0]
    return X_train, X_test, y_train, y_test

def load_raw_signals(signals_list, prefix="UCI HAR Dataset/"):
    def load_signal(fp):
        with open(fp, 'r') as f:
            return np.array([[float(x) for x in row.split()] for row in f])
    data = [load_signal(prefix + fp) for fp in signals_list]
    return np.transpose(np.array(data), (1, 2, 0))
