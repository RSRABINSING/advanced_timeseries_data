import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def load_data(path="data.csv"):
    df = pd.read_csv(path)
    return df.values

def create_sequences(data, input_len=30, output_len=5):
    X, y = [], []
    for i in range(len(data) - input_len - output_len):
        X.append(data[i : i + input_len])
        y.append(data[i + input_len : i + input_len + output_len, 0])
    return np.array(X), np.array(y)

def preprocess():
    data = load_data()

    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data)

    X, y = create_sequences(data_scaled)

    train_size = int(0.7 * len(X))
    val_size = int(0.15 * len(X))

    X_train, y_train = X[:train_size], y[:train_size]
    X_val, y_val = X[train_size : train_size + val_size], y[train_size : train_size + val_size]
    X_test, y_test = X[train_size + val_size :], y[train_size + val_size :]

    return X_train, y_train, X_val, y_val, X_test, y_test, scaler