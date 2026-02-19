import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

def evaluate(model, X, y):
    pred = model.predict(X)
    rmse = np.sqrt(mean_squared_error(y, pred))
    mape = mean_absolute_percentage_error(y, pred)
    return rmse, mape