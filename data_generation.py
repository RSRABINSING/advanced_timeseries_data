import numpy as np
import pandas as pd

np.random.seed(42)

N = 2000
time = np.arange(N)

trend = 0.01 * time
seasonal = 2 * np.sin(0.02 * time)
noise = np.random.normal(0, 0.5, N)

feature1 = trend + seasonal + noise
feature2 = np.roll(feature1, 3) + np.random.normal(0, 0.2, N)
feature3 = np.sqrt(np.abs(feature1)) + np.random.normal(0, 0.1, N)
feature4 = np.log(np.abs(feature1) + 1)
feature5 = feature1 * 0.5 + feature2 * 0.3

df = pd.DataFrame({
    "f1": feature1,
    "f2": feature2,
    "f3": feature3,
    "f4": feature4,
    "f5": feature5,
})

df.to_csv("data.csv", index=False)
print("data.csv generated")