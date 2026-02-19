
import numpy as np
import matplotlib.pyplot as plt

# Dummy predictions vs actual
y_true = np.sin(np.linspace(0, 10, 100))
y_pred = y_true + np.random.normal(0, 0.1, 100)

# Forecast plot
plt.figure()
plt.plot(y_true, label="Actual")
plt.plot(y_pred, label="Predicted")
plt.legend()
plt.title("Forecast vs Actual")
plt.savefig("forecast_plot.png")
plt.close()

# Attention heatmap (simulated)
attention = np.random.rand(20, 20)

plt.figure()
plt.imshow(attention)
plt.title("Attention Heatmap")
plt.colorbar()
plt.savefig("attention_heatmap.png")
plt.close()

print("Plots generated: forecast_plot.png, attention_heatmap.png")
