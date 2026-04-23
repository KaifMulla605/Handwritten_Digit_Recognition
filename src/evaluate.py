import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import os

# ✅ ABSOLUTE IMPORT (FIX)
from src.utils import save_sample_predictions, plot_predictions

# Create reports folder
os.makedirs("reports", exist_ok=True)

REPORT_PATH = "reports/model_report.md"

# Load test data
(_, _), (x_test, y_test) = mnist.load_data()

x_test = x_test / 255.0
x_test = x_test.reshape(-1, 28, 28, 1)

# Load model
model = tf.keras.models.load_model("models/cnn_model.h5")

# Predict
y_pred_prob = model.predict(x_test)
y_pred = np.argmax(y_pred_prob, axis=1)

# Metrics
accuracy = accuracy_score(y_test, y_pred)
class_report = classification_report(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

# Write report
with open(REPORT_PATH, "w", encoding="utf-8") as f:
    f.write("# Handwritten Digit Recognition – Model Report\n\n")
    f.write("## Accuracy\n")
    f.write(f"**{accuracy:.4f}**\n\n")

    f.write("## Classification Report\n")
    f.write("```\n")
    f.write(class_report)
    f.write("\n```\n\n")

    f.write("## Confusion Matrix\n")
    f.write("```\n")
    f.write(str(conf_matrix))
    f.write("\n```\n")

# Append sample predictions
save_sample_predictions(
    y_test,
    y_pred,
    REPORT_PATH
)

print("✅ Report generated at reports/model_report.md")

# Show sample predictions
plot_predictions(
    x_test.reshape(-1, 28, 28),
    y_test,
    y_pred
)
