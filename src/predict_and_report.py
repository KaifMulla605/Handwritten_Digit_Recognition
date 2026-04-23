import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import os

# folders
os.makedirs("reports", exist_ok=True)

REPORT_PATH = "reports/model_report.md"

# load data
(_, _), (x_test, y_test) = mnist.load_data()
x_test_norm = x_test / 255.0
x_test_norm = x_test_norm.reshape(-1, 28, 28, 1)

# load model
model = tf.keras.models.load_model("models/cnn_model.h5")

# predict
y_pred_prob = model.predict(x_test_norm)
y_pred = np.argmax(y_pred_prob, axis=1)

# metrics
accuracy = accuracy_score(y_test, y_pred)
class_report = classification_report(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

# ===== WRITE REPORT =====
with open(REPORT_PATH, "w", encoding="utf-8") as f:
    f.write("# Handwritten Digit Recognition – Prediction Report\n\n")
    f.write(f"## Accuracy\n**{accuracy:.4f}**\n\n")

    f.write("## Classification Report\n```\n")
    f.write(class_report)
    f.write("\n```\n\n")

    f.write("## Confusion Matrix\n```\n")
    f.write(str(conf_matrix))
    f.write("\n```\n\n")

    f.write("## Sample Predictions\n")
    f.write("| Index | True | Predicted |\n")
    f.write("|------|------|-----------|\n")

    for i in range(5):
        f.write(f"| {i} | {y_test[i]} | {y_pred[i]} |\n")

print("✅ Report generated at reports/model_report.md")

# ===== SHOW PREDICTIONS VISUALLY =====
plt.figure(figsize=(10, 3))
for i in range(5):
    plt.subplot(1, 5, i + 1)
    plt.imshow(x_test[i], cmap="gray")
    plt.title(f"T:{y_test[i]} P:{y_pred[i]}")
    plt.axis("off")
plt.tight_layout()
plt.show()
