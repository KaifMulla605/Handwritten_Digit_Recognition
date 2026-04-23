import matplotlib.pyplot as plt

def save_sample_predictions(true_labels, pred_labels, report_path, n=5):
    with open(report_path, "a", encoding="utf-8") as f:
        f.write("\n## Sample Predictions\n\n")
        f.write("| Index | True Label | Predicted Label |\n")
        f.write("|-------|------------|-----------------|\n")

        for i in range(n):
            f.write(f"| {i} | {true_labels[i]} | {pred_labels[i]} |\n")

def plot_predictions(images, true_labels, pred_labels, n=5):
    plt.figure(figsize=(10, 3))
    for i in range(n):
        plt.subplot(1, n, i + 1)
        plt.imshow(images[i], cmap="gray")
        plt.title(f"T:{true_labels[i]} P:{pred_labels[i]}")
        plt.axis("off")
    plt.tight_layout()
    plt.show()
