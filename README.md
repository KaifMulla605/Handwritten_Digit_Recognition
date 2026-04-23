Handwritten Digit Recognition

Project Summary
This project uses a Convolutional Neural Network (CNN) to recognize handwritten digits from the MNIST dataset.

Technologies Used
- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- Scikit-learn

Features
- Trains CNN model on MNIST dataset
- Predicts handwritten digits
- Generates evaluation report automatically
- Visualizes sample predictions

Steps to Run

Install dependencies
pip install -r requirements.txt

Train model
python train.py

Run prediction and generate report
python predict_and_report.py

Output
- Saved model: `models/cnn_model.h5`
- Report: `reports/model_report.md`

Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
