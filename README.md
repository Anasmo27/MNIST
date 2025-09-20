✍️ Handwritten Digit Recognition (Scikit-learn Digits Dataset)
📌 Overview

This project demonstrates handwritten digit recognition using the Digits dataset from Scikit-learn.
The dataset contains 8x8 grayscale images of digits (0–9), and the goal is to classify these digits using different machine learning models.

We implemented and compared three models:

K-Nearest Neighbors (KNN)

Decision Tree Classifier

Random Forest Classifier

⚙️ Features

Load and preprocess the Digits dataset.

Train multiple classifiers and compare their performance.

Evaluate models using accuracy score.

Visualize predictions on random test samples.

🧑‍💻 Technologies Used

Python 3.x

Matplotlib – visualization

NumPy – numerical operations

Scikit-learn – dataset, ML models, evaluation

📂 Project Structure
Digit_Recognition/
│── digit_recognition.py    # Main script
│── README.md               # Documentation

🚀 How to Run

Clone this repository or download the project:

git clone https://github.com/your-username/digit-recognition.git
cd digit-recognition


Install required dependencies:

pip install -r requirements.txt


Run the script:

python digit_recognition.py

📊 Example Output
=== Model Accuracies ===
KNN             -> Accuracy: 0.9889
Decision Tree   -> Accuracy: 0.8361
Random Forest   -> Accuracy: 0.9778


And a visualization like this will be displayed:

6 random test images with True label (T) and Predicted label (P) using the Random Forest model.

📈 Future Improvements

Add more models (SVM, Neural Networks, Gradient Boosting).

Implement cross-validation for better evaluation.

Build an interactive web app (e.g., Streamlit or Flask) to allow users to draw digits and test predictions in real time.