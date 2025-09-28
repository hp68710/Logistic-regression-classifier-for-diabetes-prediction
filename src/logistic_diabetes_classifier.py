"""
Logistic Regression on Diabetes Dataset
--------------------------------------
This script implements Logistic Regression manually and compares
it with scikit-learn's LogisticRegression.
It predicts whether a patient has diabetes based on:
    - Glucose level
    - BMI (Body Mass Index)
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# ------------------------
# Training function
# ------------------------
def train(x, y, epochs, learning_rate):
    """
    Train a logistic regression model using gradient descent.

    Args:
        x (numpy.ndarray): Input features
        y (numpy.ndarray): Target values (0 or 1)
        epochs (int): Number of iterations
        learning_rate (float): Step size for gradient descent

    Returns:
        weights (numpy.ndarray): Learned weights
        bias (float): Learned bias term
    """
    weights = np.zeros(np.shape(x)[1])
    bias = 0

    for i in range(epochs):
        # Linear combination of weights and inputs
        x_dot_weights = np.matmul(weights, x.transpose()) + bias

        # Apply sigmoid to get probabilities
        pred = sigmoid(x_dot_weights)

        # Compute gradients
        error_w, error_b = compute_gradients(x, y, pred)

        # Update weights and bias
        weights -= learning_rate * error_w
        bias -= learning_rate * error_b

    return weights, bias


# ------------------------
# Compute gradients
# ------------------------
def compute_gradients(x, y_true, y_pred):
    """
    Compute gradients for weights and bias using binary cross-entropy loss.

    Args:
        x (numpy.ndarray): Input features
        y_true (numpy.ndarray): True labels
        y_pred (numpy.ndarray): Predicted probabilities

    Returns:
        gradients_w (numpy.ndarray): Gradients for weights
        gradient_b (float): Gradient for bias
    """
    difference = y_pred - y_true
    gradient_b = np.mean(difference)
    gradients_w = np.matmul(x.transpose(), difference)
    gradients_w = np.array([np.mean(grad) for grad in gradients_w])
    return gradients_w, gradient_b


# ------------------------
# Sigmoid function
# ------------------------
def sigmoid(x):
    """
    Apply sigmoid function element-wise.
    """
    return np.array([sigmoid_function(value) for value in x])

def sigmoid_function(x):
    """
    Sigmoid function maps any real value into (0,1).
    """
    if x >= 0:
        z = np.exp(-x)
        return 1 / (1 + z)
    else:
        z = np.exp(x)
        return z / (1 + z)


# ------------------------
# Prediction function
# ------------------------
def predict(x, weights, bias):
    """
    Predict binary class labels using learned weights and bias.

    Args:
        x (numpy.ndarray): Input features
        weights (numpy.ndarray): Learned weights
        bias (float): Learned bias term

    Returns:
        list: Predicted labels (0 or 1)
    """
    x_dot_weights = np.matmul(weights, x.transpose()) + bias
    probabilities = sigmoid(x_dot_weights)
    return [1 if p > 0.5 else 0 for p in probabilities]


if __name__ == '__main__':
    # Load dataset
    path = "data/diabetes.csv"
    file = pd.read_csv(path)

    # Extract features and target
    y = np.array(list(file["Outcome"]))   # Target
    glucose_data = list(file["Glucose"])
    bmi_data = list(file["BMI"])    
    blood_pressure = list(file["BloodPressure"])
    age = list(file["Age"])
    x = np.array([glucose_data, bmi_data, blood_pressure, age]).transpose()

    # Split dataset (80% train, 20% test)
    x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.8)

    # Train custom logistic regression model
    weights, bias = train(x_train, y_train, 150, 0.01)

    # Predictions with custom model
    y_pred = predict(x_test, weights, bias)
    print("Weights:{}\nBiases:{}".format(weights, bias))
    print("Our model accuracy: ", accuracy_score(y_test, y_pred))

    # Compare with sklearn's LogisticRegression
    model = LogisticRegression(max_iter=150)
    model.fit(x_train, y_train)
    pred2 = model.predict(x_test)
    accuracy2 = accuracy_score(y_test, pred2)
    print("Sklearn model accuracy: ", accuracy2)
