"""
Unit tests for Logistic Regression Diabetes Classifier
"""

import pytest
from src.logistic_diabetes_classifier import train, predict, sigmoid

def test_sigmoid_range():
    assert 0 < sigmoid([0])[0] < 1

def test_training_output_shape():
    import numpy as np
    x = np.array([[1, 2], [3, 4]])
    y = np.array([0, 1])
    weights, bias = train(x, y, epochs=10, learning_rate=0.01)
    assert len(weights) == x.shape[1]
