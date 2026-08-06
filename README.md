## Source Files

All models in this project are implemented **from scratch using Python and NumPy**, without relying on machine learning libraries such as Scikit-learn or TensorFlow. The goal is to study the internal behavior of classical neural network algorithms by manually implementing training procedures, weight updates, activation functions, and evaluation methods.

### `adaline.py`
Implementation of the ADALINE (Adaptive Linear Neuron) algorithm for character recognition. The model is built from scratch using gradient descent for weight optimization and evaluates classification performance on the provided character dataset.

### `adaline_feature_extraction.py`
Extension of the ADALINE implementation that introduces feature extraction techniques before training. This file investigates how different feature representations influence model performance and classification accuracy.

### `perceptron_initial_values.py`
Basic multi-class Perceptron implementation using initial parameter settings. This file provides the baseline implementation for character classification and demonstrates the fundamental Perceptron learning algorithm.

### `perceptron_learning_rates.py`
Perceptron implementation that experiments with multiple learning rate values. It analyzes how different learning rates affect convergence speed, training behavior, and classification error.

### `perceptron_noisy_data_multiple_class_predicted_without_management.py`
Multi-class Perceptron classifier evaluated on noisy character data without applying any noise-handling strategy. This implementation demonstrates the effect of corrupted input patterns on model performance.

### `perceptron_noisy_data_multiple_class_predicted_with_management.py`
Multi-class Perceptron classifier enhanced with noise management techniques. It investigates methods for improving robustness and maintaining classification performance when handling noisy character patterns.

### `perceptron_treshold.py`
Perceptron implementation that studies the effect of different threshold values on learning behavior. It evaluates how changing the activation threshold influences convergence speed and classification accuracy.