import os                               # For file path handling
import gzip                             # For opening compressed .gz files
import numpy as np                      # For numerical arrays and math operations
import matplotlib.pyplot as plt         # For plotting graphs of accuracy

base_dir = os.path.dirname(os.path.abspath(__file__))  # Absolute directory path of this script

# 0 = T-shirt                            # Label 0 corresponds to "T-shirt"
# 1 = Trouser                            # Label 1 corresponds to "Trouser"
# 2 = Pullover                           # Label 2 corresponds to "Pullover"
# 3 = Dress                              # Label 3 corresponds to "Dress"
# 4 = Coat                               # Label 4 corresponds to "Coat"
# 5 = Sandal                             # Label 5 corresponds to "Sandal"
# 6 = Shirt                              # Label 6 corresponds to "Shirt"
# 7 = Sneaker                            # Label 7 corresponds to "Sneaker"
# 8 = Bag                                # Label 8 corresponds to "Bag"
# 9 = Ankle boot                         # Label 9 corresponds to "Ankle boot"

# Load dataset and prepare features and one-hot encoded labels
def load_data(filename):                                         # Function to load gzipped Fashion-MNIST CSV
    path = os.path.join(base_dir, filename)                      # Build full path to dataset file
    with gzip.open(path, 'rt') as f:                             # Open compressed .gz file in text mode
        data = np.loadtxt(f, delimiter=',', skiprows=1)          # Load CSV into NumPy array, skip header row
    features = data[:, 1:] / 255.0                               # Scale pixel values (columns 1+) to [0,1]
    labels = data[:, 0].astype(int)                              # First column is integer class label
    targets = np.zeros((len(labels), 10))                        # Initialize zero matrix for one-hot targets
    for i, lbl in enumerate(labels):                             # Iterate through all samples
        targets[i, lbl] = 1                                      # Set correct class index to 1 in target vector
    return features, targets                                     # Return normalized features and one-hot labels

# Sigmoid activation function
def sigmoid(x):                                                  # Squashes values to (0,1)
    return 1.0 / (1.0 + np.exp(-x))                              # Compute sigmoid formula

# Derivative of sigmoid activation
def sigmoid_deriv(x):                                            # Compute derivative of sigmoid
    s = sigmoid(x)                                               # First compute sigmoid(x)
    return s * (1 - s)                                           # Derivative formula: s*(1-s)

# Neural network class
class NeuralNetwork:
    def __init__(self, num_inputs, num_hidden, num_outputs, learning_rate=3.0):  # Initialize with sizes and lr
        self.weight_input_hidden = np.random.randn(num_inputs, num_hidden) * 0.01  # Small random weights input→hidden
        self.bias_hidden = np.zeros((1, num_hidden))                              # Hidden layer biases start at 0
        self.weight_hidden_output = np.random.randn(num_hidden, num_outputs) * 0.01  # Small random weights hidden→output
        self.bias_output = np.zeros((1, num_outputs))                             # Output layer biases start at 0
        self.learning_rate = learning_rate                                        # Store learning rate

    # Forward pass through the network
    def forward(self, inputs):                                                    # Compute outputs for given inputs
        self.z_hidden = inputs.dot(self.weight_input_hidden) + self.bias_hidden   # Linear transform: input→hidden
        self.a_hidden = sigmoid(self.z_hidden)                                    # Apply sigmoid activation at hidden layer
        self.z_output = self.a_hidden.dot(self.weight_hidden_output) + self.bias_output  # Linear transform: hidden→output
        self.a_output = sigmoid(self.z_output)                                    # Apply sigmoid activation at output layer
        return self.a_output                                                      # Return predicted probabilities

    # Backward pass (gradient descent)
    def backward(self, inputs, targets):                                          # Compute gradients and update weights
        batch_size = inputs.shape[0]                                              # Number of samples in this batch

        # Output error term (predicted - true) * derivative
        delta_output = (self.a_output - targets) * sigmoid_deriv(self.z_output)   # Error signal for output layer
        grad_weight_hidden_output = self.a_hidden.T.dot(delta_output) / batch_size  # Gradient for hidden→output weights
        grad_bias_output = np.sum(delta_output, axis=0, keepdims=True) / batch_size  # Gradient for output biases

        # Hidden layer error term
        delta_hidden = delta_output.dot(self.weight_hidden_output.T) * sigmoid_deriv(self.z_hidden)  # Error signal for hidden
        grad_weight_input_hidden = inputs.T.dot(delta_hidden) / batch_size       # Gradient for input→hidden weights
        grad_bias_hidden = np.sum(delta_hidden, axis=0, keepdims=True) / batch_size  # Gradient for hidden biases

        # Update parameters with gradient descent
        self.weight_hidden_output -= self.learning_rate * grad_weight_hidden_output  # Update hidden→output weights
        self.bias_output -= self.learning_rate * grad_bias_output                    # Update output biases
        self.weight_input_hidden -= self.learning_rate * grad_weight_input_hidden    # Update input→hidden weights
        self.bias_hidden -= self.learning_rate * grad_bias_hidden                    # Update hidden biases

    # Training loop
    def train(self, features, targets, epochs=30, batch_size=20, test_features=None, test_targets=None):
        accuracy_history = []                                                    # Store test accuracy after each epoch
        for epoch in range(epochs):                                              # Loop over epochs
            permutation = np.random.permutation(len(features))                   # Shuffle training samples
            for i in range(0, len(features), batch_size):                        # Process mini-batches
                idx = permutation[i:i + batch_size]                              # Indices for this batch
                batch_features, batch_targets = features[idx], targets[idx]      # Extract batch data
                self.forward(batch_features)                                     # Forward pass on batch
                self.backward(batch_features, batch_targets)                     # Backward pass (update weights)

            # Evaluate on test data after each epoch
            if test_features is not None:                                        # If test set provided
                acc = self.accuracy(test_features, test_targets)                 # Compute test accuracy
                accuracy_history.append(acc)                                     # Save it
                print(f"Epoch  {epoch+1}: Test accuracy {acc:.4f}")              # Print accuracy to 4 decimals

        # Plot test accuracy curve
        if test_features is not None:                                            # If test set provided
            plt.plot(range(1, epochs + 1), accuracy_history, marker='o')         # Plot accuracy over epochs
            plt.xlabel("Epoch")                                                  # Label x-axis
            plt.ylabel("Test Accuracy")                                          # Label y-axis
            plt.title("Fashion-MNIST Test Accuracy vs Epoch")                    # Add chart title
            plt.grid(True)                                                       # Add grid for readability
            plt.show()                                                           # Display the plot

        return accuracy_history                                                  # Return recorded accuracies

    # Compute classification accuracy
    def accuracy(self, features, targets):                                       # Calculate accuracy for dataset
        predicted_classes = np.argmax(self.forward(features), axis=1)            # Predicted class index per sample
        true_classes = np.argmax(targets, axis=1)                                # True class index per sample
        return np.mean(predicted_classes == true_classes)                        # Fraction of correct predictions
    

if __name__ == "__main__":                                                      # Run this block only if script executed directly
    train_features, train_targets = load_data("fashion-mnist_train.csv.gz")      # Load training dataset
    test_features, test_targets = load_data("fashion-mnist_test.csv.gz")         # Load test dataset

    learning_rates = [0.001, 0.01, 1.0, 10, 100]                                 # Learning rates to experiment with
    for learning_rate in learning_rates:                                         # Loop through each learning rate
        print(f"Learning with a rate of: {learning_rate}")                       # Print current learning rate

        network = NeuralNetwork(num_inputs=784, num_hidden=30, num_outputs=10, learning_rate=learning_rate)  # Initialize NN
        accuracy_history = network.train(train_features, train_targets, epochs=30, batch_size=20, test_features=test_features, test_targets=test_targets)  # Train NN

        print(f"Maximum test accuracy with learning Rate {learning_rate}: {max(accuracy_history):.4f}")  # Print best accuracy
        print(f"Final test accuracy with learning rate {learning_rate}: {accuracy_history[-1]:.4f}")     # Print final accuracy

        # Spot Checking (disabled by default)
        # pos = 32                                                               # Example sample index
        # out = network.forward(test_features[pos:pos+1])                        # Forward pass for one sample
        # pred_class = np.argmax(out)                                            # Predicted class index
        # true_class = np.argmax(test_targets[pos])                              # True class index
        # print("Predicted:", pred_class, "Actual:", true_class)                 # Print predicted vs actual