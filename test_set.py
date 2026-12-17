import numpy as np
from model import load_XY, forward_layer1, forward_layer2

path_X = "data/t10k-images.idx3-ubyte"
path_Y = "data/t10k-labels.idx1-ubyte"
X_test, Y_test = load_XY(path_X, path_Y)

with np.load("mnist_model.npz") as weights:
    W1 = weights["W1"]
    b1 = weights["b1"]
    W2 = weights["W2"]
    b2 = weights["b2"]
    
Z1, A1 = forward_layer1(X_test, W1, b1)
Y_cap = forward_layer2(A1, W2, b2)

predictions = np.argmax(Y_cap, axis=0)
labels = np.argmax(Y_test, axis=0)
acc = np.mean(predictions == labels)

print(f"Test Accuracy: {acc*100:.2f}%")
# Test Accuracy: 97.94%




