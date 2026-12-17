import numpy as np
from model import forward_layer1, forward_layer2

with np.load("mnist_model.npz") as weights:
    W1 = weights["W1"]
    b1 = weights["b1"]
    W2 = weights["W2"]
    b2 = weights["b2"]

x_custom = np.loadtxt("matlab_generated_inputs/eight_edge.csv", dtype=np.float32).reshape(-1, 1)  
#print("Custom input shape:", x_custom.shape)
#(784, 1) - correct shape for a single image

Z1, A1= forward_layer1(x_custom, W1, b1)
A2 = forward_layer2(A1, W2, b2)
predicted_class = np.argmax(A2, axis = 0)
#print(predicted_class.shape)
#(1, ) - correct shape for a single prediction

print(f"Predicted class : {predicted_class[0]} | actual class : 8 | confidence : {A2[predicted_class[0], 0]*100:.2f}%")