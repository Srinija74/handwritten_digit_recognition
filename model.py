import numpy as np 

path_x = "data/train-images.idx3-ubyte"
path_y = "data/train-labels.idx1-ubyte"

def load_XY(path_x, path_y):
    data_X = np.fromfile(path_x, dtype=np.uint8, offset=16)
    #print(data_X.shape) 
    #(60,000 x 28 x 28, )

    X_train = (data_X.reshape(-1, 784).astype(np.float32) / 255.0).T
    #print(X_train.shape)
    #(784, 60,000)

    data_Y_raw = np.fromfile(path_y, dtype=np.uint8, offset=8)
    #print(data_Y_raw.shape)
    # (60,000, )

    Y_train = np.zeros((10, data_Y_raw.shape[0]), dtype=np.float32)
    Y_train[data_Y_raw, np.arange(data_Y_raw.shape[0])] = 1.0
    #print(Y_train.shape)
    #(10, 60,000)

    return X_train, Y_train

def initialize_WB (input_size, hidden_size, output_size):
    W1 = np.random.randn(hidden_size, input_size) * np.sqrt(2.0 / input_size)
    b1 = np.zeros((hidden_size, 1))
    W2 = np.random.randn(output_size, hidden_size) * np.sqrt(1.0 / hidden_size)
    b2 = np.zeros((output_size, 1))

    return W1, b1, W2, b2

def relu(Z):
    return np.maximum(0, Z)

def softmax(Z):
    max = np.max(Z, axis=0, keepdims=True)
    exp_Z = np.exp(Z - max)
    softmax = exp_Z / np.sum(exp_Z, axis=0, keepdims=True)
    return softmax

def forward_layer1(X, W1, b1):
    Z1 = W1 @ X + b1
    A1 = relu(Z1)
    return Z1, A1

def forward_layer2(A1, W2, b2):
    Z2 = W2 @ A1 + b2
    A2 = softmax(Z2)
    return A2

def compute_loss(Y_cap, Y):
    loss = -(Y* np.log(Y_cap + 1e-12)).sum() / Y.shape[1]
    return loss

def backward_layer2(A1, Y_cap, Y, W2):
    m = Y.shape[1]
    dz2 = Y_cap - Y
    dW2 = (dz2 @ A1.T) / m
    db2 = np.sum(dz2, axis=1, keepdims=True) / m
    da1 = W2.T @ dz2
    return dW2, db2, da1

def backward_layer1(X, z1, da1):
    m = X.shape[1]
    dz1 = da1 * (z1 > 0)
    dW1 = (dz1 @ X.T) / m
    db1 = np.sum(dz1, axis=1, keepdims=True) / m
    return dW1, db1

def update_parameters(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha):
    W1 -= alpha * dW1
    b1 -= alpha * db1
    W2 -= alpha * dW2
    b2 -= alpha * db2
    return W1, b1, W2, b2

def train (X_train, Y_train, hidden_size, alpha, epochs, batch_size):
    input_size = X_train.shape[0]
    output_size = Y_train.shape[0]
    
    W1, b1, W2, b2 = initialize_WB(input_size, hidden_size, output_size)

    for epoch in range(epochs):
        total_loss = 0
        perm = np.random.permutation(X_train.shape[1])
        X_train_shuffled = X_train[:, perm]     
        Y_train_shuffled = Y_train[:, perm]

        for i in range(0, X_train.shape[1], batch_size):
            end = min([i + batch_size, X_train.shape[1]])
            X_batch = X_train_shuffled[:, i: end]
            Y_batch = Y_train_shuffled[:, i: end]

            Z1, A1 = forward_layer1(X_batch, W1, b1)
            Y_cap = forward_layer2(A1, W2, b2)

            loss = compute_loss(Y_cap, Y_batch)
            total_loss += loss * (end - i)
            average_loss = total_loss / X_train.shape[1]

            dW2, db2, da1 = backward_layer2(A1, Y_cap, Y_batch, W2)
            dW1, db1 = backward_layer1(X_batch, Z1, da1)    

            W1, b1, W2, b2 = update_parameters(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha)

        if (epoch<9):
            print(f"Epoch  {epoch + 1}/{epochs} | Loss: {average_loss:.4f}")
        else:
            print(f"Epoch {epoch + 1}/{epochs} | Loss: {average_loss:.4f}")

    return W1, b1, W2, b2

if __name__ == "__main__":
    X_train, Y_train = load_XY(path_x, path_y)
    hidden_size = 128
    alpha = 0.1
    epochs = 20
    batch_size = 56

    W1, b1, W2, b2 = train(X_train, Y_train, hidden_size, alpha, epochs, batch_size)
    np.savez_compressed("mnist_model.npz", W1=W1, b1=b1, W2=W2, b2=b2)
    print("Model saved to mnist_model.npz")





