# Handwritten Digit Recognition (NumPy & MATLAB)

This project pairs a fully connected neural network built from scratch in NumPy with a MATLAB preprocessing pipeline for camera photos of handwritten digits. The saved model achieved **97.94% accuracy on the MNIST test set**.

## Features & Highlights

- **Pure NumPy implementation.** Forward propagation, backpropagation, loss computation, and parameter updates are implemented in matrix form.
- **Custom MNIST data parsing.** The loader reads raw IDX image and label files and one-hot encodes the labels.
- **MATLAB image preprocessing.** The script estimates the local paper brightness, thresholds the ink, and crops around the largest connected component. It fits the digit within 20 × 20 pixels while preserving its aspect ratio, then centers the crop on a 28 × 28 black canvas.
- **Saved model.** The weights and biases in `mnist_model.npz` support both MNIST evaluation and inference on MATLAB-exported CSV files.

## Neural Network Architecture

| Stage | Implementation |
| --- | --- |
| Input | 784 grayscale pixel values in the range [0, 1] |
| Hidden layer | 128 fully connected ReLU units |
| Output layer | 10 softmax scores for digits 0–9 |
| Training | Categorical cross-entropy with mini-batch gradient descent |

## Camera Example · `eight_edge`

| Input photo | Processed image (28 × 28) |
| :---: | :---: |
| <img src="handwritten_digits/eight_edge.jpeg" width="240" alt="Input photograph of a handwritten 8"> | <img src="matlab_output_images/eight_edge_28x28.png" width="168" alt="MATLAB output showing a bright digit 8 on a black canvas"> |

```text
Predicted class : 8 | actual class : 8 | confidence : 94.67%
```

## Requirements

- **Python and NumPy.** Inference and evaluation were verified with Python 3.12 and NumPy 2.3.5.
- **MATLAB with Image Processing Toolbox.** Needed to preprocess new photos or regenerate the saved example. Python can run the saved example directly from the included CSV and model weights.

## How to Run

### Set up Python

Run the commands from the repository root.

```bash
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then install NumPy.

```bash
python -m pip install numpy==2.3.5
```

### Predict the saved camera example

```bash
python test_handwritten_digits.py
```

The script loads `mnist_model.npz` and `matlab_generated_inputs/eight_edge.csv` and prints the predicted digit and its softmax score.

### Preprocess a camera photo

1. Open the project root in MATLAB and run `MatlabPreprocess.m`. It reads `handwritten_digits/eight_edge.jpeg` and writes the processed PNG and CSV.
2. For a new photo, use the same input and output folders. Update the photo and output paths in `MatlabPreprocess.m`, then update the CSV path and printed ground-truth label in `test_handwritten_digits.py`.
3. Run the Python inference script again.

The MATLAB script uses Windows-style path separators in two paths. On macOS or Linux, use forward slashes or `fullfile`.

### Evaluate or retrain on MNIST

Download the IDX files you need from the [MNIST dataset mirror](https://github.com/cvdfoundation/mnist). Extract the `.gz` archives and place the uncompressed files in `data/` using the filenames below.

| Task | Expected filenames in `data/` |
| --- | --- |
| Evaluate the saved model | `t10k-images.idx3-ubyte`, `t10k-labels.idx1-ubyte` |
| Train from scratch | `train-images.idx3-ubyte`, `train-labels.idx1-ubyte` |

```bash
python test_set.py
```

To train from scratch, run `python model.py`. This overwrites `mnist_model.npz` in the repository root with the newly trained weights. Run `python test_set.py` again to evaluate them.

## Repository Structure

| Path | Purpose |
| --- | --- |
| `model.py` | NumPy model, MNIST loader, and training loop |
| `mnist_model.npz` | Saved weights and biases |
| `test_set.py` | MNIST test-set evaluation |
| `MatlabPreprocess.m` | Camera-photo preprocessing |
| `test_handwritten_digits.py` | Inference on MATLAB-exported inputs |
| `handwritten_digits/` | Original camera photos |
| `matlab_output_images/` | Processed 28 × 28 PNGs |
| `matlab_generated_inputs/` | Flattened CSV inputs for the classifier |
| `data/` | Uncompressed MNIST IDX files |

