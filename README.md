# DigitAI - Handwritten Digit Recognition

DigitAI is an interactive handwritten digit recognition application built with TensorFlow, Keras, and Streamlit. Draw a digit from 0 to 9 on the canvas and the trained Convolutional Neural Network (CNN) will predict it.

🚀 Live Demo: [Live Demo](https://python-ljsehr5gnf9ftofwp7fnsy.streamlit.app/)

## Features

- Interactive drawing canvas
- Handwritten digit recognition for digits 0-9
- CNN-based classification using TensorFlow/Keras
- Image preprocessing and center-of-mass alignment
- Top 3 prediction probabilities
- Prediction confidence indicator
- Prediction history
- 28 x 28 model-input visualization

## Model Architecture

The CNN in `train.py` contains:

1. `Conv2D` - 32 filters with ReLU activation
2. `MaxPooling2D`
3. `Conv2D` - 64 filters with ReLU activation
4. `MaxPooling2D`
5. `Flatten`
6. `Dense` - 128 neurons with ReLU activation
7. `Dense` - 10 neurons with softmax activation

The model is trained on the MNIST handwritten digit dataset for 10 epochs. It is saved to `mnist_cnn.keras`, and `train.py` prints the test accuracy after evaluation.

## Tech Stack

- Python
- TensorFlow / Keras
- NumPy
- Pillow
- Matplotlib
- Streamlit
- Streamlit Drawable Canvas
- MNIST Dataset

## Project Structure

```text
Digit-Classifier/
|-- app.py
|-- train.py
|-- predict.py
|-- mnist_cnn.keras
|-- requirements.txt
|-- README.md
`-- .gitignore
```

## Local Installation

### 1. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Train the model

```bash
python train.py
```

Training downloads the MNIST dataset through TensorFlow, trains the CNN, evaluates it on the test set, and saves `mnist_cnn.keras`.

### 4. Run the application

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit in your browser.

### Optional: Test a random MNIST image

```bash
python predict.py
```

This script loads `mnist_cnn.keras`, selects a random MNIST test image, and shows the actual digit, predicted digit, confidence, and probabilities.


## Future Improvements

- Model evaluation dashboard
- Confusion matrix
- Image upload support
- Expanded handwriting dataset
- Model performance comparison
- Public deployment

## Author

Akshat Maitrey

## Acknowledgements

- MNIST Dataset
- TensorFlow and Keras
- Streamlit
