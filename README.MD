
# Pixel Locator CNN (PyTorch)

This project solves a supervised regression task:

**Given a 50×50 grayscale image containing exactly one bright pixel (value 255), predict its (x, y) coordinate using a Convolutional Neural Network (CNN).**

---

## Project Structure

```
Pixel_Locator.ipynb               → Complete Jupyter Notebook
pixel_locator.pth                 → Model weights (state_dict)
pixel_locator_full_model.pt       → Full model (architecture + weights)
Test_Images/                      → Randomly generated test samples
README.md                         → Project documentation
```

---

## Problem Statement

A 50×50 grayscale image contains exactly one pixel with value **255** and all other pixels are **0**.
Task: predict the exact **(x, y)** coordinate of the bright pixel using a deep learning approach.

---

## Approach

### Dataset

* Synthetic dataset generated programmatically.
* Each sample: 50×50 zero matrix with a single pixel set to 1.0 (normalized).
* Training set: 20,000 samples. Validation set: 4,000 samples.

### Model (PyTorch CNN)

```
Conv2D (1→16) → ReLU → MaxPool
Conv2D (16→32) → ReLU → MaxPool
Conv2D (32→64) → ReLU → MaxPool
Flatten → Linear(2304→128) → ReLU → Linear(128→2)
```

The model outputs a continuous-valued (x, y) coordinate pair.

### Training

* Loss function: Mean Squared Error (MSE)
* Optimizer: Adam (lr=1e-3)
* Epochs: 25 (notebook default)
* Device: GPU if available

---

## Training & Results

* The model converges very quickly due to the simplicity of the pattern.
* Typical validation loss: **0.02–0.1**
* Error is typically **sub-pixel (~0.1–0.5 pixels)**
* Notebook includes:

  * training log per epoch
  * train vs validation loss plot
  * prediction visualization grid

---

## Visualization

Each displayed test image includes:

* **Red circle** → Ground truth location
* **Blue dot** → Model prediction

`interpolation='nearest'` is used to make the single bright pixel clearly visible when zoomed.

Test images are included in the `Test_Images/` folder.

---

## Optional Interactive Features (in Notebook)

### 1. Train-More Mode

Allows the user to keep training epoch-by-epoch:

```
Train another epoch? (y/n)
```

### 2. Upload Your Own Image

A reviewer can upload a custom 50×50 grayscale image with one bright pixel.
The notebook:

* loads the image
* runs prediction
* visualizes predicted (x, y) with a blue marker

---

## How to Run

1. Open `Pixel_Locator.ipynb` in Google Colab.
2. Install missing packages:

   ```
   pip install opencv-python torchsummary
   ```
3. Run all cells sequentially.
4. View training logs and prediction visualizations.
5. Use optional interactive cells.
6. Download trained models if needed.

---

## Model Files

* **pixel_locator.pth**

  * `state_dict()` only (recommended PyTorch format)

* **pixel_locator_full_model.pt**

  * full serialized model (architecture + weights)

---

## Author

Completed by **Shikhar aka ME**

