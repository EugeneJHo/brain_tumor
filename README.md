# Brain Tumor MRI Classification (CNN)

This project trains a simple Convolutional Neural Network (CNN) to classify brain MRI images into tumor categories using TensorFlow/Keras.

- **Dataset**: Kaggle “Brain Tumor MRI Dataset” (Masoud Nickparvar): `https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset`
- **Script**: `cancer_ml.py`

## Project workflow (end-to-end)

### 1) Data download & folder layout

Download the dataset from Kaggle and place the image folders into this repository so the structure matches:

```text
brain_tumor/
  Training/
    glioma_tumor/
    meningioma_tumor/
    no_tumor/
    pituitary_tumor/
  Testing/
    glioma_tumor/
    meningioma_tumor/
    no_tumor/
    pituitary_tumor/
  cancer_ml.py
```

The code **infers class names from subfolder names** under `Training/`.

### 2) Environment setup

Create and activate a virtual environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install tensorflow scikit-learn numpy
```

Optional (Apple Silicon GPU acceleration):

```bash
python -m pip install tensorflow-metal
```

### 3) Training

Run training from the project directory:

```bash
python3 cancer_ml.py
```

Key training details implemented in `cancer_ml.py`:

- **Data loading**: `tf.keras.utils.image_dataset_from_directory`
- **Split**: training directory is split into **training/validation** via `--val-split` (default \(0.2\))
- **Preprocessing**: pixel rescale to \([0,1]\)
- **Model**: small CNN (Conv → Pool blocks, Dense head, Dropout)
- **Loss/output**:
  - **Binary**: sigmoid + binary cross-entropy (if 2 classes)
  - **Multi-class**: softmax + sparse categorical cross-entropy (if >2 classes)
- **Callbacks**: EarlyStopping + ReduceLROnPlateau

### 4) Evaluation

After training, the script evaluates on `Testing/` and prints:

- test loss + accuracy
- confusion matrix
- classification report (precision/recall/F1 per class)

## Results (current run)

The following results were produced by running `python3 cancer_ml.py` on this machine with:

- **Classes**: `['glioma_tumor', 'meningioma_tumor', 'no_tumor', 'pituitary_tumor']`
- **Training images**: 2296
- **Validation images**: 574
- **Test images**: 394
- **Image size**: 224×224
- **Epochs**: 10 (with ReduceLROnPlateau triggered)

### Training/validation snapshot

By epoch 6–8, training accuracy reached ~0.96–0.99 while validation accuracy peaked around ~0.90, indicating **strong fit on training data** with **weaker generalization** on the held-out test set below.

### Test set metrics

- **Test accuracy**: **0.6701**
- **Macro avg F1**: **0.6299**
- **Weighted avg F1**: **0.6263**

### Confusion matrix (test)

Rows are true labels; columns are predicted labels, in this order:
`[glioma_tumor, meningioma_tumor, no_tumor, pituitary_tumor]`

```text
[[16 28 52  4]
 [ 2 97 14  2]
 [ 3  2 99  1]
 [ 2  9 11 52]]
```

### Classification report (test)

```text
                  precision    recall  f1-score   support

    glioma_tumor     0.6957    0.1600    0.2602       100
meningioma_tumor     0.7132    0.8435    0.7729       115
        no_tumor     0.5625    0.9429    0.7046       105
 pituitary_tumor     0.8814    0.7027    0.7820        74

        accuracy                         0.6701       394
       macro avg     0.7132    0.6623    0.6299       394
    weighted avg     0.7002    0.6701    0.6263       394
```

## Notes / interpretation

- The model performs **well on `no_tumor` recall** and **meningioma/pituitary** classes, but has **very low glioma recall** in this run (many glioma images are predicted as `no_tumor`).
- The simple CNN architecture (Flatten → large Dense) can overfit; it may benefit from stronger regularization or a transfer-learning backbone (e.g., MobileNetV2/EfficientNet) and better augmentation.

## How to reproduce (and tweak)

Common knobs:

```bash
python3 cancer_ml.py --epochs 20 --batch-size 16 --image-size 224 224 --val-split 0.2 --seed 42
```

Paths can be customized if you store the dataset elsewhere:

```bash
python3 cancer_ml.py --train-dir /path/to/Training --test-dir /path/to/Testing
```

