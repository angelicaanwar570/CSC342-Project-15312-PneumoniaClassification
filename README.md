# Pneumonia Image Classification (CSC-342 Final Project, TL-01)

**Student:** Angelica Anwar

**Registration number:** 15312

**Live app:** https://csc342-project-15312-pneumoniaclassification-cdhlqu8spmgjkaycw.streamlit.app/

Educational demonstration only, not a clinical diagnostic system.

## Problem
Classify a frontal chest X-ray as Normal or Pneumonia.

## Dataset
[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
(Kermany et al.). Re-split 70/15/15 by patient, because the supplied validation folder has only 16 images.

## Models
1. Custom CNN (4 convolution blocks), trained with and without augmentation
2. Frozen MobileNetV2 (ImageNet weights)
3. Fine-tuned MobileNetV2 (last 30 layers, learning rate 1e-5), used by the app

## Technologies
Python, TensorFlow/Keras, scikit-learn, Streamlit

## Install and run
    pip install -r requirements.txt
    streamlit run app.py

Training: open `model_training.ipynb` in Google Colab, select a T4 GPU and Run all. The dataset is fetched automatically.

## Results
Test set: 913 images (232 normal, 681 pneumonia).

| Model | Accuracy | Precision | Recall | F1 | Test loss | Training time (s) |
|---|---|---|---|---|---|---|
| CNN, no augmentation | 69.6% | 98.6% | 60.1% | 74.6% | 0.684 | 162 |
| CNN, augmented | 82.9% | 88.9% | 88.1% | 88.5% | 0.374 | 205 |
| Frozen MobileNetV2 | 95.5% | 96.5% | 97.5% | 97.0% | 0.137 | 160 |
| Fine-tuned MobileNetV2 | 95.8% | 97.1% | 97.4% | 97.2% | 0.159 | 117 (extra, after frozen) |

Fine-tuning gave no clear gain over the frozen model: 3 more test images correct, but higher loss.

## Screenshots
![App](screenshots/application.png)

## Acknowledgments
Dataset: Kermany et al. Pretrained weights: MobileNetV2, ImageNet.
