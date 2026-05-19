# multi-cancer-detection
This project is developed for research and educational purposes only and is not intended for real-world clinical diagnosis without professional medical validation.

# Multi Cancer Detection using EfficientNet (MRI, CT, Ultrasound & X-ray)

A deep learning-based multi-modal cancer detection system built using PyTorch and EfficientNet architectures for detecting and classifying cancers from various medical imaging modalities including MRI, CT Scan, Ultrasound, and X-ray images.

## Features

* Multi-modal medical image support

  * MRI
  * CT Scan
  * Ultrasound
  * X-ray

* EfficientNet-based transfer learning

  * EfficientNetB0 for smaller/noisy datasets
  * EfficientNetB3 for larger datasets

* Medical image preprocessing

  * CLAHE enhancement
  * Denoising for ultrasound images
  * Intensity normalization

* Data augmentation pipeline

  * Rotation
  * Contrast enhancement
  * Gaussian blur
  * Affine transformations

* Cancer classification

  * Binary classification
  * Multi-class tumor classification

* Liver MRI multi-class classification

  * Angiosarcoma
  * Cholangiocarcinoma
  * Hemangioma
  * Hepatocellular Carcinoma (HCC)
  * Healthy

* Breast Ultrasound cancer detection

* Two-stage fine-tuning strategy

  * Feature extraction stage
  * Full network fine-tuning

## Technologies Used

* Python
* PyTorch
* Torchvision
* OpenCV
* NumPy
* PIL

## Model Architectures

| Model          | Usage                            |
| -------------- | -------------------------------- |
| EfficientNetB0 | Small and noisy medical datasets |
| EfficientNetB3 | Large MRI/CT datasets            |

## Dataset Modalities

* Breast Ultrasound Images
* Liver MRI Images
* Liver CT Images
* Thyroid Ultrasound Images

## Training Techniques

* Transfer Learning
* Two-Stage Fine-Tuning
* Medical Image Augmentation
* Balanced Class Training
* Cross-Entropy and BCEWithLogits Loss Functions

## Medical Preprocessing

The preprocessing pipeline includes:

* CLAHE (Contrast Limited Adaptive Histogram Equalization)
* Ultrasound denoising
* Grayscale to RGB conversion
* Image normalization

## Future Improvements

* Grad-CAM explainability
* Patient-wise validation
* Lesion segmentation
* 3D CNN implementation
* Attention mechanisms
* Clinical deployment optimization

## Disclaimer

This project is developed for research and educational purposes only and is not intended for real-world clinical diagnosis without professional medical validation.

