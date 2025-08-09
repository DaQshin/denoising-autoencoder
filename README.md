# Denoising Autoencoder

## Project Overview

This project implements a denoising autoencoder capable of removing multiple types of noise from grayscale images. The model is trained to reconstruct clean images from noisy inputs corrupted by Gaussian and salt & pepper noise.

The goal is to build a robust image denoising model that generalizes to various noise types, leveraging:

- On-the-fly noise injection in training data
- A convolutional autoencoder architecture (can be swapped with U-Net)
- Mixed precision training for efficiency
- Visualization of noisy, clean, and denoised images side-by-side

## Getting Started

### Requirements

- Python 3.8+
- PyTorch
- torchvision
- tqdm
- matplotlib

Install dependencies:

```bash
pip install -r requirements.txt
```
