# CaptionCraft — Style-Based Instagram Caption Generator

CaptionCraft is an AI-powered Instagram caption generation web application that generates captions for uploaded images based on the selected writing style.

The application uses a custom CNN-LSTM architecture with a style embedding layer to condition caption generation on five different caption styles.

## Features

- Upload an image through the web interface.
- Generate Instagram captions based on the uploaded image.
- Generate 4 caption variations for each request.
- Select from 5 caption styles:
  - Casual
  - Funny
  - Motivational
  - Poetic
  - Professional
- Automatically generate relevant hashtags based on the selected style.
- Flask-based REST API for caption generation.
- PyTorch-based CNN image encoder and LSTM caption decoder.
- CPU-compatible inference.
- Uploaded images can be deleted through the application.

## Technology Stack

- Python
- PyTorch
- Torchvision
- Flask
- Pillow
- HTML5
- CSS3
- JavaScript

## Model Architecture

CaptionCraft uses a custom CNN-LSTM architecture.

### Image Encoder

The CNN extracts visual features from the uploaded image.

```text
Input Image
     ↓
Conv2D
     ↓
ReLU
     ↓
Max Pooling
     ↓
Conv2D
     ↓
ReLU
     ↓
Max Pooling
     ↓
Flatten
     ↓
Fully Connected Layer
     ↓
128-dimensional Image Features