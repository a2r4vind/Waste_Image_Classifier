# ♻️ Waste Image Classification System

A deep learning-based computer vision application that classifies waste material images into different categories using **PyTorch and ResNet transfer learning**. The project includes trained deep learning models, a Streamlit web application for image upload and prediction, and Docker-based deployment.

The goal is to demonstrate how computer vision can support automated waste identification and contribute to more efficient waste segregation and recycling workflows.

[![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

---

## 📌 Problem Statement

Improper waste segregation creates challenges for recycling, waste management, and environmental sustainability.

This project addresses the problem by developing an image classification system that identifies waste materials from uploaded images. It uses transfer learning with pretrained convolutional neural networks to classify images into four waste categories.

The application provides an interactive web interface where users can upload an image and receive a predicted waste category.

## 🎯 Project Objectives

- Develop a computer vision model using transfer learning.
- Train and evaluate ResNet-based image classification models.
- Classify waste materials into four categories.
- Build an interactive web application for image upload and prediction.
- Implement reusable model inference functionality.
- Containerize the application using Docker.
- Publish the Docker image for reproducible deployment.
- Explore object detection and more advanced waste recognition as future improvements.

## 🧠 Supported Waste Categories

The application currently supports four classes:

| Category | Description |
|---|---|
| Glass | Glass bottles, containers, and similar materials |
| Metal | Metal cans and other metallic waste |
| Paper | Paper-based waste materials |
| Plastic | Plastic bottles, containers, and packaging |

## 🗂️ Dataset

The project uses a waste classification dataset based on the TrashNet dataset.

The dataset was explored and prepared before model training. The workflow includes image inspection, dataset organization, and train-validation splitting.

The project includes data preparation scripts to support reproducible dataset splitting.

## 🏗️ Model Architecture

The project uses **transfer learning with ResNet architectures** from Torchvision.

Two trained model configurations are available:

| Model | Architecture | Purpose |
|---|---|---|
| ResNet18 | Residual Neural Network | Lightweight image classification model |
| ResNet34 | Residual Neural Network | Deeper image classification model |

### Training Approach

- Pretrained ImageNet weights for model initialization.
- Transfer learning with selective backbone freezing.
- Fine-tuning of the network for waste classification.
- Differential learning rates and weight decay in the ResNet18 fine-tuning experiment.
- Model checkpointing for saving trained weights.
- Validation-based model evaluation.

### Model Checkpoints

The application uses the following trained checkpoints:

- `exp4_resnet18_balanced_finetune_differential_lrs_weight_decay.pth`
- `exp6_resnet34_config.pth`

These checkpoints are included in the Docker image for inference.

## 🛠️ Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, Torchvision |
| Computer Vision | Pillow |
| Data Processing | NumPy |
| Visualization | Matplotlib |
| Model Architecture | ResNet18, ResNet34 |
| Web Application | Streamlit |
| Containerization | Docker |
| Version Control | Git, GitHub |

## ✨ Application Features

- Upload waste material images through a Streamlit interface.
- Predict the waste category using trained ResNet models.
- Reusable model loading and inference pipeline.
- Support for two trained model architectures.
- CPU-based inference in the Docker deployment.
- Containerized application for consistent deployment.
- Publicly available Docker image.

## 📁 Project Structure

```text
Waste_Image_Classifier/
│
├── app/
│   └── app.py
│
├── src/
│   ├── data.py
│   ├── data_split.py
│   ├── engine.py
│   ├── evaluate.py
│   ├── model.py
│   ├── predict.py
│   ├── test.py
│   ├── train.py
│   └── utils.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── train/
│   └── val/
│
├── models/
│   ├── exp4_resnet18_balanced_finetune_differential_lrs_weight_decay.pth
│   └── exp6_resnet34_config.pth
│
├── notebooks/
│   └── EDA.ipynb
│
├── docs/
│   └── experiments.md
│
├── results/
│
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── requirements-docker.txt
└── README.md
```

*Note: Training datasets, intermediate outputs, and additional experimental checkpoints are excluded from the Docker build.*

## ⚙️ Local Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/a2r4vind/Waste_Image_Classifier.git

cd Waste_Image_Classifier
```

### 2. Create a virtual environment

```bash
python -m venv waste_classifier_venv
```

Activate it on Linux/Ubuntu:

```bash
source waste_classifier_venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app/app.py
```

Open the application in your browser at:

```text
http://localhost:8501
```

## 🐳 Docker Deployment

The application is containerized using Docker, allowing it to run without manually configuring the Python environment and application dependencies.

### Docker Hub Image

The published Docker image is available here:

**[arvind24verma/waste-image-classifier](https://hub.docker.com/r/arvind24verma/waste-image-classifier)**

### 1. Pull the Docker image

```bash
docker pull arvind24verma/waste-image-classifier:v1
```

### 2. Run the container

```bash
docker run -d \
  --name waste-classifier-app \
  -p 8501:8501 \
  arvind24verma/waste-image-classifier:v1
```

### 3. Access the application

Open your browser:

```text
http://localhost:8501
```

Upload a waste material image and view the model's prediction.

### 4. Stop and remove the container

```bash
docker stop waste-classifier-app

docker rm waste-classifier-app
```

### Build the Docker image locally

If you want to build the image from the source code instead of pulling it from Docker Hub:

```bash
docker build -t waste-image-classifier:v1 .
```

Then run:

```bash
docker run -d \
  --name waste-classifier-app \
  -p 8501:8501 \
  waste-image-classifier:v1
```

## 📊 Experiments and Evaluation

The project includes separate training and evaluation modules to support experimentation with different model configurations.

Experiment documentation is maintained in:

```text
docs/experiments.md
```

This includes the project's model experimentation history and evaluation observations.

## 🚀 Future Improvements

- Extend the classification system to object detection using YOLO.
- Detect and localize multiple waste objects in a single image.
- Improve generalization across different lighting conditions and backgrounds.
- Expand the number of supported waste categories.
- Optimize inference latency and Docker image size.
- Explore cloud deployment and model-serving infrastructure.
- Add automated testing and continuous integration.

## 👨‍💻 Author

**Arvind Kumar Verma**

GitHub: [a2r4vind](https://github.com/a2r4vind)

Docker Hub: [arvind24verma](https://hub.docker.com/u/arvind24verma)

---

## 📄 License

This project is intended for educational, research, and portfolio demonstration purposes.