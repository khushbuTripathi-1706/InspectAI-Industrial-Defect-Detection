# 🏭 InspectAI — Industrial Defect Detection Using CNN

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-CNN-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green)

## 📌 Project Overview

InspectAI is a deep learning-based industrial quality inspection system designed to automatically classify casting products as defective or non-defective using Convolutional Neural Networks (CNN).

The system combines image classification, threshold optimization and Grad-CAM explainability to support intelligent manufacturing quality control.

## 🎯 Project Objectives

- Automate industrial defect detection.
- Reduce manual inspection dependency.
- Identify defective casting products.
- Optimize classification performance.
- Explain model predictions using Grad-CAM.
- Support manufacturing quality management.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| TensorFlow & Keras | CNN development |
| NumPy | Numerical computation |
| Pandas | Performance analysis |
| OpenCV | Image processing |
| Matplotlib & Seaborn | Data visualization |
| Scikit-learn | Model evaluation |
| Pillow | Image handling |

## 🔄 Project Workflow

1. Dataset Collection
2. Dataset Splitting (80% Training, 20% Testing)
3. Exploratory Data Analysis
4. Image Preprocessing
5. CNN Model Development
6. Model Training and Validation
7. Performance Evaluation
8. Threshold Optimization
9. Optimized Model Evaluation
10. Grad-CAM Explainability

## 🧠 CNN Architecture

- Input Image: 128 × 128 × 1
- Pixel Normalization
- Convolution Layer: 32 Filters
- Max Pooling
- Convolution Layer: 64 Filters
- Max Pooling
- Convolution Layer: 128 Filters
- Max Pooling
- Flatten Layer
- Dense Layer: 128 Neurons
- Batch Normalization
- Dropout: 30%
- Output Layer: Sigmoid

### Training Configuration

| Parameter | Configuration |
|---|---|
| Optimizer | Adam |
| Loss Function | Binary Cross-Entropy |
| Batch Size | 32 |
| Maximum Epochs | 15 |
| Activation Function | ReLU |
| Output Activation | Sigmoid |

## 📊 Model Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Balanced Accuracy
- Confusion Matrix
- ROC-AUC Curve

## 🔍 Threshold Optimization

Instead of relying only on the default classification threshold of 0.50, InspectAI evaluates multiple thresholds using validation data to identify the threshold with the highest balanced accuracy.

## 🔥 Explainable AI — Grad-CAM

Grad-CAM generates visual heatmaps highlighting image regions that influence the CNN's classification decisions.

This improves model interpretability and helps users understand the predictions.

## 📂 Project Structure

```text
InspectAI-Industrial-Defect-Detection/
├── Khushbu_Tripathi_InspectAI_CNN.py
├── requirements.txt
├── README.md
├── .gitignore
├── casting_512x512/
│   ├── def_front/
│   └── ok_front/
├── dataset/
├── models/
└── reports/
```

The dataset must be obtained separately. The dataset, models and reports directories are generated during execution.

## 🚀 Installation and Execution

Clone the repository:

```bash
git clone https://github.com/khushbuTripathi-1706/InspectAI-Industrial-Defect-Detection.git
cd InspectAI-Industrial-Defect-Detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the original casting dataset inside the casting_512x512 directory with def_front and ok_front subfolders.

Run the project:

```bash
python Khushbu_Tripathi_InspectAI_CNN.py
```

Note: The combined script is designed for a fresh execution. If the generated dataset folder already exists, the dataset preparation section stops execution to prevent duplicate splitting.

## 🏢 Business Applications

- Manufacturing quality control
- Industrial product inspection
- Automated defect identification
- Production waste reduction
- Smart factory automation
- AI-assisted quality assurance

## 🔮 Future Scope

- Real-time camera-based inspection
- Transfer learning
- Multi-class defect classification
- Industrial dashboard integration
- Cloud-based deployment

## 👩‍💻 Author

**Khushbu Tripathi**

Subject: Deep Learning

Project: InspectAI — Industrial Defect Detection Using CNN

---

Developed as an academic deep learning project for intelligent industrial quality inspection.
