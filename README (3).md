
# Project Title

A brief description of what this project does and who it's for

# 🔧 Ferro Vision: Remaining Useful Life (RUL) Forecasting & Visual Defect Detection

## 📌 Project Overview

**Ferro Vision** is a Machine Learning and Deep Learning project designed to support predictive maintenance and automated quality inspection in industrial environments.

The project combines predictive analytics and computer vision to identify potential machine failures and detect manufacturing defects.

It consists of three major tasks:

1. **RUL Forecasting:** Predicting the Remaining Useful Life of turbofan engines using sensor data.
2. **Visual Defect Detection:** Identifying normal and defective casting components using deep learning.
3. **Model Comparison & Evaluation:** Comparing different machine learning and deep learning models based on their performance metrics.

The project is developed using Python, Machine Learning, Deep Learning, and Streamlit.

---

## 🎯 Project Objectives

- Predict the remaining useful life of industrial engines.
- Detect casting defects automatically from images.
- Apply ANN, RNN, LSTM, CNN, and transfer learning techniques.
- Evaluate and compare model performance.
- Develop an interactive Streamlit dashboard.
- Support data-driven predictive maintenance and quality control.

---

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Computer Vision | CNN, MobileNetV2 |
| Model Evaluation | MAE, MSE, RMSE, R², Accuracy, Precision, Recall |
| Application | Streamlit |
| Development | Google Colab, VS Code |
| Version Control | Git, GitHub |

---

# 📊 Task 1: Turbofan Engine RUL Forecasting

## Objective

Predict the Remaining Useful Life (RUL) of turbofan engines using historical sensor readings.

RUL represents the estimated number of remaining operating cycles before an engine reaches the end of its useful life.

## Dataset

- NASA C-MAPSS FD001 dataset
- Engine operational settings
- 21 sensor measurements
- Engine ID and cycle information
- Target variable: RUL

## Data Preprocessing

- Data loading and inspection
- Missing value checking
- Feature selection
- Skewness analysis
- Feature transformation where required
- Train-test splitting
- Feature scaling using StandardScaler
- Sequence window creation for RNN and LSTM

## Models Implemented

- Artificial Neural Network (ANN)
- Recurrent Neural Network (RNN)
- Long Short-Term Memory (LSTM)

## Evaluation Metrics

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

## Key Insight

The ANN model achieved strong predictive performance in the latest recorded evaluation, with an R² score of approximately 0.996.

This indicates that the model captured the relationship between engine sensor measurements and remaining useful life effectively.

---

# 🏭 Task 2: Casting Defect Detection

## Objective

Automatically classify industrial casting images into two categories:

- Normal
- Defective

This task uses computer vision and deep learning to support automated manufacturing quality inspection.

## Dataset

Casting product image dataset:

| Dataset | Images |
|---|---:|
| Training | 6,633 |
| Testing | 715 |
| Total | 7,348 |

### Class Distribution

| Class | Training Images | Testing Images |
|---|---:|---:|
| Normal | 2,875 | 262 |
| Defective | 3,758 | 453 |

## Image Preprocessing

- Image loading
- Image resizing to 224 × 224
- Image normalization
- Stratified 80:20 training and validation split
- Batch size: 32
- Random seed: 42

## Models Implemented

**1. Custom CNN**

- Convolutional layers
- Batch Normalization
- Max Pooling
- Dropout
- Dense layers
- Sigmoid output layer

**2. Transfer Learning – MobileNetV2**

- Pretrained MobileNetV2 architecture
- Transfer learning
- Fine-tuning
- Data augmentation
- Class weighting
- Early stopping
- Model checkpointing

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- Confusion Matrix

## Key Insight

The project compares a custom CNN with MobileNetV2 to understand the effectiveness of transfer learning for industrial defect detection.

The comparison helps identify a suitable model for accurate and efficient casting defect classification.

---

# 📈 Task 3: Model Comparison & Evaluation

## Objective

Compare the trained models and identify suitable models for industrial predictive maintenance and defect detection.

## Models Compared

| Task | Models |
|---|---|
| RUL Prediction | ANN, RNN, LSTM |
| Casting Detection | Custom CNN, MobileNetV2 |

## Evaluation Metrics

**Regression Models:**
- MAE
- MSE
- RMSE
- R² Score

**Classification Models:**
- Accuracy
- Precision
- Recall
- Confusion Matrix

## Key Insights

- Regression metrics help measure the accuracy of engine life predictions.
- Classification metrics help evaluate the ability to identify defective casting images.
- Model comparison helps understand the strengths and limitations of different architectures.
- Transfer learning provides an alternative to training a CNN entirely from scratch.
- Model selection should consider prediction quality, execution time, and computational requirements.

---

# 🚀 Streamlit Application

The project includes an interactive multi-page Streamlit application.

### Application Pages

**Page 1 – EDA**
- Turbofan dataset analysis
- RUL distribution
- Sensor trends
- Casting class distribution
- Sample casting images

**Page 2 – Regression**
- Enter engine sensor readings
- Predict remaining useful life
- Display ANN predictions

**Page 3 – Defect Detection**
- Upload casting images
- Predict Normal or Defective
- Display prediction results

**Page 4 – Model Comparison**
- Compare regression models
- Compare classification models
- Display evaluation metrics
- Visualize model performance

---

# 📂 Project Structure

```text
Ferro_Vision/
│
├── app.py
│
├── pages/
│   ├── 1_EDA.py
│   ├── 2_Regression.py
│   ├── 3_Defect_Detection.py
│   └── 4_Model_Comparison.py
│
├── models/
│   ├── ann_rul_model.keras
│   ├── turbofan_scaler.joblib
│   ├── best_custom_cnn_casting.keras
│   ├── best_mobilenetv2.keras
│   └── model_comparison_metrics.csv
│
├── data/
│   ├── train_preprocessed.csv
│   └── val_preprocessed.csv
│
├── utils/
│   └── loaders.py
│
├── notebooks/
│   ├── 01_EDA_Preprocessing.ipynb
│   ├── 02_ANN_Model_Building.ipynb
│   ├── 03_RNN_Model_Building.ipynb
│   ├── 04_LSTM_Model_Building.ipynb
│   ├── 05_Casting_EDA_Preprocessing.ipynb
│   ├── 06_Custom_CNN.ipynb
│   └── 07_MobileNetV2.ipynb
│
├── requirements.txt
└── README.md
```

*Note: Adjust filenames and folders to match your final GitHub repository.*

---

# ⚙️ Installation & Setup Instructions

## Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

## Step 2: Open Project Folder

```bash
cd Ferro_Vision
```

## Step 3: Create Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

Windows:

```bash
venv\Scripts\activate
```

Linux / macOS:

```bash
source venv/bin/activate
```

## Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

## Step 5: Run Streamlit Application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

---

# 📦 Requirements

The main Python libraries include:

```text
numpy
pandas
matplotlib
seaborn
plotly
scikit-learn
tensorflow
streamlit
pillow
joblib
```

---

# 💡 Overall Project Insights

1. Sensor-based predictive maintenance can help estimate engine degradation and remaining useful life.
2. Deep learning models can automatically identify casting defects from industrial images.
3. ANN, RNN, and LSTM provide different approaches to time-series regression.
4. Custom CNN and MobileNetV2 offer different approaches to image classification.
5. Evaluation metrics are essential for selecting appropriate models.
6. Streamlit makes machine learning predictions accessible through an interactive application.

---

# 🔮 Future Enhancements

- Real-time sensor data integration.
- Improved RUL forecasting using advanced sequence models.
- Better casting defect localization.
- Model optimization for faster inference.
- Cloud deployment.
- Integration with industrial monitoring systems.

---

# 👩‍💻 Project Conclusion

Ferro Vision demonstrates the practical application of Machine Learning, Deep Learning, and Computer Vision in industrial environments.

By combining Remaining Useful Life forecasting, automated casting defect detection, and model evaluation, this project provides a foundation for predictive maintenance and intelligent quality inspection.

**The ultimate goal is to improve equipment reliability, reduce unexpected downtime, and support better manufacturing quality control.**