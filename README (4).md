
# 🔧 Ferro Vision: Remaining Useful Life Forecasting & Visual Defect Detection

An End-to-End Machine Learning and Deep Learning Project for Predictive Maintenance and Industrial Casting Defect Detection.

## 📌 Project Overview

**Ferro Vision** is an intelligent industrial analytics application that combines predictive maintenance and computer vision to improve industrial equipment reliability and manufacturing quality.

The project focuses on two major industrial applications:

1. **Turbofan Engine Remaining Useful Life (RUL) Prediction** – Predicting the remaining operational life of turbofan engines using sensor data.
2. **Casting Product Defect Detection** – Classifying industrial casting images into Defective and Normal (OK) categories using Deep Learning.

The project integrates data analysis, preprocessing, ANN, RNN, LSTM, CNN, MobileNetV2, model evaluation, and an interactive Streamlit application.

## 🎯 Project Objectives

- Predict the Remaining Useful Life of turbofan engines.
- Analyze sensor trends and engine degradation patterns.
- Compare ANN, SimpleRNN, and LSTM models.
- Detect defective and normal casting products using image classification.
- Compare CNN-based deep learning models.
- Develop an interactive Streamlit dashboard.
- Support predictive maintenance and automated quality inspection.

## 📊 Project Tasks

### Task 1: Turbofan Engine RUL Prediction

**Problem Type:** Regression

**Dataset:** NASA C-MAPSS Turbofan Engine Dataset

**Objective:** Estimate the Remaining Useful Life (RUL) of turbofan engines using operational settings and sensor measurements.

**Data Processing:**
- Data cleaning and preprocessing
- Exploratory Data Analysis
- Sensor trend visualization
- Feature selection
- Feature scaling
- Train-test splitting

**Models Developed:**
- Artificial Neural Network (ANN)
- Simple Recurrent Neural Network (SimpleRNN)
- Long Short-Term Memory (LSTM)

**Model Performance Comparison**

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| ANN | 44.67 | 62.77 | 0.5403 |
| SimpleRNN | 38.43 | 52.18 | 0.6325 |
| LSTM | 38.50 | 54.80 | 0.5947 |

**Key Insight:**

SimpleRNN achieved the best performance among the three models based on the reported MAE, RMSE, and R² metrics.

### Task 2: Casting Product Defect Detection

**Problem Type:** Binary Image Classification

**Dataset:** Casting Product Image Dataset

**Objective:** Automatically identify defective and normal casting products using industrial images.

**Dataset Information:**
- Total Images: 7,348
- Training Images: 6,633
- Testing Images: 715
- Image Size: 300 × 300
- Classes: Defective and Normal (OK)

**Dataset Distribution:**

| Category | Training | Testing |
|---|---:|---:|
| Defective | 3,758 | 453 |
| Normal | 2,875 | 262 |
| Total | 6,633 | 715 |

**Preprocessing:**
- Image loading and indexing
- Image resizing to 224 × 224
- Image normalization
- Train-validation splitting
- Data augmentation

**Models Developed:**
- Custom CNN
- MobileNetV2
- VGG16

**Model Performance**

| Model | Accuracy |
|---|---:|
| Custom CNN | 99.40% |
| MobileNetV2 | 99.40% |
| VGG16 | 99.55% (Validation) |

Additional Custom CNN test metrics:

| Metric | Score |
|---|---:|
| Precision | 98.96% |
| Recall | 99.65% |
| F1-Score | 99.31% |
| ROC-AUC | 99.98% |

**Key Insight:**

The Custom CNN and MobileNetV2 achieved approximately 99.40% test accuracy. VGG16 achieved 99.55% validation accuracy. These figures are from different evaluation splits and should not be treated as a direct test-set comparison.

### Task 3: Model Comparison and Industrial Analytics

**Objective:** Compare model performance and provide useful insights for predictive maintenance and industrial quality inspection.

**Analysis Includes:**
- ANN vs SimpleRNN vs LSTM comparison
- CNN vs MobileNetV2 vs VGG16 comparison
- MAE, RMSE, and R² evaluation
- Accuracy, Precision, Recall, and F1-score
- Confusion matrix
- ROC curve
- Prediction visualization
- Sensor trend analysis

**Key Insight:**

Combining time-series forecasting and computer vision provides two complementary approaches to industrial monitoring: predicting equipment failure risk and identifying manufacturing defects.

## 📈 Visualizations

The project includes the following visualizations:

### Turbofan Engine Analysis
- Sensor distributions
- Engine cycle trends
- Sensor degradation patterns
- Correlation heatmap
- Actual vs Predicted RUL
- Model performance comparison

### Casting Image Analysis
- Sample defective images
- Sample normal images
- Class distribution
- Confusion matrix
- ROC curve
- Model accuracy comparison

## 🛠️ Technologies Used

| Category | Tools |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras, PyTorch |
| Image Classification | CNN, MobileNetV2, VGG16 |
| Regression | ANN, SimpleRNN, LSTM |
| Web Application | Streamlit |
| Model Storage | Keras, Joblib |
| Development | Google Colab, Jupyter Notebook |
| Version Control | Git, GitHub |

## 📁 Project Structure

```text
Ferro_Vision/
│
├── app.py
│
├── notebooks/
│   ├── 01_Turbofan_EDA.ipynb
│   ├── 02_Turbofan_ANN.ipynb
│   ├── 03_Turbofan_RNN_LSTM.ipynb
│   ├── 04_Casting_EDA.ipynb
│   └── 05_Casting_CNN.ipynb
│
├── models/
│   ├── ann_rul_model.keras
│   ├── best_custom_cnn_casting.keras
│   └── turbofan_scaler.joblib
│
├── pages/
│   ├── 1_EDA.py
│   ├── 2_Regression.py
│   └── 3_Image_Classification.py
│
├── utils/
│   └── loaders.py
│
├── data/
│   └── casting_data/
│       ├── train/
│       │   ├── normal/
│       │   └── defective/
│       └── test/
│           ├── normal/
│           └── defective/
│
├── images/
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### Step 1: Clone the GitHub Repository

```bash
https://github.com/1994panju-tech/1.-Ferro-Vision-RUL-Prediction-Defect-Detection.git
```

### Step 2: Navigate to Project Folder

```bash
1. Ferro Vision – RUL Prediction & Defect Detection
```

### Step 3: Create Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### Step 4: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 5: Configure Dataset and Models

Place the trained models inside the `models/` directory.

Configure the dataset paths in the application to point to the extracted casting dataset and turbofan dataset.

### Step 6: Run Streamlit Application

```bash
streamlit run app.py
```

Open the application:

`http://localhost:8501`

## 🖥️ Streamlit Application

Ferro Vision provides an interactive three-page application.

**Page 1: Exploratory Data Analysis (EDA)**
- Turbofan dataset analysis
- Casting dataset analysis
- Data distributions
- Sensor trends
- Image samples

**Page 2: Regression – RUL Prediction**
- ANN-based RUL prediction
- Engine sensor input
- Remaining Useful Life estimation
- Model performance analysis

**Page 3: Image Classification**
- Upload casting product image
- Predict Defective or Normal
- Display classification result
- View model prediction

## 💾 Saved Models

| Model | File Format |
|---|---|
| ANN RUL Model | `.keras` |
| Custom CNN Casting Model | `.keras` |
| Turbofan Scaler | `.joblib` |

Additional RNN, LSTM, MobileNetV2, and VGG16 checkpoints are retained for model comparison.

## 🚀 Future Enhancements

- Deploy the application on Streamlit Community Cloud.
- Integrate real-time industrial sensor data.
- Develop real-time equipment health monitoring.
- Improve RUL prediction with advanced sequence models.
- Implement automated defect inspection.
- Add explainable AI techniques.
- Develop predictive maintenance alerts.

## 🎓 Learning Outcomes

Through this project, I gained practical experience in:

- Data cleaning and exploratory data analysis.
- Feature engineering and preprocessing.
- Regression and time-series forecasting.
- Artificial Neural Networks and Recurrent Neural Networks.
- CNN-based image classification.
- Transfer learning using MobileNetV2 and VGG16.
- Model evaluation and comparison.
- Streamlit application development.
- Model saving and deployment preparation.
- Git and GitHub project management.

## 👩‍💻 Author

**Panjusahaganesh**

Aspiring Data Scientist | Data Analyst

**Technical Skills:** Python | SQL | Statistics | Machine Learning | Deep Learning | Pandas | NumPy | Power BI | Streamlit

## ⭐ Conclusion

Ferro Vision demonstrates the practical application of Machine Learning and Deep Learning in industrial predictive maintenance and automated quality inspection.

By combining turbofan engine Remaining Useful Life forecasting with casting defect detection, this project provides an integrated approach to improving equipment reliability and manufacturing quality.

**If you find this project useful, please give this repository a ⭐ on GitHub!**


