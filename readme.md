# Task 4: Classification with Logistic Regression

## Project Overview
This project focuses on building a binary classification model using Logistic Regression. The model predicts whether a breast tumor is **Benign (non-cancerous)** or **Malignant (cancerous)** based on features from the Breast Cancer Wisconsin Diagnostic Dataset.

The project demonstrates data preprocessing, feature scaling, model training, evaluation, threshold tuning, and visualization.

## Objective
- Build a binary classification model using Logistic Regression.
- Understand and implement the sigmoid function.
- Split data into training and testing sets.
- Standardize the input features.
- Evaluate model performance using classification metrics.
- Understand the effect of changing the classification threshold.

## Dataset
**Dataset:** Breast Cancer Wisconsin Diagnostic Dataset

The dataset contains 569 records and 30 numerical input features describing characteristics of cell nuclei.

- **Benign (B):** Represented as 0.
- **Malignant (M):** Represented as 1.

The ID column and empty `Unnamed: 32` column were removed during preprocessing.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Project Structure

```text
TASK 4/
│
├── Data/
│   └── data.csv
│
├── outputs/
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── sigmoid_function.png
│
├── main.py
└── README.md
```

## Methodology

### 1. Data Loading
Loaded the dataset using Pandas and examined its structure, columns, and missing values.

### 2. Data Preprocessing
- Removed unnecessary ID and empty columns.
- Converted diagnosis labels into numerical values.
- Assigned 1 to Malignant and 0 to Benign.

### 3. Train-Test Split
Split the dataset into:
- 80% training data
- 20% testing data

Stratified splitting was used to maintain class proportions.

### 4. Feature Scaling
Applied StandardScaler to standardize the features. The scaler was fitted only on the training data and then applied to the testing data.

### 5. Model Training
Trained a Logistic Regression model using Scikit-learn.

### 6. Model Evaluation
Evaluated the model using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC Score

### 7. Threshold Tuning
Experimented with a custom classification threshold of 0.3 instead of the default 0.5 to understand its effect on precision and recall.

### 8. Sigmoid Function
Visualized the sigmoid function, which converts model outputs into probability values between 0 and 1.

## Visualizations

The project generates the following graphs:

1. **Confusion Matrix:** Displays correct and incorrect predictions.
2. **ROC Curve:** Shows the model's classification performance at different thresholds.
3. **Sigmoid Function:** Demonstrates how the sigmoid function maps values to probabilities.

## How to Run the Project

1. Clone or download this repository.
2. Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

3. Run the Python file:

```bash
python main.py
```

## Conclusion

This project demonstrates how Logistic Regression can be used for binary classification. It provides practical experience in preprocessing data, standardizing features, training a classification model, evaluating its performance, and understanding threshold selection.

The project also highlights the importance of precision, recall, ROC-AUC, and the sigmoid function in classification problems.

**Note:** This project is developed for educational purposes only and is not intended for real-world medical diagnosis.

## Author
Amal Naweed Madre