
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("Data/data.csv")

print("DATASET LOADED SUCCESSFULLY!")
print("\nFirst 5 Rows:")
print(df.head())


print("\nDataset Shape:")
print(df.shape)


print("\nColumn Names:")
print(df.columns.tolist())


print("\nDataset Information:")
print(df.info())


print("\nMissing Values:")
print(df.isnull().sum())


df = df.drop(columns=["id", "Unnamed: 32"])


df["diagnosis"] = df["diagnosis"].map({
    "M": 1,
    "B": 0
})


print("\nAfter Removing Unnecessary Columns:")
print(df.head())

print("\nUpdated Dataset Shape:")
print(df.shape)


print("\nDiagnosis Distribution:")
print(df["diagnosis"].value_counts())


print("\nMissing Values After Preprocessing:")
print(df.isnull().sum().sum())



from sklearn.model_selection import train_test_split


X = df.drop("diagnosis", axis=1)
y = df["diagnosis"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTRAIN-TEST SPLIT")

print("Training Features Shape:", X_train.shape)
print("Testing Features Shape:", X_test.shape)

print("Training Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)



from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()


X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

print("\nFEATURE SCALING COMPLETED!")

print("Training Data Shape:", X_train_scaled.shape)
print("Testing Data Shape:", X_test_scaled.shape)

print("\nFirst 5 Scaled Training Rows:")
print(X_train_scaled[:5])


from sklearn.linear_model import LogisticRegression


model = LogisticRegression(max_iter=10000)

model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)


y_prob = model.predict_proba(X_test_scaled)[:, 1]

print("\nLOGISTIC REGRESSION MODEL TRAINED SUCCESSFULLY!")

print("\nFirst 10 Actual Values:")
print(y_test.iloc[:10].values)

print("\nFirst 10 Predicted Values:")
print(y_pred[:10])


from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred)

recall = recall_score(y_test, y_pred)

f1 = f1_score(y_test, y_pred)


print("\nMODEL EVALUATION RESULTS")

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Benign", "Malignant"]
))


from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

print("\nCONFUSION MATRIX:")
print(cm)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Benign", "Malignant"],
    yticklabels=["Benign", "Malignant"]
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix - Logistic Regression")

plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()



from sklearn.metrics import roc_curve, roc_auc_score

# Calculate ROC curve and AUC score
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = roc_auc_score(y_test, y_prob)

print("\nROC-AUC SCORE:")
print(roc_auc)

# Plot ROC curve
plt.figure(figsize=(7, 5))

plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray",
         label="Random Classifier")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Logistic Regression")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("roc_curve.png")
plt.show()



from sklearn.metrics import precision_score, recall_score, confusion_matrix
custom_threshold = 0.3
y_pred_custom = (y_prob >= custom_threshold).astype(int)

custom_precision = precision_score(y_test, y_pred_custom)
custom_recall = recall_score(y_test, y_pred_custom)

print("\nTHRESHOLD TUNING:")
print("Custom Threshold:", custom_threshold)
print("Precision:", custom_precision)
print("Recall:", custom_recall)

print("\nConfusion Matrix at Custom Threshold:")
print(confusion_matrix(y_test, y_pred_custom))


z = np.linspace(-10, 10, 200)

sigmoid = 1 / (1 + np.exp(-z))

plt.figure(figsize=(7, 5))
plt.plot(z, sigmoid)

plt.title("Sigmoid Function")
plt.xlabel("Input (z)")
plt.ylabel("Probability")
plt.grid(True)

plt.tight_layout()
plt.savefig("sigmoid_function.png")
plt.show()
