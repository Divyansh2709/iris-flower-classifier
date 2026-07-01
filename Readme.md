# 🌸 Data Classification Using AI

---

## 📌 Project Overview

This project builds a complete **Iris Flower Classification Pipeline** using the K-Nearest Neighbors (KNN) algorithm. The program loads the Iris dataset (150 flower samples across 3 species), scales the 4 measurement features using StandardScaler, splits the data 80/20 into training and testing sets, trains a KNN model with K=5, and evaluates it using a Confusion Matrix and F1 Score. After evaluation, it also supports live prediction — you enter real flower measurements (sepal length, sepal width, petal length, petal width in cm) and the model classifies the species with confidence percentages. The final model achieves **100% accuracy and an F1 Score of 1.0** on the test set.

---

## 🎯 Goal

Build a basic classification model that loads a dataset, scales features, splits into train/test sets, trains a KNN classifier, and evaluates it using a Confusion Matrix and F1 Score.

---

## ✅ Key Requirements

| Requirement | Implementation |
|---|---|
| **Load a dataset** | Iris Benchmark via `sklearn.datasets.load_iris()` |
| **Understand the data** | 150 samples, 3 classes, 4 features printed on load |
| **Feature Scaling** | `StandardScaler` → mean=0, variance=1 |
| **Train-Test Split** | 80% training / 20% testing, shuffled (`random_state=42`) |
| **Classification Algorithm** | K-Nearest Neighbors (`K=5`) |
| **Evaluation** | Confusion Matrix + F1 Score + Classification Report |

---

## 🧠 Key Concepts

### The Iris Benchmark Dataset
The standard entry point for classification — 150 flower measurements across 3 species:

| Property | Value |
|---|---|
| Samples | 150 (balanced — 50 per class) |
| Classes | Setosa, Versicolor, Virginica |
| Features | Sepal Length, Sepal Width, Petal Length, Petal Width |

### The Gatekeeper Rule: Feature Scaling
Raw features have different scales (e.g. sepal length 4–8 cm vs petal width 0–2.5 cm). Without scaling, larger features dominate KNN's distance calculation, creating bias. `StandardScaler` normalises everything to mean=0, variance=1 — giving all features equal weight.

> ⚠️ Critical: Scaler is **fit only on training data**, then applied to test data. Fitting on test data would be data leakage.

### The Algorithm: K-Nearest Neighbors
KNN classifies a new point by finding its K nearest training examples and taking a majority vote. The Proximity Principle: *similar things exist in close proximity.*

- **K=1** → Overfitting (noise-sensitive)
- **K=100** → Underfitting (too generic)
- **K=5** → The Elbow (optimal balance)

### The IPO Framework

```
INPUT                    PROCESS                   OUTPUT
─────────────────        ─────────────────         ─────────────────
Iris Domain         →    Train-Test Split      →   Confusion Matrix
Feature Scaling          KNN Algorithm             F1 Score
```

### Why F1 Score Over Accuracy?
Accuracy is the "accuracy mirage" — on imbalanced datasets, a model predicting only the majority class achieves high accuracy while being useless. F1 Score (the harmonic mean of Precision and Recall) reveals the truth.

- **Precision** → Of all predicted positives, how many were real? (Spam filter trustworthiness)
- **Recall** → Of all real positives, how many did we catch? (Medical diagnosis sensitivity)
- **F1 Score** → Balanced trade-off between both

---

## 🗂️ Project Structure

```
Chatbot/
│
├── classifier.py     # Main ML pipeline script
└── README_P2.md      # Project documentation
```

---

## ▶️ How to Run

**Step 1 — Install dependencies** (one time only):
```bash
pip install scikit-learn numpy
```

**Step 2 — Run the classifier:**
```bash
python classifier.py
```

---

## 📊 Sample Output

```
[ INPUT ] Loading Iris Benchmark dataset...
  ✔ Samples   : 150
  ✔ Features  : 4
  ✔ Classes   : ['setosa', 'versicolor', 'virginica']

[ INPUT ] Splitting data (80% train / 20% test, shuffled)...
  ✔ Training samples : 120
  ✔ Testing samples  : 30

[ PROCESS ] Instantiating KNN model (K=5)...
[ PROCESS ] Fitting model on training data...
[ PROCESS ] Predicting on test data...

[ OUTPUT ] Model Evaluation Report
  Accuracy : 100.00%
  F1 Score : 1.0000

  Confusion Matrix:
                setosa   versicolor  virginica
  setosa          10         0          0
  versicolor       0         9          0
  virginica        0         0         11
```

---

## 🌸 Live Prediction Feature

After evaluation, the program lets you input custom flower measurements and classifies the species with confidence percentages:

```
Sepal Length (cm): 5.1
Sepal Width  (cm): 3.5
Petal Length (cm): 1.4
Petal Width  (cm): 0.2

🌸 Prediction   : SETOSA
📊 Confidence:
   setosa       98.0%  ████████████████████
   versicolor    2.0%
   virginica     0.0%
```

---

## 🛠️ Skills Demonstrated

- Supervised learning pipeline (end-to-end)
- Data handling with scikit-learn
- Feature scaling and data leakage prevention
- Train-test split with shuffle
- KNN algorithm and hyperparameter tuning (K)
- Model evaluation: Confusion Matrix, Precision, Recall, F1 Score
- Live prediction on unseen data

---

## 📦 Dependencies

```
scikit-learn
numpy
```

---
