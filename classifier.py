from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
)
import numpy as np

def load_and_scale():
    print("[ INPUT ] Loading Iris Benchmark dataset...")
    iris = load_iris()
    X, y = iris.data, iris.target
    class_names = iris.target_names
    feature_names = iris.feature_names

    print(f"  ✔ Samples   : {X.shape[0]}")
    print(f"  ✔ Features  : {X.shape[1]} → {feature_names}")
    print(f"  ✔ Classes   : {list(class_names)}")

    print("\n[ INPUT ] Splitting data (80% train / 20% test, shuffled)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True
    )
    print(f"  ✔ Training samples : {len(X_train)}")
    print(f"  ✔ Testing samples  : {len(X_test)}")

    print("\n[ INPUT ] Applying StandardScaler (mean=0, variance=1)...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)      
    print("  ✔ Scaling complete — data balanced for KNN distance calculation")

    return X_train_scaled, X_test_scaled, y_train, y_test, class_names, scaler

def train_and_predict(X_train, X_test, y_train, k=5):
    print(f"\n[ PROCESS ] Instantiating KNN model (K={k})...")
    model = KNeighborsClassifier(n_neighbors=k)

    print("[ PROCESS ] Fitting model on training data (memorizing the map)...")
    model.fit(X_train, y_train)

    print("[ PROCESS ] Predicting on test data (applying logic)...")
    predictions = model.predict(X_test)

    return model, predictions

def evaluate(y_test, predictions, class_names):
    print("\n[ OUTPUT ] ─── Model Evaluation Report ───────────────────────")

    acc = accuracy_score(y_test, predictions)
    f1  = f1_score(y_test, predictions, average="weighted")

    print(f"\n  Accuracy : {acc * 100:.2f}%")
    print(f"  F1 Score : {f1:.4f}  (weighted — the real metric)")

    cm = confusion_matrix(y_test, predictions)
    print("\n  Confusion Matrix:")
    print(f"  {'':12}", end="")
    for name in class_names:
        print(f"  {name:12}", end="")
    print()
    for i, row in enumerate(cm):
        print(f"  {class_names[i]:12}", end="")
        for val in row:
            tp_marker = " ← TP" if class_names[i] == class_names[i] else ""
            print(f"  {val:<12}", end="")
        print()

    print("\n  Classification Report (Precision / Recall / F1 per class):")
    report = classification_report(y_test, predictions, target_names=class_names)
    for line in report.splitlines():
        print("    " + line)

    return acc, f1

def predict_custom(model, scaler, class_names):
    print("[ LIVE ] ─── Custom Flower Prediction ────────────────────────")
    print("  Enter flower measurements to classify:")

    try:
        sl = float(input("  Sepal Length (cm) [e.g. 5.1]: "))
        sw = float(input("  Sepal Width  (cm) [e.g. 3.5]: "))
        pl = float(input("  Petal Length (cm) [e.g. 1.4]: "))
        pw = float(input("  Petal Width  (cm) [e.g. 0.2]: "))

        sample = np.array([[sl, sw, pl, pw]])
        sample_scaled = scaler.transform(sample)
        pred = model.predict(sample_scaled)[0]
        proba = model.predict_proba(sample_scaled)[0]

        print(f"\n  🌸 Prediction   : {class_names[pred].upper()}")
        print(f"  📊 Confidence   :")
        for name, prob in zip(class_names, proba):
            bar = "█" * int(prob * 20)
            print(f"     {name:12} {prob*100:5.1f}%  {bar}")
    except ValueError:
        print("  ⚠ Invalid input — skipping live prediction.")

def main():
    
    X_train, X_test, y_train, y_test, class_names, scaler = load_and_scale()
    model, predictions = train_and_predict(X_train, X_test, y_train, k=5)
    acc, f1 = evaluate(y_test, predictions, class_names)

    print("\n[ DONE ] Pipeline complete.")
    print(f"  Model achieved {acc*100:.1f}% accuracy and {f1:.4f} F1 score.")
    print("  Ready for live predictions.\n")

    try:
        go = input("  Would you like to classify a custom flower? (y/n): ").strip().lower()
        if go == "y":
            predict_custom(model, scaler, class_names)
    except KeyboardInterrupt:
        pass
    
if __name__ == "__main__":
    main()