from pathlib import Path
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

def main():
    wine = load_wine()
    X, y = wine.data, wine.target
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
    }
    lines = [
        "WINE CLASSIFICATION RESULTS",
        f"Dataset: scikit-learn built-in Wine dataset; {len(X)} rows, {X.shape[1]} features, 3 classes",
        f"Split sizes: train={len(X_train)}, validation={len(X_val)}, test={len(X_test)}",
        "Target: wine class (category); features: 13 chemical measurements.",
        "",
        "Validation accuracy:"
    ]
    scores = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        scores[name] = accuracy_score(y_val, pred)
        lines.append(f"{name}: {scores[name]:.4f}")

    chosen_name = max(scores, key=scores.get)
    chosen = models[chosen_name]
    # Refit selected pipeline on train + validation before the final held-out test.
    import numpy as np
    X_dev = np.concatenate([X_train, X_val])
    y_dev = np.concatenate([y_train, y_val])
    chosen.fit(X_dev, y_dev)
    test_pred = chosen.predict(X_test)
    test_acc = accuracy_score(y_test, test_pred)
    lines += [
        "", f"Selected using validation accuracy: {chosen_name}",
        f"Held-out test accuracy: {test_acc:.4f}",
        "", "Held-out classification report:",
        classification_report(y_test, test_pred, target_names=wine.target_names, zero_division=0),
        "Note: this is a small teaching dataset, not evidence of performance in a real deployment."
    ]
    (OUT / "classification_results.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
