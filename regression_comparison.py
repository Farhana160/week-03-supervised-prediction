from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

def build_dataset():
    # Fictional, self-created teaching data; delivery time is measured in minutes.
    return pd.DataFrame({
        "distance_km": list(range(1, 21)),
        "delivery_time_minutes": [12, 15, 18, 20, 23, 25, 29, 31, 34, 36,
                                  40, 42, 46, 49, 52, 56, 59, 63, 67, 72]
    })

def main():
    data = build_dataset()
    X = data[["distance_km"]]
    y = data["delivery_time_minutes"]
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42
    )

    models = {
        "Dummy Regressor (mean)": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Polynomial Regression (degree=2)": make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False),
            StandardScaler(),
            LinearRegression()
        ),
    }
    lines = [
        "FICTIONAL DELIVERY-TIME REGRESSION RESULTS",
        "Data provenance: 20 self-created synthetic rows; not real delivery records.",
        "Feature: distance_km. Target: delivery_time_minutes (numeric).",
        f"Split sizes: train={len(X_train)}, validation={len(X_val)}, test={len(X_test)}",
        "", "Validation metrics (same validation rows for every model):"
    ]
    val_mae = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        mae = mean_absolute_error(y_val, pred)
        rmse = np.sqrt(mean_squared_error(y_val, pred))
        r2 = r2_score(y_val, pred)
        val_mae[name] = mae
        lines.append(f"{name}: MAE={mae:.3f}, RMSE={rmse:.3f}, R2={r2:.3f}")

    best_name = min(val_mae, key=val_mae.get)
    best = models[best_name]
    # Refit on all development rows before one final held-out evaluation.
    X_dev = pd.concat([X_train, X_val])
    y_dev = pd.concat([y_train, y_val])
    best.fit(X_dev, y_dev)
    test_pred = best.predict(X_test)
    lines += [
        "", f"Selected using lowest validation MAE: {best_name}",
        f"Held-out test MAE: {mean_absolute_error(y_test, test_pred):.3f}",
        "Held-out actual vs predicted (minutes):"
    ]
    for actual, predicted in zip(y_test, test_pred):
        lines.append(f"actual={actual:.1f}, predicted={predicted:.2f}")

    lines += ["", "Controlled variation: polynomial degree, evaluated on validation data only:"]
    for degree in (1, 2, 3):
        candidate = make_pipeline(
            PolynomialFeatures(degree=degree, include_bias=False),
            StandardScaler(),
            LinearRegression()
        )
        candidate.fit(X_train, y_train)
        pred = candidate.predict(X_val)
        lines.append(f"degree={degree}: validation MAE={mean_absolute_error(y_val, pred):.3f}")

    lines += [
        "", "Observation: the dummy model is a baseline that predicts a constant mean.",
        "Linear and polynomial models use distance to estimate a numeric duration.",
        "Limitation: this tiny synthetic dataset omits traffic, weather, restaurant delays and other real factors."
    ]
    (OUT / "regression_results.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
