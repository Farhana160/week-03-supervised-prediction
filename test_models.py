import sys
from pathlib import Path
import numpy as np
import pytest
from sklearn.datasets import load_wine
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from regression.regression_comparison import build_dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def test_wine_prediction_shape_and_allowed_classes():
    wine = load_wine()
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    model.fit(wine.data, wine.target)
    predictions = model.predict(wine.data[:4])
    assert predictions.shape == (4,)
    assert set(predictions).issubset(set(wine.target))

def test_regression_prediction_shape():
    data = build_dataset()
    model = LinearRegression().fit(data[["distance_km"]], data["delivery_time_minutes"])
    assert model.predict([[5]]).shape == (1,)

def test_synthetic_data_has_20_rows_and_duplicates_are_valid():
    data = build_dataset()
    assert len(data) == 20
    duplicated = np.array([[5], [5]])
    model = LinearRegression().fit(data[["distance_km"]], data["delivery_time_minutes"])
    preds = model.predict(duplicated)
    assert preds[0] == pytest.approx(preds[1])

def test_empty_prediction_input_is_rejected():
    data = build_dataset()
    model = LinearRegression().fit(data[["distance_km"]], data["delivery_time_minutes"])
    with pytest.raises(ValueError):
        model.predict(np.empty((0, 1)))

def test_zero_and_negative_distances_produce_numeric_predictions():
    data = build_dataset()
    model = LinearRegression().fit(data[["distance_km"]], data["delivery_time_minutes"])
    predictions = model.predict(np.array([[0], [-2]]))
    assert predictions.shape == (2,)
    assert np.issubdtype(predictions.dtype, np.number)
