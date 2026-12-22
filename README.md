# Sheet 3 – Hands-On Code Walkthrough

This folder reproduces the supplied Sheet 3 examples as separate runnable Python files.

## 1. Setup

From the project root, activate your virtual environment and install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

## 2. Run the supplied walkthrough

```bash
python sheet3_walkthrough/lesson.py
```

This runs the Iris classification example (Logistic Regression, KNN and SVM) and the Diabetes regression example (Linear Regression and Polynomial Regression). It prints test accuracy and mean absolute error.

## 3. Run the additional supervised comparison

```bash
python sheet3_walkthrough/supervised_comparison.py
```

This compares Dummy, Linear and Quadratic regression using five-fold development cross-validation on the Diabetes dataset, then compares Dummy, Logistic Regression, KNN and SVM classifiers using five-fold macro-F1 cross-validation on the Iris dataset. As stated in Sheet 3, this example prints development cross-validation results and does not use the test set to select a winner.

## 4. Run the prediction-contract example

```bash
python sheet3_walkthrough/prediction_contract.py
```

Expected behavior: input shape `(2, 1)`, predictions approximately `[15. 17.]`, coefficient approximately `[2.]`, and intercept approximately `5.0`. This checks that prediction input is two-dimensional (observations by features).

## Guided practice observations from Sheet 3

- **3.1 Prediction target:** bill total is regression; late/on-time is classification. Without late/on-time labels, do not train a supervised late classifier.
- **3.2 Development split:** with 30 customers and four rows each, a 24-customer/6-customer split gives 96 development rows and 24 test rows. Split by customer when the goal is unseen customers.
- **3.3 Residuals:** actual minus predicted gives `-10, 10, -5`; MAE is `25/3 ≈ 8.33`. Increasing every prediction by 10 gives residuals `-20, 0, -15` and MAE `35/3 ≈ 11.67`.
- **3.4 Polynomial behavior:** for `y = 1 + 2x + 0.5x²`, inputs `0, 2, 4` produce `1, 7, 17`; input 20 produces 241. Extrapolation can become extreme.
- **3.5 Threshold:** at threshold 0.5, predictions are `[0,0,1,1]` with two correct; at 0.8, `[0,0,0,1]` with three correct; at 0.4, `[0,1,1,1]` with three correct. Choose thresholds using validation data.
- **3.6 KNN tie:** at query 4, points 3 and 5 are closest and the third neighbor is ambiguous because of a tie at distance 4. At query 4.2, the three nearest points are 5, 3 and 8, giving class B by majority.
- **3.7 SVM scaling:** raw distances can be dominated by features with larger numeric ranges; use scaling in a pipeline.
- **3.8 Validation evidence:** macro-F1 means 0.70, 0.79 and 0.80 with spreads 0.02, 0.03 and 0.12 do not imply an automatic winner; the last candidate is less stable.

The Diabetes dataset is used only as a numerical benchmark, not medical advice. These are teaching examples, not deployment evidence.
