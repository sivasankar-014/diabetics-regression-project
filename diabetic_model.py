
import pandas as pd
import joblib

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# 1. Load Dataset
X, y = load_diabetes(return_X_y=True, as_frame=True)

print("Dataset Shape:", X.shape)

# 2. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Create Pipeline
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("reg", RandomForestRegressor(random_state=42))
])

# 4. Hyperparameter Tuning
param_grid = {
    "reg__n_estimators": [50, 100, 200],
    "reg__max_depth": [None, 5, 10, 15],
    "reg__min_samples_split": [2, 5, 10]
}

grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring="r2",
    n_jobs=1
)

grid.fit(X_train, y_train)

# 5. Best Model
best_model = grid.best_estimator_

print("\nBest Parameters:")
print(grid.best_params_)

# 6. Prediction
y_pred = best_model.predict(X_test)

# 7. Evaluation
print("\nModel Performance")
print("R2 Score:", round(r2_score(y_test, y_pred), 3))
print("RMSE:", round(mean_squared_error(y_test, y_pred) ** 0.5, 3))
print("MAE:", round(mean_absolute_error(y_test, y_pred), 3))

# 8. Feature Importance
importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": best_model.named_steps["reg"].feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance", ascending=False
)

print("\nFeature Importance:")
print(importance_df)

# 9. Save Model
joblib.dump(best_model, "model.pkl")

print("\nModel saved successfully!")
