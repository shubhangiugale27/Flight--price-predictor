
from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Project folder
BASE_DIR = Path(__file__).resolve().parent

# Load dataset
data = pd.read_csv(BASE_DIR / "Clean_Dataset.csv")

# Select features
features = [
    "airline",
    "source_city",
    "destination_city",
    "class",
    "duration",
    "days_left"
]

X = data[features]
y = data["price"]

categorical = [
    "airline",
    "source_city",
    "destination_city",
    "class"
]

numerical = ["duration", "days_left"]

# Preprocessing
preprocessor = ColumnTransformer([
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical),

    ("num", SimpleImputer(strategy="median"), numerical)
])

# Smaller Random Forest model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=40,
        max_depth=16,
        min_samples_leaf=5,
        max_leaf_nodes=1000,
        max_features=0.8,
        random_state=42,
        n_jobs=-1
    ))
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train
print("Training started...")

model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

print("\nModel Training Completed!")
print("Mean Absolute Error:", mean_absolute_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))

# Save compressed model
model_path = BASE_DIR / "model.joblib"

joblib.dump(model, model_path, compress=3)

# Display file size
size_mb = model_path.stat().st_size / (1024 * 1024)

print("\nModel saved successfully!")
print(f"Model size: {size_mb:.2f} MB")
