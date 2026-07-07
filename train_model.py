"""
train_model.py
================
Expert-level training pipeline for the Bengaluru House Price dataset.

Improvements over the original notebook:
1. More rigorous outlier removal:
   - sqft-per-bedroom sanity filter (removes absurdly small "apartments")
   - bathrooms > bedrooms + 2 removed (data-entry errors)
   - per-location price-per-sqft outlier removal using mean/std within each
     location (instead of a single global 10th/90th percentile cut, which
     unfairly removes valid data in cheap or expensive localities)
2. Rare locations (<10 listings) bucketed into "other" to control
   dimensionality of the one-hot encoding.
3. A proper sklearn ColumnTransformer + Pipeline (no data leakage, same
   transform used at train and inference time).
4. Multiple candidate models compared with k-fold cross-validation:
   Linear Regression, Ridge, Lasso, Random Forest, Gradient Boosting.
5. Hyperparameter tuning (GridSearchCV) on the strongest candidates.
6. Final hold-out test evaluation (R2, MAE, MAPE).
7. Model + metadata persisted with joblib for use in the Streamlit app.
"""

import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
DATA_PATH = "Bengaluru_House_Data.csv"


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------
def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    return df


# ---------------------------------------------------------------------------
# 2. Clean & engineer features
# ---------------------------------------------------------------------------
def convert_sqft_to_num(x):
    """Handle plain floats, 'a-b' ranges, and stray unit strings."""
    if isinstance(x, float):
        return x
    tokens = x.split("-")
    if len(tokens) == 2:
        try:
            return (float(tokens[0]) + float(tokens[1])) / 2
        except ValueError:
            return None
    try:
        return float(x)
    except ValueError:
        return None


def remove_bhk_sqft_outliers(df):
    """Drop rows where sqft-per-bedroom is unrealistically small (<300 sqft)."""
    return df[~(df["total_sqft"] / df["bedrooms"] < 300)]


def remove_price_per_sqft_outliers(df):
    """
    Remove price-per-sqft outliers *within each location* using mean +/- 1 std,
    rather than a single global percentile cut. This preserves legitimate
    variation between cheap and expensive localities.
    """
    out = pd.DataFrame()
    for location, sub_df in df.groupby("location"):
        m = np.mean(sub_df.price_per_sqft)
        st = np.std(sub_df.price_per_sqft)
        reduced_df = sub_df[
            (sub_df.price_per_sqft > (m - st)) & (sub_df.price_per_sqft <= (m + st))
        ]
        out = pd.concat([out, reduced_df], ignore_index=True)
    return out


def remove_bath_outliers(df):
    """A flat rarely has more bathrooms than bedrooms + 2."""
    return df[df["bath"] < df["bedrooms"] + 2]


def clean_and_engineer(df):
    df1 = df.drop(columns=["area_type", "society", "balcony", "availability"])
    df1 = df1.dropna()

    df1["bedrooms"] = df1["size"].apply(lambda x: int(x.split(" ")[0]))
    df1 = df1.drop(columns="size")

    df1["total_sqft"] = df1["total_sqft"].apply(convert_sqft_to_num)
    df1 = df1.dropna(subset=["total_sqft"])

    # Sanity bound: absurd bedroom counts (data errors) and bath counts
    df1 = df1[df1["bedrooms"] <= 20]
    df1 = df1[df1["bath"] < 12]

    # Clean up location text and bucket rare locations
    df1["location"] = df1["location"].apply(lambda x: x.strip())
    location_counts = df1["location"].value_counts()
    rare_locations = location_counts[location_counts <= 10].index
    df1["location"] = df1["location"].apply(
        lambda x: "other" if x in rare_locations else x
    )

    # Outlier removal (order matters: compute price_per_sqft first)
    df1 = remove_bhk_sqft_outliers(df1)
    df1["price_per_sqft"] = df1["price"] * 100000 / df1["total_sqft"]
    df1 = remove_price_per_sqft_outliers(df1)
    df1 = remove_bath_outliers(df1)
    df1 = df1.drop(columns="price_per_sqft")

    return df1.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Build pipeline
# ---------------------------------------------------------------------------
def build_preprocessor():
    categorical_features = ["location"]
    numeric_features = ["total_sqft", "bath", "bedrooms"]

    # Numeric features are scaled so that regularized linear models (Ridge/Lasso)
    # penalize all coefficients fairly. Without this, the L2/L1 penalty
    # disproportionately shrinks coefficients for large-magnitude features like
    # total_sqft relative to the 0/1 one-hot location dummies, badly hurting
    # Ridge/Lasso performance. Tree-based models are unaffected by scaling, so
    # it is safe to apply uniformly across all candidate models.
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "location_ohe",
                # dense output: dataset is small enough, and some candidate
                # models (HistGradientBoostingRegressor) require dense input
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
            ("numeric", StandardScaler(), numeric_features),
        ]
    )
    return preprocessor


# ---------------------------------------------------------------------------
# 4. Model selection
# ---------------------------------------------------------------------------
def compare_models(x_train, y_train, preprocessor):
    candidates = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Lasso": Lasso(alpha=1.0, random_state=RANDOM_STATE),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "HistGradientBoosting": HistGradientBoostingRegressor(random_state=RANDOM_STATE),
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    for name, model in candidates.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])
        # Note: n_jobs left at default (not -1) here to avoid nested
        # parallelism with models that already parallelize internally
        # (e.g. RandomForest), which can be slower or unstable.
        scores = cross_val_score(pipe, x_train, y_train, cv=kf, scoring="r2")
        results[name] = scores.mean()
        print(f"{name:<20s} CV R2 = {scores.mean():.4f} (+/- {scores.std():.4f})")

    best_name = max(results, key=results.get)
    print(f"\nBest candidate by CV R2: {best_name}")
    return best_name, candidates[best_name]


def tune_best_model(best_name, preprocessor, x_train, y_train):
    """Light hyperparameter search on the winning model family."""
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    param_grids = {
        "Ridge": {"model__alpha": [0.1, 1.0, 5.0, 10.0, 50.0]},
        "Lasso": {"model__alpha": [0.001, 0.01, 0.1, 1.0]},
        "RandomForest": {
            "model__n_estimators": [200, 400],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_leaf": [1, 2, 4],
        },
        "GradientBoosting": {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [2, 3, 4],
        },
        "HistGradientBoosting": {
            "model__max_iter": [150, 300],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [None, 6, 10],
        },
        "LinearRegression": {},
    }

    base_models = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(random_state=RANDOM_STATE),
        "Lasso": Lasso(random_state=RANDOM_STATE),
        "RandomForest": RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "HistGradientBoosting": HistGradientBoostingRegressor(random_state=RANDOM_STATE),
    }

    pipe = Pipeline([("preprocessor", preprocessor), ("model", base_models[best_name])])
    grid = param_grids[best_name]

    if not grid:
        pipe.fit(x_train, y_train)
        return pipe

    # n_jobs=-1 here is fine: GridSearchCV is the only layer parallelizing.
    search = GridSearchCV(pipe, grid, cv=kf, scoring="r2", n_jobs=-1)
    search.fit(x_train, y_train)
    print(f"Best params for {best_name}: {search.best_params_}")
    print(f"Best CV R2 after tuning: {search.best_score_:.4f}")
    return search.best_estimator_


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------
def main():
    print("Loading data...")
    df = load_data()

    print("Cleaning & engineering features...")
    df1 = clean_and_engineer(df)
    print(f"Rows after cleaning: {len(df1)} (from {len(df)} raw rows)")

    x = df1.drop(columns=["price"])
    y = df1["price"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor()

    print("\nComparing candidate models (5-fold CV)...")
    best_name, _ = compare_models(x_train, y_train, preprocessor)

    print(f"\nTuning hyperparameters for {best_name}...")
    best_pipeline = tune_best_model(best_name, preprocessor, x_train, y_train)

    print("\nEvaluating on held-out test set...")
    y_pred = best_pipeline.predict(x_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mape = mean_absolute_percentage_error(y_test, y_pred)

    print(f"Test R2   : {r2:.4f}")
    print(f"Test MAE  : {mae:.2f} (lakh INR)")
    print(f"Test MAPE : {mape * 100:.2f}%")

    # Refit best pipeline on ALL data before shipping (more data = better model)
    print("\nRefitting best model on the full cleaned dataset for deployment...")
    best_pipeline.fit(x, y)

    # Persist model
    joblib.dump(best_pipeline, "model.pkl")

    # Persist metadata needed by the Streamlit app (dropdown choices, ranges)
    metadata = {
        "model_name": best_name,
        "test_r2": round(r2, 4),
        "test_mae_lakhs": round(mae, 2),
        "test_mape_pct": round(mape * 100, 2),
        "locations": sorted(df1["location"].unique().tolist()),
        "total_sqft_min": float(df1["total_sqft"].min()),
        "total_sqft_max": float(df1["total_sqft"].max()),
        "bath_min": int(df1["bath"].min()),
        "bath_max": int(df1["bath"].max()),
        "bedrooms_min": int(df1["bedrooms"].min()),
        "bedrooms_max": int(df1["bedrooms"].max()),
    }
    with open("model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\nSaved model.pkl and model_metadata.json")
    print("Done.")


if __name__ == "__main__":
    main()
