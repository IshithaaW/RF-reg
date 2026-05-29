# =====================================================
# app.py
# Random Forest Regression - Housing Dataset
# =====================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import os

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.preprocessing import (
    StandardScaler
)

from sklearn.ensemble import (
    RandomForestRegressor
)

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# =====================================================
# Page Configuration
# =====================================================

st.set_page_config(
    page_title="Random Forest Regression",
    layout="wide"
)

st.title(
    "Housing Price Prediction using Random Forest Regression"
)

st.write(
    "Random Forest Regression with Hyperparameter Tuning"
)

# =====================================================
# Create Models Folder
# =====================================================

os.makedirs(
    "models",
    exist_ok=True
)

# =====================================================
# Load Dataset
# =====================================================

@st.cache_data
def load_data():

    df = pd.read_csv(
        "data/housing.csv"
    )

    df.dropna(inplace=True)

    return df


df = load_data()

# =====================================================
# Dataset Preview
# =====================================================

st.subheader("Dataset Preview")

st.dataframe(df.head())

st.subheader("Dataset Shape")

st.write(df.shape)

st.subheader("Dataset Columns")

st.write(df.columns.tolist())

# =====================================================
# Target Variable
# =====================================================

target_column = "median_house_value"

# =====================================================
# Feature Selection
# =====================================================

X = df.drop(
    target_column,
    axis=1
)

y = df[target_column]

# =====================================================
# Convert Categorical Variables
# =====================================================

X = pd.get_dummies(X)

# =====================================================
# Handle Missing Values
# =====================================================

X = X.fillna(X.mean())

# =====================================================
# Sidebar Settings
# =====================================================

st.sidebar.header(
    "Model Settings"
)

test_size = st.sidebar.slider(
    "Test Size",
    min_value=0.1,
    max_value=0.5,
    value=0.2,
    step=0.05
)

random_state = st.sidebar.number_input(
    "Random State",
    min_value=0,
    max_value=100,
    value=42
)

# =====================================================
# Train Test Split
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_size,
    random_state=random_state
)

# =====================================================
# Feature Scaling
# =====================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train
)

X_test_scaled = scaler.transform(
    X_test
)

# Save Scaler
pickle.dump(
    scaler,
    open(
        "models/scaler.pkl",
        "wb"
    )
)

# =====================================================
# Hyperparameter Tuning
# =====================================================

st.subheader(
    "Hyperparameter Tuning"
)

param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [5, 10, 15, None],
    "min_samples_split": [2, 5, 10]
}

rf = RandomForestRegressor(
    random_state=random_state
)

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

with st.spinner(
    "Running GridSearchCV..."
):

    grid_search.fit(
        X_train_scaled,
        y_train
    )

best_model = grid_search.best_estimator_

# Save Model
pickle.dump(
    best_model,
    open(
        "models/rf_regressor.pkl",
        "wb"
    )
)

# =====================================================
# Best Parameters
# =====================================================

st.success(
    "Hyperparameter Tuning Completed"
)

st.subheader(
    "Best Parameters"
)

st.write(
    grid_search.best_params_
)

st.subheader(
    "Best Cross Validation R² Score"
)

st.write(
    round(
        grid_search.best_score_,
        4
    )
)

# =====================================================
# Predictions
# =====================================================

y_pred = best_model.predict(
    X_test_scaled
)

# =====================================================
# Evaluation Metrics
# =====================================================

mse = mean_squared_error(
    y_test,
    y_pred
)

mae = mean_absolute_error(
    y_test,
    y_pred
)

r2 = r2_score(
    y_test,
    y_pred
)

st.subheader(
    "Model Evaluation"
)

st.write(
    f"MSE: {round(mse, 2)}"
)

st.write(
    f"MAE: {round(mae, 2)}"
)

st.write(
    f"R² Score: {round(r2, 4)}"
)

# =====================================================
# Actual vs Predicted Plot
# =====================================================

st.subheader(
    "Actual vs Predicted Values"
)

fig, ax = plt.subplots(
    figsize=(6, 5)
)

ax.scatter(
    y_test,
    y_pred
)

ax.set_xlabel(
    "Actual House Value"
)

ax.set_ylabel(
    "Predicted House Value"
)

ax.set_title(
    "Actual vs Predicted"
)

st.pyplot(fig)

# =====================================================
# Feature Importance
# =====================================================

st.subheader(
    "Feature Importance"
)

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": best_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

st.dataframe(
    importance_df
)

# =====================================================
# User Prediction Section
# =====================================================

st.subheader(
    "Predict House Value"
)

input_data = []

for col in X.columns:

    value = st.number_input(
        f"Enter {col}",
        value=float(
            X[col].mean()
        )
    )

    input_data.append(value)

if st.button("Predict"):

    scaler = pickle.load(
        open(
            "models/scaler.pkl",
            "rb"
        )
    )

    model = pickle.load(
        open(
            "models/rf_regressor.pkl",
            "rb"
        )
    )

    input_array = np.array(
        input_data
    ).reshape(1, -1)

    input_scaled = scaler.transform(
        input_array
    )

    prediction = model.predict(
        input_scaled
    )

    st.success(
        f"Predicted House Value: ${round(prediction[0], 2)}"
    )

