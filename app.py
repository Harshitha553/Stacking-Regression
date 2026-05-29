import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    StackingRegressor
)

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# -----------------------------------
# PAGE CONFIG
# -----------------------------------

st.set_page_config(
    page_title="Stacking Regressor",
    layout="wide"
)

st.title(
    "🏠 House Price Prediction using Stacking Regressor"
)

# -----------------------------------
# CREATE FOLDERS
# -----------------------------------

os.makedirs(
    "models",
    exist_ok=True
)

os.makedirs(
    "data",
    exist_ok=True
)

# -----------------------------------
# LOAD DATASET
# -----------------------------------

try:

    housing = fetch_california_housing()

    df = pd.DataFrame(
        housing.data,
        columns=housing.feature_names
    )

    df["Price"] = housing.target

    dataset_path = "data/california.csv"

    if not os.path.exists(
        dataset_path
    ):

        df.to_csv(
            dataset_path,
            index=False
        )

except Exception:

    df = pd.read_csv(
        "data/california.csv"
    )

# -----------------------------------
# DISPLAY DATA
# -----------------------------------

st.subheader("Dataset")

st.dataframe(
    df.head()
)

st.write(
    "Shape:",
    df.shape
)

st.write(
    "Missing Values:"
)

st.write(
    df.isnull().sum()
)

st.write(
    "Statistics"
)

st.write(
    df.describe()
)

# -----------------------------------
# FEATURES & TARGET
# -----------------------------------

x = df.drop(
    "Price",
    axis=1
)

y = df["Price"]

# -----------------------------------
# TRAIN TEST SPLIT
# -----------------------------------

x_train,x_test,y_train,y_test = (
    train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42
    )
)

# -----------------------------------
# SCALING
# -----------------------------------

scaler = StandardScaler()

x_train = scaler.fit_transform(
    x_train
)

x_test = scaler.transform(
    x_test
)

pickle.dump(
    scaler,
    open(
        "models/scaler.pkl",
        "wb"
    )
)

# -----------------------------------
# HYPERPARAMETERS
# -----------------------------------

st.sidebar.header(
    "Stacking Hyperparameters"
)

knn_neighbors = st.sidebar.slider(
    "KNN Neighbors",
    1,
    20,
    5
)

tree_depth = st.sidebar.slider(
    "Decision Tree Depth",
    1,
    20,
    5
)

rf_estimators = st.sidebar.slider(
    "Random Forest Trees",
    10,
    300,
    100
)

rf_depth = st.sidebar.slider(
    "Random Forest Depth",
    1,
    20,
    10
)

# -----------------------------------
# BASE MODELS
# -----------------------------------

estimators = [

    (
        "lr",
        LinearRegression()
    ),

    (
        "dt",
        DecisionTreeRegressor(
            max_depth=tree_depth,
            random_state=42
        )
    ),

    (
        "knn",
        KNeighborsRegressor(
            n_neighbors=knn_neighbors
        )
    )

]

# -----------------------------------
# META MODEL
# -----------------------------------

final_estimator = RandomForestRegressor(

    n_estimators=rf_estimators,

    max_depth=rf_depth,

    random_state=42
)

# -----------------------------------
# STACKING MODEL
# -----------------------------------

model = StackingRegressor(

    estimators=estimators,

    final_estimator=final_estimator,

    cv=5
)

model.fit(
    x_train,
    y_train
)

pickle.dump(
    model,
    open(
        "models/stacking_model.pkl",
        "wb"
    )
)

# -----------------------------------
# PREDICTIONS
# -----------------------------------

y_pred = model.predict(
    x_test
)

# -----------------------------------
# METRICS
# -----------------------------------

mse = mean_squared_error(
    y_test,
    y_pred
)

rmse = np.sqrt(
    mse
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
    "Model Performance"
)

c1,c2,c3,c4 = st.columns(4)

c1.metric(
    "MSE",
    round(mse,3)
)

c2.metric(
    "RMSE",
    round(rmse,3)
)

c3.metric(
    "MAE",
    round(mae,3)
)

c4.metric(
    "R² Score",
    round(r2,3)
)

# -----------------------------------
# USER INPUT
# -----------------------------------

st.subheader(
    "Predict House Price"
)

MedInc = st.slider(
    "Median Income",
    0.0,
    15.0,
    3.0
)

HouseAge = st.slider(
    "House Age",
    1.0,
    50.0,
    20.0
)

AveRooms = st.slider(
    "Average Rooms",
    1.0,
    15.0,
    5.0
)

AveBedrms = st.slider(
    "Average Bedrooms",
    0.0,
    5.0,
    1.0
)

Population = st.slider(
    "Population",
    1,
    5000,
    1000
)

AveOccup = st.slider(
    "Average Occupancy",
    1.0,
    10.0,
    3.0
)

Latitude = st.slider(
    "Latitude",
    32.0,
    42.0,
    35.0
)

Longitude = st.slider(
    "Longitude",
    -125.0,
    -114.0,
    -120.0
)

input_data = pd.DataFrame({

    "MedInc":[MedInc],
    "HouseAge":[HouseAge],
    "AveRooms":[AveRooms],
    "AveBedrms":[AveBedrms],
    "Population":[Population],
    "AveOccup":[AveOccup],
    "Latitude":[Latitude],
    "Longitude":[Longitude]

})

input_scaled = scaler.transform(
    input_data
)

if st.button(
    "Predict"
):

    prediction = model.predict(
        input_scaled
    )

    st.success(
        f"Predicted House Price: ${prediction[0]*100000:.2f}"
    )