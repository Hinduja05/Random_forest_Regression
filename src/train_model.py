import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
# ---------------------------------------------------
# CREATE MODELS FOLDER
# ---------------------------------------------------

os.makedirs("../models",exist_ok=True)
# ---------------------------------------------------
# LOAD DATA
# ---------------------------------------------------

df = pd.read_csv("../data/processed/cleaned_car_price.csv")

# ---------------------------------------------------
# FEATURES & TARGET
# ---------------------------------------------------

features = [
    "Year",
    "Engine_Size",
    "Mileage",
    "Doors",
    "Owner_Count"
]

x = df[features]
y = df["Price"]

# ---------------------------------------------------
# TRAIN TEST SPLIT
# ---------------------------------------------------
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42)
# ---------------------------------------------------
# HYPERPARAMETER TUNING
# ---------------------------------------------------

param_grid = {

    "n_estimators": [
        100,
        200
    ],

    "max_depth": [
        10,
        20,
        None
    ],

    "min_samples_split": [
        2,
        5,
        10
    ],

    "min_samples_leaf": [
        1,
        2,
        4
    ]
}

grid_search = GridSearchCV(estimator=RandomForestRegressor(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)
# ---------------------------------------------------
# TRAIN MODEL
# ---------------------------------------------------

grid_search.fit(x_train,y_train)

# ---------------------------------------------------
# BEST MODEL
# ---------------------------------------------------

model = grid_search.best_estimator_

print("\nBest Parameters:")

print(grid_search.best_params_)

# ---------------------------------------------------
# PREDICTIONS
# ---------------------------------------------------

y_pred = model.predict(x_test)

# ---------------------------------------------------
# EVALUATION
# ---------------------------------------------------

mae = mean_absolute_error(y_test,y_pred)
mse = mean_squared_error(y_test,y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test,y_pred)
print("\nModel Performance")
print(f"MAE: {mae}")
print(f"MSE: {mse}")
print(f"RMSE: {rmse}")
print(f"R2 Score: {r2}")


# ---------------------------------------------------
# SAVE MODEL
# ---------------------------------------------------

joblib.dump(model,"../models/random_forest_model.pkl")

print("\nRandom Forest Model saved successfully")