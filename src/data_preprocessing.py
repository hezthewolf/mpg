import pandas as pd 
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt


def load_data():
    HERE = Path(__file__).resolve().parent          # /Users/Hesbon/Code/mpg/src
    data = pd.read_csv(HERE.parent / "data" / "auto-mpg.data",
                   engine="python",
                   sep=r'\s+(?=(?:[^"]*"[^"]*")*[^"]*$)',
                   header=None,
                   na_values="?")
    return data

data = load_data()

def clean_data(data):
    # Renaming the columns
    columns = ["mpg", "cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year", "origin", "car_name"]
    data.columns = columns

    # Removing rows without values
    data = data.dropna(subset=["horsepower"])

    return data

data = clean_data(data)



# plt.scatter(data["weight"], data["mpg"])

# plt.xlabel("Weight (lbs)")
# plt.ylabel("Fuel efficiency (mpg)")
# plt.title("Vehicle weight vs Fuel efficiency")

# plt.show()


#                          FEATURES AND TARGETS

X = data["weight"].to_numpy()
y = data["mpg"].to_numpy()

def split_data(X, y):
    #                          SPLITTING OBSERVATIONS
    rng = np.random.default_rng(seed = 42) #So that results are reproducible

    indices = rng.permutation(len(X))

    X = X[indices]
    y = y[indices]

    split_index = int(0.8 * len(X))

    X_train = X[:split_index]
    X_test = X[split_index:]

    y_train = y[:split_index]
    y_test = y[split_index:]

    return X_train, X_test, y_train, y_test

# X_train, X_test, y_train, y_test = split_data(X, y)

# print(f"Training observations: {len(X_train)}")
# print(f"Testing observations: {len(X_test)}")

# print(f"Training X shape: {X_train.shape}")
# print(f"Testing X shape: {X_test.shape}")
# print(f"Training y shape: {y_train.shape}")
# print(f"Testing shape: {y_test.shape}")


# print(data.shape)
# print(data.describe())
