import pandas as pd 
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent          # /Users/Hesbon/Code/mpg/src
data = pd.read_csv(HERE.parent / "data" / "auto-mpg.data",
                   engine="python",
                   sep=r'\s+(?=(?:[^"]*"[^"]*")*[^"]*$)',
                   header=None,
                   na_values="?")

# Renaming the columns
columns = ["mpg", "cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year", "origin", "car_name"]
data.columns = columns

# Removing rows without values
data = data.dropna(subset=["horsepower"])

plt.scatter(data["weight"], data["mpg"])

plt.xlabel("Weight (lbs)")
plt.ylabel("Fuel efficiency (mpg)")
plt.title("Vehicle weight vs Fuel efficiency")

# plt.show()


#                          FEATURES AND TARGETS

X = data["weight"].to_numpy()
y = data["mpg"].to_numpy()

print(X.shape)
print(y.shape)


print(data.shape)
print(data.describe())
