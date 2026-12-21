from src.linear_regression import *
import numpy as np

X = np.array([1, 2, 3])
y = np.array([2, 4, 6])

w = 1
b = 0

print(compute_model_output(X, w, b))
print(compute_cost(X, y, w, b))
