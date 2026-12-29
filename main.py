from src.linear_regression import *
from src.data_preprocessing import *
import numpy as np
import matplotlib.pyplot as plt

data = load_data()
data = clean_data(data)

features = ["cylinders", "displacement", "horsepower", "weight", "model_year"]

X = data[features].to_numpy(dtype=float)
y = data["mpg"].to_numpy(dtype=float)

# Getting split data and feature scaling
X_train, X_test, y_train, y_test = split_data(X, y)
mu = X_train.mean(axis=0)
sigma = X_train.std(axis=0)
X_train = (X_train - mu) / sigma
X_test = (X_test - mu) / sigma

w = np.zeros(X.shape[1])
b = 0.0

dj_dw, dj_db = compute_gradient(X_train, y_train, w, b)

print("dj_dw:", dj_dw)
print("dj_dw shape:", dj_dw.shape)
print("dj_db:", dj_db)

# Run Gradient Descent
w, b, J_history = gradient_descent(
    X_train,
    y_train,
    w_in=w,
    b_in=b,
    alpha=0.01,
    num_iters=10000
)

# print("Weight:", w)
# print("Bias:", b)
# print("Training cost:", compute_cost(X_train, y_train, w, b))




predictions = compute_model_output(X_test, w, b)
my_car = np.array([8, 312, 168, 3678, 84], dtype=float)
my_car_scaled = (my_car - mu) / sigma
print("----------")
print(compute_model_output(my_car_scaled, w, b))
sorted_indices = np.argsort(X_test)

X_sorted = X_test[sorted_indices]
predictions_sorted = predictions[sorted_indices]


test_cost = compute_cost(X_test, y_test, w, b)
test_rmse = np.sqrt(2 * test_cost)
test_mae = np.mean(np.abs(predictions - y_test))

baseline_prediction = np.mean(y_train)

baseline_predictions = np.full(shape=len(y_test), fill_value=baseline_prediction)

baseline_rmse = np.sqrt( np.mean((baseline_predictions - y_test) ** 2))

baseline_mae = np.mean(np.abs(baseline_predictions - y_test))

print("Baseline RMSE:", baseline_rmse)
print("Baseline MAE:", baseline_mae)

print("Test cost:", test_cost)
print("Test RMSE:", test_rmse)
print("Test MAE:", test_mae)
print(J_history[-5:])

#                                    PLOT REGRESSION LINE

# plt.figure(figsize=(10, 6))

# plt.scatter(
#     X_test,
#     y_test,
#     label="Actual MPG",
#     alpha=0.7
# )

# plt.plot(
#     X_sorted,
#     predictions_sorted,
#     color="red",
#     linewidth=2,
#     label="Predicted MPG"
# )

# plt.xlim(1.5, 5.2)
# plt.ylim(0, 50)

# plt.xlabel("Vehicle weight (thousands of pounds)")
# plt.ylabel("Miles per gallon (MPG)")
# plt.title("Vehicle Weight vs Fuel Efficiency")
# plt.legend()
# plt.grid(True)

# plt.show()


#                                 CHECK FEATURE CORRELATION
# correlation = data[
#     ["mpg", "cylinders", "displacement",
#      "horsepower", "weight", "acceleration", "model_year"]
# ].corr()

# print(correlation["mpg"].sort_values(ascending=False))




# w, b, J_history = gradient_descent(X, y, 0, 0, 0.1, 1000)

# plt.plot(J_history)
# plt.xlabel("Iteration")
# plt.ylabel("Cost")
# plt.title("Cost vs. Iteration")
# plt.show()

# print(compute_gradient(X, y, w, b))
# print(compute_model_output(X, w, b))
# print(compute_cost(X, y, w, b))