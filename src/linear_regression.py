import numpy as np
def compute_model_output(X, w, b):
    return np.dot(X, w) + b

def compute_cost(X, y, w, b):
    array = compute_model_output(X, w, b)
    m = len(array)
    errors = (array - y) ** 2
    total_errors = np.sum(errors)

    return total_errors / (2 * m)


def compute_gradient(X, y, w, b):
    dj_dw = np.zeros(5)
    dj_db = 0.0
    m = float(len(X))
    prediction = compute_model_output(X, w, b)
    

    for i in range(X.shape[0]):
        error = prediction[i] - y[i]
        dj_dw += error * X[i]
        dj_db += error

    dj_dw /= m
    dj_db /= m

    return dj_dw, dj_db

def gradient_descent(X, y, w_in, b_in, alpha, num_iters):
    w = w_in
    b = b_in
    J_history = []

    for i in range(num_iters):
        dj_dw, dj_db = compute_gradient(X, y, w, b)
        w -= alpha * dj_dw
        b -= alpha * dj_db
        J_history.append(compute_cost(X, y, w, b))

    return w, b, J_history
