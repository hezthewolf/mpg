import numpy as np
def compute_model_output(X, w, b):
    return np.dot(X, w) + b

def compute_cost(X, y, w, b):
    array = compute_model_output(X, w, b)
    m = len(array)
    errors = (array - y) ** 2

    total_errors = np.sum(errors)

    return total_errors / (2 * m)
