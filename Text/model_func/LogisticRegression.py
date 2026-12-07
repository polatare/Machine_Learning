import numpy as np
import copy,math 
import matplotlib.pyplot as plt


def sigmoid(z):
    """
    Compute the sigmoid of z

    Args:
        z (ndarray): A scalar, numpy array of any size.

    Returns:
        g (ndarray): sigmoid(z), with the same shape as z
         
    """ 
    return 1/(1+np.exp(-z))

# 4. Compute the cost function
def compute_cost_Log_reg(x, y, w, b, lambda_=1):
    m = x.shape[0]
    j = 0.0
    for i in range(m):
        y_hat_i = sigmoid(np.dot(x[i], w)+b) 
        j +=  -y[i]*np.log(y_hat_i) - (1-y[i])*np.log(1-y_hat_i)
    j /= (m)

    # Add regularization term
    reg_term = lambda_ / (2 * m) * np.sum(w ** 2)
    j += reg_term
    
    return j 

# 5. compute gradient
def compute_gradient_Log_reg(x, y, w, b, lambda_):
    m,n = x.shape
    dj_dw = np.zeros(n) 
    dj_db = 0.0 
    
    for i in range(m):
        y_hat = sigmoid(np.dot(x[i], w)+b) 
        error = y_hat - y[i]

        dj_dw += error * x[i] # all features at once (much faster than a loop)
        dj_db += error

    dj_dw /= m 
    dj_db /= m 
    dj_dw += (lambda_ /m) * w # regularization term
    return dj_dw, dj_db

# 6. Gradient descent
def gradient_descent(x, y, w_in, b_in, alpha, num_iters, lambda_=1):
    w = copy.deepcopy(w_in) 
    b = b_in

    for i in range(num_iters):
        dj_dw, dj_db = compute_gradient_Log_reg(x, y, w, b , lambda_)
        w -= alpha * dj_dw # update weights
        b -= alpha * dj_db # update bias
    
    return w, b

# 7. compute model predictions for all training examples
def compute_model_Log(x, w, b):
    m = x.shape[0] 
    y_hat = np.zeros(m)
    for i in range(m):
        y_hat[i] = sigmoid(np.dot(x[i], w)+b) 
    return y_hat

# 8. Linear regression with multiple features
def Logistic_regression(x, y, w_in, b_in, alpha, num_iters, lambda_=1):
    w_final, b_final= gradient_descent(x, y, w_in, b_in, alpha, num_iters, lambda_)
    return compute_model_Log(x, w_final, b_final), w_final, b_final
# 11. Predict
def predict(x, w, b):
    threshold=0.5# 0.5 is the default threshold for binary classification
    y_hat = sigmoid(np.dot(x, w)+b)
    return (y_hat >= threshold).astype(int), y_hat
