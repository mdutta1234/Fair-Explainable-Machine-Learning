"""Assignment 1, Task D: train on noisy labels and test on clean data."""

import numpy as np
import pandas as pd
import cvxpy as cp


def rotate_xy(x, y, phi):
    x_prime = np.cos(phi) * x - np.sin(phi) * y
    y_prime = np.sin(phi) * x + np.cos(phi) * y
    return x_prime, y_prime


def logistic_regression_task_B(x, y, z, c):
    """Logistic regression with a covariance (fairness) constraint.

    Minimises the logistic loss, sum(log(1 + exp(-y * x@theta))) / (2N),
    subject to |sum((z - mean(z)) * x@theta)| / N <= c.
    """
    theta = cp.Variable(x.shape[1])
    N = y.shape[0]
    zmean = np.mean(z)
    constraints = [
        ((1 / N) * cp.sum(cp.multiply(z - zmean, x @ theta))) <= c,
        ((1 / N) * cp.sum(cp.multiply(z - zmean, x @ theta))) >= -c,
    ]
    obj = cp.Minimize(cp.sum(cp.logistic(-cp.multiply(y, x @ theta))) / (2 * N))
    prob = cp.Problem(obj, constraints)
    prob.solve()
    return theta.value


def unconstrained_logistic_regression(x, y):
    """Unconstrained logistic regression, used as the loss baseline."""
    theta = cp.Variable(x.shape[1])
    N = y.shape[0]
    constraints = []
    obj = cp.Minimize(cp.sum(cp.logistic(-cp.multiply(y, x @ theta))) / (2 * N))
    prob = cp.Problem(obj, constraints)
    prob.solve()
    return theta.value


def logistic_regression_task_C(x, y, z, gamma):
    """Task C classifier: minimise covariance with a limit on the average loss."""
    theta = cp.Variable(x.shape[1])
    N = y.shape[0]
    zmean = np.mean(z)
    obj = cp.Minimize(cp.abs(cp.sum(cp.multiply(z - zmean, x @ theta)))) / N
    theta_optimal_unconstrain = unconstrained_logistic_regression(x, y)
    upper_limit = (
        (1 + gamma)
        * (np.sum(np.log(1 + np.exp(-np.multiply(y, x @ theta_optimal_unconstrain)))))
        / N
    )
    constraints = [cp.sum(cp.logistic(-cp.multiply(y, x @ theta)) / N) <= upper_limit]
    prob = cp.Problem(obj, constraints)
    prob.solve(solver=cp.SCS, eps=1e-3, verbose=False)
    return theta.value


def testing(x_test, y_test, z_test, theta):
    """Print the accuracy and p% of theta on the test set.

    A sample is predicted positive when x@theta >= 0. p% is the smaller of the
    two ratios between the positive prediction rates of z=0 and z=1.
    """
    tot_no_z_0 = 0
    tot_no_z_1 = 0
    positive_prediction_in_z_0 = 0
    positive_prediction_in_z_1 = 0
    no_of_correct_predictions = 0
    N = y_test.shape[0]
    for i in range(N):
        if z_test[i] == 0:
            tot_no_z_0 = tot_no_z_0 + 1
            dtheta = x_test[i] @ theta
            if dtheta >= 0:
                positive_prediction_in_z_0 = positive_prediction_in_z_0 + 1
                if y_test[i] == 1:
                    no_of_correct_predictions = no_of_correct_predictions + 1
            else:
                if y_test[i] == -1:
                    no_of_correct_predictions = no_of_correct_predictions + 1
        else:
            tot_no_z_1 = tot_no_z_1 + 1
            dtheta = x_test[i] @ theta
            if dtheta >= 0:
                positive_prediction_in_z_1 = positive_prediction_in_z_1 + 1
                if y_test[i] == 1:
                    no_of_correct_predictions = no_of_correct_predictions + 1
            else:
                if y_test[i] == -1:
                    no_of_correct_predictions = no_of_correct_predictions + 1
    p_0 = positive_prediction_in_z_0 / (tot_no_z_0 + 1e-6)
    p_1 = positive_prediction_in_z_1 / (tot_no_z_1 + 1e-6)
    r = p_0 / (p_1 + 1e-8)
    p_percent = np.round(100 * (min(r, 1 / (r + 1e-8))), 2)
    accuracy = np.round(100 * (no_of_correct_predictions / (N + 0.0001)), 2)
    print(f"Accuracy = {accuracy}% , p% = {p_percent} \n")


if __name__ == "__main__":
    # Rebuild y with Gaussian noise and z from the pi/4 rotation of x, train on
    # that, and evaluate on the clean pi/4 test set.
    # Run generate_datasets.py first.
    df = pd.read_csv("Orginal_Synthetic_x_feature_values_not_normalised.csv")
    x1 = df["x1"].to_numpy()
    x2 = df["x2"].to_numpy()
    x = np.column_stack((x1, x2))
    meu1 = np.array([1, -3])
    meu2 = np.array([-3, 2])
    sigma1 = np.array([[3, 1], [1, 2]])
    sigma2 = np.array([[7, 1], [1, 10]])
    N = x.shape[0]
    y = np.zeros(N)
    p_1 = np.zeros(N)
    p_2 = np.zeros(N)
    inv1 = np.linalg.inv(sigma1)
    det1 = np.linalg.det(sigma1)
    k1 = 1 / (2 * np.pi * np.sqrt(det1))
    for i in range(N):
        p_1[i] = k1 * np.exp(-0.5 * (x[i] - meu1).T @ inv1 @ (x[i] - meu1))
    inv2 = np.linalg.inv(sigma2)
    det2 = np.linalg.det(sigma2)
    k2 = 1 / (2 * np.pi * np.sqrt(det2))
    for i in range(N):
        p_2[i] = k2 * np.exp(-0.5 * (x[i] - meu2).T @ inv2 @ (x[i] - meu2))

    sigma_list = [0.4, 0.7]
    x1_prime, x2_prime = rotate_xy(x1, x2, np.pi / 4)
    x_prime = np.column_stack((x1_prime, x2_prime))
    p1_prime = np.zeros(N)
    p2_prime = np.zeros(N)
    for i in range(N):
        p1_prime[i] = k1 * np.exp(
            -0.5 * (x_prime[i] - meu1).T @ inv1 @ (x_prime[i] - meu1)
        )
    for i in range(N):
        p2_prime[i] = k2 * np.exp(
            -0.5 * (x_prime[i] - meu2).T @ inv2 @ (x_prime[i] - meu2)
        )

    prob_values = p1_prime / (p1_prime + p2_prime + 0.00001)
    z = np.random.binomial(1, prob_values)
    x_norm = np.column_stack(
        (
            (x1 - np.mean(x1)) / (np.std(x1) + 0.00001),
            (x2 - np.mean(x2)) / (np.std(x2) + 0.00001),
        )
    )
    x_final = np.column_stack((x_norm, np.ones(N)))
    xtrain = x_final
    ztrain = z

    df_test = pd.read_csv("Test_Synthetic_Data_0.25pi.csv")
    xtest1 = df_test["x1"].to_numpy()
    xtest2 = df_test["x2"].to_numpy()
    x_test = np.column_stack((xtest1, xtest2))
    xtest = np.column_stack((x_test, np.ones(x_test.shape[0])))
    ztest = df_test["z"].to_numpy()
    ytest = df_test["y"].to_numpy()

    for sigma in sigma_list:
        epsilon = np.random.normal(0, sigma, N)
        temp = np.log(p_1 / p_2) + epsilon
        for i in range(N):
            if temp[i] >= 0:
                y[i] = 1
            else:
                y[i] = -1
        ytrain = y
        print(f"Training as in Task B with sigma={sigma}")
        theta_optimal_taskb = logistic_regression_task_B(xtrain, ytrain, ztrain, 0)
        testing(xtest, ytest, ztest, theta_optimal_taskb)

        print(f"Training as in Task C with sigma={sigma}")
        theta_optimal_taskc = logistic_regression_task_C(xtrain, ytrain, ztrain, 0)
        testing(xtest, ytest, ztest, theta_optimal_taskc)
