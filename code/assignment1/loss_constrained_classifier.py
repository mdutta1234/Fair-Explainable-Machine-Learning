"""Assignment 1, Task C: minimise covariance subject to a limit on the loss."""

import cvxpy as cp
import numpy as np
import pandas as pd


def unconstrained_logistic_regression(x, y):
    """Unconstrained logistic regression, used as the loss baseline."""
    theta = cp.Variable(x.shape[1])
    N = y.shape[0]
    constraints = []
    obj = cp.Minimize(cp.sum(cp.logistic(-cp.multiply(y, x @ theta))) / (2 * N))
    prob = cp.Problem(obj, constraints)
    prob.solve()
    return theta.value


def logistic_regression(x, y, z, gamma):
    """Minimise the covariance with a loss limit on every sample.

    Each sample's loss may be at most (1 + gamma) times its unconstrained loss.
    With one constraint per sample theta has very little room to move, so
    accuracy and p% barely change with gamma, probably because of outliers.
    """
    theta = cp.Variable(x.shape[1])
    N = y.shape[0]
    zmean = np.mean(z)
    obj = cp.Minimize(cp.abs(cp.sum(cp.multiply(z - zmean, (x @ theta) / N))))
    theta_star = unconstrained_logistic_regression(x, y)
    unconstrain_loss = cp.logistic(-cp.multiply(y, x @ theta_star)).value
    netval = (1 + gamma) * unconstrain_loss
    constraints = [cp.logistic(-cp.multiply(y, x @ theta)) <= netval]
    prob = cp.Problem(obj, constraints)
    prob.solve(solver=cp.SCS, max_iters=100000, eps=1e-3, verbose=False)
    return theta.value


def logistic_regression_modified(x, y, z, gamma):
    """Minimise the covariance with a limit on the average loss.

    The mean loss may be at most (1 + gamma) times the unconstrained mean loss.
    Unlike the per-sample version, this shows the trade-off as gamma grows.
    """
    theta = cp.Variable(x.shape[1])
    N = y.shape[0]
    zmean = np.mean(z)
    obj = cp.Minimize(cp.abs(cp.sum(cp.multiply(z - zmean, x @ theta) / N)))
    theta_optimal_unconstrain = unconstrained_logistic_regression(x, y)
    upper_limit = (
        (1 + gamma)
        * (np.sum(np.log(1 + np.exp(-np.multiply(y, x @ theta_optimal_unconstrain)))))
        / N
    )
    constraints = [cp.sum(cp.logistic(-cp.multiply(y, x @ theta)) / N) <= upper_limit]
    prob = cp.Problem(obj, constraints)
    prob.solve(solver=cp.SCS, max_iters=100000, eps=0.005, verbose=False)
    return theta.value


def testing(x_test, y_test, z_test, theta, gamma):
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
    accuracy = np.round(100 * (no_of_correct_predictions / (N + 1e-4)), 2)
    print(f"At gamma = {gamma} , Accuracy = {accuracy}% , p% = {p_percent} \n")


if __name__ == "__main__":
    # Run generate_datasets.py first: it creates the CSV files read here.
    filenames = [
        [
            "Train_Synthetic_Data_0.125pi.csv",
            "Test_Synthetic_Data_0.125pi.csv",
            "pi/8",
            ["x1", "x2"],
        ],
        [
            "Train_Synthetic_Data_0.167pi.csv",
            "Test_Synthetic_Data_0.167pi.csv",
            "pi/6",
            ["x1", "x2"],
        ],
        [
            "Train_Synthetic_Data_0.25pi.csv",
            "Test_Synthetic_Data_0.25pi.csv",
            "pi/4",
            ["x1", "x2"],
        ],
        [
            "Train_Synthetic_Data_0.5pi.csv",
            "Test_Synthetic_Data_0.5pi.csv",
            "pi/2",
            ["x1", "x2"],
        ],
        [
            "Train_Synthetic_Data_1.0pi.csv",
            "Test_Synthetic_Data_1.0pi.csv",
            "pi",
            ["x1", "x2"],
        ],
        [
            "Train_Real_dataset.csv",
            "Test_Real_dataset.csv",
            "Real Dataset",
            [
                "age",
                "workclass",
                "fnlwgt",
                "education",
                "education-num",
                "marital-status",
                "occupation",
                "relationship",
                "capital-gain",
                "capital-loss",
                "hours-per-week",
                "native-country",
            ],
        ],
    ]
    gamma_values = [0, 0.5, 1, 1.5, 3, 4]
    for temp in filenames:
        train = temp[0]
        test = temp[1]
        trainable_features = temp[3]
        try:
            df_train = pd.read_csv(train)
        except FileNotFoundError:
            print(f"File {train} not found.")
            continue
        feature_matrix_train = []
        for feat in trainable_features:
            feature_matrix_train.append(df_train[feat].to_numpy())
        y = df_train["y"].to_numpy()
        z = df_train["z"].to_numpy()
        x_feat = np.column_stack(feature_matrix_train)
        N = y.shape[0]
        x = np.column_stack((x_feat, np.ones(N)))
        try:
            df_test = pd.read_csv(test)
        except FileNotFoundError:
            print(f"File {test} not found.")
            continue
        feature_matrix_test = []
        for feat in trainable_features:
            feature_matrix_test.append(df_test[feat].to_numpy())
        y_test = df_test["y"]
        z_test = df_test["z"]
        x_test_feat = np.column_stack(feature_matrix_test)
        N_test = y_test.shape[0]
        x_test = np.column_stack((x_test_feat, np.ones(N_test)))

        print(f"\n{temp[2]} dataset")
        print(f"\nUsing {train} for training and {test} for testing\n")
        for gamma in gamma_values:
            theta_optimal = logistic_regression_modified(x, y, z, gamma)
            testing(x_test, y_test, z_test, theta_optimal, gamma)
        print("\n\n")
