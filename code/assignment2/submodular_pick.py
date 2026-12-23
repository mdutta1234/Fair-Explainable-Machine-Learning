"""Assignment 2: LIME on every test sample, then submodular pick."""

import cvxpy as cp
import numpy as np
import pandas as pd
import random


def logistic_regression_task_B(x, y, z, c):
    """Logistic regression with a covariance (fairness) constraint.

    Minimises the logistic loss, sum(log(1 + exp(-y * x@theta))) / (2N),
    subject to |sum((z - mean(z)) * x@theta)| <= N * c.
    Solved with SCS.
    """
    theta = cp.Variable(x.shape[1])
    N = y.shape[0]
    zmean = np.mean(z)
    cnet = N * c
    Nnet = 2 * N
    constraints = [(cp.abs(cp.sum(cp.multiply(z - zmean, x @ theta)))) <= cnet]
    obj = cp.Minimize(cp.sum(cp.logistic(-cp.multiply(y, x @ theta))) / (Nnet))
    prob = cp.Problem(obj, constraints)
    prob.solve(solver=cp.SCS, max_iters=10000, eps=1e-4, verbose=False)
    return theta.value


def testing_task_B(x_test, y_test, z_test, theta, c, train, test):
    """Print the accuracy and p% of theta on the test set.

    A sample is predicted positive when x@theta >= 0. p% is the smaller of the
    two ratios between the positive prediction rates of z=0 and z=1.

    Returns (predictions, accuracy, p%).
    """
    tot_no_z_0 = 0
    tot_no_z_1 = 0
    positive_prediction_in_z_0 = 0
    positive_prediction_in_z_1 = 0
    no_of_correct_predictions = 0
    N = y_test.shape[0]
    prediction_model_accurate = []
    for i in range(N):
        dtheta = x_test[i] @ theta
        if dtheta >= 0:
            prediction_model_accurate.append(1)
        else:
            prediction_model_accurate.append(0)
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
    print(f"Accuracy = {accuracy}% , p% = {p_percent}% \n")
    return prediction_model_accurate, accuracy, p_percent


def unconstrained_logistic_regression_task_C(x, y):
    """Unconstrained logistic regression, used as the loss baseline."""
    theta = cp.Variable(x.shape[1])
    N = y.shape[0]
    constraints = []
    obj = cp.Minimize(cp.sum(cp.logistic(-cp.multiply(y, x @ theta))) / (2 * N))
    prob = cp.Problem(obj, constraints)
    prob.solve()
    return theta.value


def logistic_regression_task_C(x, y, z, gamma):
    """Minimise the covariance with a loss limit on every sample.

    Each sample's loss may be at most (1 + gamma) times its unconstrained loss.
    With one constraint per sample theta has very little room to move, so
    accuracy and p% barely change with gamma, probably because of outliers.
    """
    theta = cp.Variable(x.shape[1])
    N = y.shape[0]
    zmean = np.mean(z)
    obj = cp.Minimize(cp.abs(cp.sum(cp.multiply(z - zmean, (x @ theta) / N))))
    theta_star = unconstrained_logistic_regression_task_C(x, y)
    unconstrain_loss = cp.logistic(-cp.multiply(y, x @ theta_star)).value
    netval = (1 + gamma) * unconstrain_loss
    constraints = [cp.logistic(-cp.multiply(y, x @ theta)) <= netval]
    prob = cp.Problem(obj, constraints)
    prob.solve(solver=cp.SCS, max_iters=100000, eps=1e-3, verbose=False)
    return theta.value


def logistic_regression_modified_task_C(x, y, z, gamma):
    """Minimise the covariance with a limit on the average loss.

    The mean loss may be at most (1 + gamma) times the unconstrained mean loss.
    Unlike the per-sample version, this shows the trade-off as gamma grows.
    """
    theta = cp.Variable(x.shape[1])
    N = y.shape[0]
    zmean = np.mean(z)
    obj = cp.Minimize(cp.abs(cp.sum(cp.multiply(z - zmean, x @ theta) / N)))
    theta_optimal_unconstrain = unconstrained_logistic_regression_task_C(x, y)
    upper_limit = (
        (1 + gamma)
        * (np.sum(np.log(1 + np.exp(-np.multiply(y, x @ theta_optimal_unconstrain)))))
        / N
    )
    constraints = [cp.sum(cp.logistic(-cp.multiply(y, x @ theta)) / N) <= upper_limit]
    prob = cp.Problem(obj, constraints)
    prob.solve(solver=cp.SCS, max_iters=100000, eps=0.005, verbose=False)
    return theta.value


def testing_task_C(x_test, y_test, z_test, theta, gamma):
    """Print the accuracy and p% of theta on the test set.

    A sample is predicted positive when x@theta >= 0. p% is the smaller of the
    two ratios between the positive prediction rates of z=0 and z=1.

    Returns (predictions, accuracy, p%).
    """
    tot_no_z_0 = 0
    tot_no_z_1 = 0
    positive_prediction_in_z_0 = 0
    positive_prediction_in_z_1 = 0
    no_of_correct_predictions = 0
    N = y_test.shape[0]
    prediction_model_fair = []
    for i in range(N):
        dtheta = x_test[i] @ theta
        if dtheta >= 0:
            prediction_model_fair.append(1)
        else:
            prediction_model_fair.append(0)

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
    print(f"Accuracy = {accuracy}% , p% = {p_percent}% \n")
    return prediction_model_fair, accuracy, p_percent


def submod_optm(beta_matrix, interpre_feat_name, budget):
    """Print the top 3 features and the representative sample indices.

    Feature importance is the square root of the summed absolute coefficients.
    Up to `budget` samples are picked greedily by their importance-weighted
    coefficient sum.
    """
    beta_matrix = np.abs(beta_matrix)
    imp = []
    for i in range(beta_matrix.shape[1]):
        curr = 0
        for j in range(beta_matrix.shape[0]):
            curr = curr + beta_matrix[j][i]
        curr = np.sqrt(curr)
        imp.append(curr)
    imp_label = np.array(list(zip(imp, interpre_feat_name)), dtype=object)
    imp_lab_sorted = imp_label[np.argsort(imp_label[:, 0].astype(float))[::-1]]
    best_three_feat_name = []
    for feate in imp_lab_sorted[:3]:
        best_three_feat_name.append((feate[1], round(float(feate[0]), 4)))

    V = []
    rest_indexes = list(range(beta_matrix.shape[0]))
    for kk in range(min(budget, beta_matrix.shape[0])):
        best_gain = -1
        best_idx = -1
        for i in rest_indexes:
            cur_gain = 0
            for jj in range(beta_matrix.shape[1]):
                cur_gain = cur_gain + beta_matrix[i][jj] * imp[jj]
            if cur_gain > best_gain:
                best_gain = cur_gain
                best_idx = i
        if best_idx != -1:
            V.append(best_idx)
            rest_indexes.remove(best_idx)

    print(f"Best 3 Interpretable Features : {best_three_feat_name}")
    print(f"The Representative Sample Indices : {V}\n")


if __name__ == "__main__":

    # Train and evaluate Model-Accurate and Model-Fair.
    list_of_features = pd.read_csv("bank_data_train.csv", nrows=0).columns.tolist()
    list_of_features.remove("y")
    list_of_features.remove("z")
    filenames = [
        [
            "bank_data_train.csv",
            "bank_data_test.csv",
            "Bank Marketing Dataset",
            list_of_features,
        ]
    ]
    threshold_value = [3]
    prediction_accurate = None
    print("Training the dataset using Model-Accurate")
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
        mean_feat = []
        std_dev_feat = []
        for feat in trainable_features:
            feature_matrix_train.append(df_train[feat].to_numpy())
            mean_feat.append(df_train[feat].mean())
            std_dev_feat.append(df_train[feat].std())
        mean_stddev_df = pd.DataFrame(
            [mean_feat, std_dev_feat], columns=trainable_features
        )
        mean_stddev_df.to_csv("Mean_Stddev.csv", index=False)

        y = df_train["y"].to_numpy()
        z = df_train["z"].to_numpy()
        x_feat = np.column_stack(feature_matrix_train)
        for j in range(x_feat.shape[1]):
            x_feat[:, j] = (x_feat[:, j] - x_feat[:, j].mean()) / (x_feat[:, j].std())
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
        for j in range(x_test_feat.shape[1]):
            x_test_feat[:, j] = (x_test_feat[:, j] - x_test_feat[:, j].mean()) / (
                x_test_feat[:, j].std()
            )
        N_test = y_test.shape[0]
        x_test = np.column_stack((x_test_feat, np.ones(N_test)))
        print(f"\n{temp[2]} dataset")
        print(f"\nUsing {train} for training and {test} for testing\n")
        for c in threshold_value:
            theta_optimal_accurate = logistic_regression_task_B(x, y, z, c)
            prediction_accurate, acc1, p_percent1 = testing_task_B(
                x_test, y_test, z_test, theta_optimal_accurate, c, train, test
            )
        print("\n\n")

    prediction_fair = None
    gamma_values = [0.3]
    print("Training the dataset using Model-Fair")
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
        for j in range(x_feat.shape[1]):
            x_feat[:, j] = (x_feat[:, j] - x_feat[:, j].mean()) / (x_feat[:, j].std())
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
        for j in range(x_test_feat.shape[1]):
            x_test_feat[:, j] = (x_test_feat[:, j] - x_test_feat[:, j].mean()) / (
                x_test_feat[:, j].std()
            )

        N_test = y_test.shape[0]
        x_test = np.column_stack((x_test_feat, np.ones(N_test)))

        print(f"\n{temp[2]} dataset")
        print(f"\nUsing {train} for training and {test} for testing\n")
        for gamma in gamma_values:
            theta_optimal_fair = logistic_regression_modified_task_C(x, y, z, gamma)
            prediction_fair, acc2, p_percent2 = testing_task_C(
                x_test, y_test, z_test, theta_optimal_fair, gamma
            )
        print("\n\n")

    all_instance = df_test.copy()
    all_instance["prediction_fair"] = prediction_fair
    all_instance["prediction_accurate"] = prediction_accurate

    # LIME: perturb every test sample and collect the coefficients of the
    # interpretable features, one matrix per model.

    print(
        "For every sample in the test dataset,we are now perturbing and finding the LIME based weight.Doing this for both Model accurate and Fair.This may take a while...."
    )

    beta_matrix1 = []
    beta_matrix2 = []
    interpret_feature_column = [
        "age",
        "balance",
        "loan",
        "housing",
        "education",
        "marital",
    ]
    for i in range(df_test.shape[0]):
        curr_row = all_instance.iloc[[i]].copy().reset_index(drop=True)
        curr_row = curr_row.drop("y", axis=1)
        curr_row = curr_row.drop("z", axis=1)
        curr_row = curr_row.drop("prediction_accurate", axis=1)
        curr_row = curr_row.drop("prediction_fair", axis=1)
        embedded_version = curr_row.copy()
        curr_perturbation = curr_row.copy()
        if embedded_version["age"].iloc[0] >= 39:
            embedded_version.loc[0, "age"] = 1
        else:
            embedded_version.loc[0, "age"] = 0

        if embedded_version["balance"].iloc[0] >= 448:
            embedded_version.loc[0, "balance"] = 1
        else:
            embedded_version.loc[0, "balance"] = 0

        if embedded_version["education"].iloc[0] <= 2:
            embedded_version.loc[0, "education"] = 1
        else:
            embedded_version.loc[0, "education"] = 0

        if embedded_version["marital"].iloc[0] == 1:
            embedded_version.loc[0, "marital"] = 1
        else:
            embedded_version.loc[0, "marital"] = 0

        hamming_distance_column = [0]
        rows_list = [curr_row.copy()]
        for kk in range(10):
            curr = 0
            hamming_distance = 0
            curr_perturbation = curr_row.copy()
            if np.random.randn() >= 0.5:
                curr = 1 - embedded_version["age"].iloc[0]
                hamming_distance = hamming_distance + 1
            else:
                curr = embedded_version["age"].iloc[0]
            if curr == 0:
                curr_perturbation.loc[0, "age"] = random.randint(20, 38)
            else:
                curr_perturbation.loc[0, "age"] = random.randint(39, 95)

            if np.random.randn() >= 0.5:
                curr = 1 - embedded_version["balance"].iloc[0]
                hamming_distance = hamming_distance + 1
            else:
                curr = embedded_version["balance"].iloc[0]
            if curr == 0:
                curr_perturbation.loc[0, "balance"] = random.randint(-50, 487)
            else:
                curr_perturbation.loc[0, "balance"] = random.randint(488, 5000)

            if np.random.randn() >= 0.5:
                curr = 1 - embedded_version["housing"].iloc[0]
                hamming_distance = hamming_distance + 1
            else:
                curr = embedded_version["housing"].iloc[0]
            if curr == 0:
                curr_perturbation.loc[0, "housing"] = 0
            else:
                curr_perturbation.loc[0, "housing"] = 1

            if np.random.randn() >= 0.5:
                curr = 1 - embedded_version["education"].iloc[0]
                hamming_distance = hamming_distance + 1
            else:
                curr = embedded_version["education"].iloc[0]
            if curr == 0:
                curr_perturbation.loc[0, "education"] = 3
            else:
                curr_perturbation.loc[0, "education"] = random.randint(1, 2)

            if np.random.randn() >= 0.5:
                curr = 1 - embedded_version["marital"].iloc[0]
                hamming_distance = hamming_distance + 1
            else:
                curr = embedded_version["marital"].iloc[0]
            if curr == 0:
                curr_perturbation.loc[0, "marital"] = random.randint(2, 3)
            else:
                curr_perturbation.loc[0, "marital"] = 1

            if np.random.randn() >= 0.5:
                curr = 1 - embedded_version["loan"].iloc[0]
                hamming_distance = hamming_distance + 1
            else:
                curr = embedded_version["loan"].iloc[0]
            if curr == 0:
                curr_perturbation.loc[0, "loan"] = 0
            else:
                curr_perturbation.loc[0, "loan"] = 1

            rows_list.append(curr_perturbation.copy())
            hamming_distance_column.append(hamming_distance)

        final_dataframe = pd.concat(rows_list, ignore_index=True)
        eval_dataframe = final_dataframe.copy()
        for curr in eval_dataframe.columns.tolist():
            eval_dataframe[curr] = (
                eval_dataframe[curr] - mean_stddev_df[curr].iloc[0]
            ) / (mean_stddev_df[curr].iloc[1])

        x_feat_matrix = eval_dataframe.to_numpy()
        x_feat_matrix = np.column_stack(
            (x_feat_matrix, np.ones(x_feat_matrix.shape[0]))
        )
        zz = x_feat_matrix @ theta_optimal_accurate
        final_dataframe["predict_accurate"] = 1 / (1 + np.exp(-zz))

        zz = x_feat_matrix @ theta_optimal_fair
        final_dataframe["predict_fair"] = 1 / (1 + np.exp(-zz))
        final_dataframe["hamming_distance"] = hamming_distance_column

        wt = final_dataframe["hamming_distance"].to_numpy()
        wt = np.exp(-(wt**2) / 4)
        final_dataframe["age"] = np.where(final_dataframe["age"] >= 39, 1, 0)
        final_dataframe["balance"] = np.where(final_dataframe["balance"] >= 448, 1, 0)
        final_dataframe["education"] = np.where(final_dataframe["education"] == 3, 0, 1)
        final_dataframe["marital"] = np.where(final_dataframe["marital"] == 1, 1, 0)
        x_train = final_dataframe[
            ["age", "balance", "housing", "education", "marital", "loan"]
        ].to_numpy()
        x_train = np.hstack([x_train, np.ones((x_train.shape[0], 1))])
        y_train_accurate = final_dataframe["predict_accurate"]
        y_train_fair = final_dataframe["predict_fair"]

        beta1 = np.linalg.pinv(x_train.T @ np.diag(wt) @ x_train) @ (
            x_train.T @ np.diag(wt) @ y_train_accurate
        )
        beta2 = np.linalg.pinv(x_train.T @ np.diag(wt) @ x_train) @ (
            x_train.T @ np.diag(wt) @ y_train_fair
        )
        beta_matrix1.append(beta1[0:6])
        beta_matrix2.append(beta2[0:6])

    print(
        "All such coefficents have been appended into a matrix.Now performing submodular optimisation on this matrix."
    )
    # Run the submodular pick on each coefficient matrix.
    print("\n\n\n\n")
    beta_matrix1 = np.array(beta_matrix1)
    beta_matrix2 = np.array(beta_matrix2)
    interpre_feat_name = ["age", "balance", "housing", "education", "marital", "loan"]
    print(
        f"Submodular optimisation results For the model 1 with accuracy={acc1} and p%={p_percent1}"
    )
    submod_optm(beta_matrix1, interpre_feat_name, 5)
    print("\n\n")
    print(
        f"Submodular optimisation results For the model 2 with accuracy={acc2} and p%={p_percent2}"
    )
    submod_optm(beta_matrix2, interpre_feat_name, 5)
