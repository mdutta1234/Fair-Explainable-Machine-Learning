"""Assignment 2: train both models and create perturbed samples for LIME."""

import cvxpy as cp
import numpy as np
import pandas as pd
import os
import random
from ucimlrepo import fetch_ucirepo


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

    Returns the list of predictions (1 = positive, 0 = negative).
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
    return prediction_model_accurate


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

    Returns the list of predictions (1 = positive, 0 = negative).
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
    return prediction_model_fair


if __name__ == "__main__":
    # Build the bank dataset CSVs if they are not already present: fill missing
    # 'pdays' and 'contact' values at random, drop rows with no 'education',
    # shuffle, encode the categorical columns and split 80/20.
    # Features are normalised later, after loading.
    if not (
        os.path.exists("bank_data_test.csv") and os.path.exists("bank_data_train.csv")
    ):

        print("Accessing the dataset from ucimlrepo.Please wait....")
        bank_marketing = fetch_ucirepo(id=222)
        print("Access completed.Now cleaning the data")
        X = bank_marketing.data.features
        Y = bank_marketing.data.targets

        dataset_with_na = pd.concat([X, Y], axis=1)
        print("Saving orginal dataset before cleaning as Orginal_Bank_Dataset.csv")
        dataset_with_na.to_csv("Orginal_Bank_Dataset.csv", index=False)
        na_mask_pdays = dataset_with_na["pdays"].isna()
        max_of_pdays = dataset_with_na["pdays"].max()
        dataset_with_na.loc[na_mask_pdays, "pdays"] = np.random.randint(
            1, max_of_pdays + 1, size=na_mask_pdays.sum()
        )
        contact_choices = ["cellular", "telephone"]
        na_mask_contact = dataset_with_na["contact"].isna()
        dataset_with_na.loc[na_mask_contact, "contact"] = np.random.choice(
            contact_choices, size=na_mask_contact.sum()
        )
        dataset_final = dataset_with_na.dropna(subset=["education"]).copy()

        dataset_final = dataset_final.sample(frac=1).copy()
        no_samples = len(dataset_final)
        train_size = int(0.8 * no_samples)
        test_size = no_samples - train_size
        interepretable_feature_dataset = dataset_final[
            ["age", "balance", "housing", "education", "marital", "loan"]
        ].copy()
        interepretable_feature_test_dataset = interepretable_feature_dataset.iloc[
            train_size:
        ].copy()
        interepretable_feature_test_dataset.to_csv(
            "interpretable_feature_test_dataset.csv", index=False
        )

        dataset_final.loc[:, "z"] = dataset_final["age"]
        dataset_final.loc[:, "z"] = np.where(dataset_final["z"] >= 39, 1, 0)
        dataset_final.loc[:, "default"] = (
            dataset_final["default"].map({"yes": 1, "no": 0}).astype(int)
        )
        dataset_final.loc[:, "housing"] = (
            dataset_final["housing"].map({"yes": 1, "no": 0}).astype(int)
        )
        dataset_final.loc[:, "loan"] = (
            dataset_final["loan"].map({"yes": 1, "no": 0}).astype(int)
        )

        categorical_features = ["job", "contact", "month", "poutcome"]
        for column_name in categorical_features:
            unique_labels = dataset_final[column_name].unique()
            mapper = {}
            for i in range(len(unique_labels)):
                mapper[unique_labels[i]] = i + 1
            dataset_final.loc[:, column_name] = dataset_final[column_name].map(mapper)

        dataset_final.loc[:, "marital"] = (
            dataset_final["marital"]
            .map({"married": 1, "single": 2, "divorced": 3})
            .astype(int)
        )
        dataset_final.loc[:, "education"] = (
            dataset_final["education"]
            .map({"primary": 1, "secondary": 2, "tertiary": 3})
            .astype(int)
        )
        dataset_final.loc[:, "y"] = (
            dataset_final["y"].map({"yes": 1, "no": -1}).astype(int)
        )

        dataset_final_train = dataset_final.iloc[:train_size].copy()
        dataset_final_test = dataset_final.iloc[train_size:].copy()
        print(
            f"The number of samples in Training dataset = {dataset_final_train.shape[0]}."
        )
        print(
            f"The number of samples in Testing dataset = {dataset_final_test.shape[0]}."
        )
        dataset_final_train.to_csv("bank_data_train.csv", index=False)
        dataset_final_test.to_csv("bank_data_test.csv", index=False)
        print(
            "The Dataset has been saved as bank_data_train.csv and bank_data_test.csv"
        )
        print(
            "The Interpretable Dataset with specified embedded feature is saved in interepretable_feature_test_dataset.csv"
        )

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
            prediction_accurate = testing_task_B(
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
            prediction_fair = testing_task_C(
                x_test, y_test, z_test, theta_optimal_fair, gamma
            )
        print("\n\n")

    # Pick five test instances: three where the two models agree and two where
    # they disagree.
    samples_to_be_used = []
    temp_cnt = 0
    same_pred = []
    diff_pred = []
    for i in range(len(prediction_fair)):
        if prediction_fair[i] == prediction_accurate[i]:
            same_pred.append(i)
    for i in range(len(prediction_fair)):
        if prediction_fair[i] != prediction_accurate[i]:
            diff_pred.append(i)

    random.shuffle(same_pred)
    random.shuffle(diff_pred)
    for i in range(3):
        samples_to_be_used.append(same_pred[i])
    for i in range(2):
        samples_to_be_used.append(diff_pred[i])

    five_instance = df_test.iloc[samples_to_be_used].copy()
    five_instance["prediction_fair"] = [prediction_fair[i] for i in samples_to_be_used]
    five_instance["prediction_accurate"] = [
        prediction_accurate[i] for i in samples_to_be_used
    ]

    five_instance.to_csv("Five_Instances.csv", index=False)

    # For each instance, create 10 perturbations of the interpretable features,
    # record their Hamming distance from the original and both models'
    # probabilities, and save them for lime_explanations.py.

    interpret_feature_column = [
        "age",
        "balance",
        "loan",
        "housing",
        "education",
        "marital",
    ]
    for i in range(5):
        curr_row = five_instance.iloc[[i]].copy().reset_index(drop=True)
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

        # print(eval_dataframe)
        # print(final_dataframe)

        x_feat_matrix = eval_dataframe.to_numpy()
        x_feat_matrix = np.column_stack(
            (x_feat_matrix, np.ones(x_feat_matrix.shape[0]))
        )
        zz = x_feat_matrix @ theta_optimal_accurate
        final_dataframe["predict_accurate"] = 1 / (1 + np.exp(-zz))

        zz = x_feat_matrix @ theta_optimal_fair
        final_dataframe["predict_fair"] = 1 / (1 + np.exp(-zz))
        final_dataframe["hamming_distance"] = hamming_distance_column

        final_dataframe.to_csv(f"Local_Prediction_{i}.csv", index=False)
