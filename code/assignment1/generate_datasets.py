"""Assignment 1, Task A: create the synthetic and Adult train/test datasets."""

import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo


def rotate_xy(x, y, phi):
    """Rotate the points (x, y) by the angle phi."""
    x_prime = np.cos(phi) * x - np.sin(phi) * y
    y_prime = np.sin(phi) * x + np.cos(phi) * y
    return x_prime, y_prime


if __name__ == "__main__":
    # Synthetic data: draw x from one of two Gaussians depending on y, then sample
    # z from a Bernoulli distribution based on the rotated x. Split 80/20.
    total_no_points = 10000
    y = 2 * np.random.randint(0, 2, total_no_points) - 1
    meu1 = np.array([1, -3])
    sigma1 = np.array([[3, 1], [1, 2]])
    meu2 = np.array([-3, 2])
    sigma2 = np.array([[7, 1], [1, 10]])
    x1 = np.zeros(total_no_points)
    x2 = np.zeros(total_no_points)
    p1 = 0
    p2 = 0
    normal1 = np.random.multivariate_normal(meu1, sigma1, size=total_no_points)
    normal2 = np.random.multivariate_normal(meu2, sigma2, size=total_no_points)
    for i in range(total_no_points):
        if y[i] == 1:
            x1[i] = normal1[p1][0]
            x2[i] = normal1[p1][1]
            p1 = p1 + 1
        else:
            x1[i] = normal2[p2][0]
            x2[i] = normal2[p2][1]
            p2 = p2 + 1

    x = np.column_stack((x1, x2))
    df_x_ = pd.DataFrame(x, columns=["x1", "x2"])
    df_x_.to_csv("Orginal_Synthetic_x_feature_values_not_normalised.csv", index=False)
    x_norm = np.column_stack(
        (
            (x1 - np.mean(x1)) / (np.std(x1) + 0.00001),
            (x2 - np.mean(x2)) / (np.std(x2) + 0.00001),
        )
    )
    angles = [np.pi, np.pi / 2, np.pi / 4, np.pi / 6, np.pi / 8]

    for phi in angles:
        x1_prime, x2_prime = rotate_xy(x1, x2, phi)
        x1_x2_prime = np.column_stack((x1_prime, x2_prime))
        inv1 = np.linalg.inv(sigma1)
        temp1 = (x1_x2_prime - meu1) @ inv1
        e_power_part1 = np.sum(temp1 * (x1_x2_prime - meu1), axis=1)
        p_1 = (1 / (2 * np.pi * np.sqrt(np.linalg.det(sigma1)))) * np.exp(
            -0.5 * e_power_part1
        )
        inv2 = np.linalg.inv(sigma2)
        temp2 = (x1_x2_prime - meu2) @ inv2
        e_power_part2 = np.sum(temp2 * (x1_x2_prime - meu2), axis=1)
        p_2 = (1 / (2 * np.pi * np.sqrt(np.linalg.det(sigma2)))) * np.exp(
            -0.5 * e_power_part2
        )
        prob_values = p_1 / (p_1 + p_2 + 0.00001)
        z = np.random.binomial(1, prob_values)
        xzy = np.column_stack((x_norm, z, y))
        df_train = pd.DataFrame(
            xzy[: int(0.8 * total_no_points)], columns=["x1", "x2", "z", "y"]
        )
        df_train.to_csv(
            f"Train_Synthetic_Data_{np.round((phi/np.pi),3)}pi.csv", index=False
        )
        print(f"Generated Train Synthetic Data for {np.round((phi/np.pi),3)}pi")
        df_test = pd.DataFrame(
            xzy[int(0.8 * total_no_points) :], columns=["x1", "x2", "z", "y"]
        )
        df_test.to_csv(
            f"Test_Synthetic_Data_{np.round((phi/np.pi),3)}pi.csv", index=False
        )
        print(f"Generated Test Synthetic Data for {np.round((phi/np.pi),3)}pi")

        correlation = np.corrcoef(z, y)[0, 1]
        print(
            f"Correlation (phi={np.round((phi/np.pi),3)}pi): {np.round(correlation,3)}"
        )
        print()

    df_x = pd.DataFrame(x, columns=["x1", "x2"])
    df_x.to_csv("Orginal_Synthetic_x_feature_values.csv", index=False)

    # Adult dataset: drop rows with missing values and the 'race' column, label
    # encode the categorical columns (one-hot would give too many features),
    # normalise the features, map sex to z and income to y, and split 80/20.
    print("Downloading the real dataset")
    adult = fetch_ucirepo(id=2)
    print("Real Dataset Downloaded.Now cleaning the data.")
    X = adult.data.features
    y = adult.data.targets
    df_realdataset_with_null = pd.concat([X, y], axis=1)
    df_realdataset_with_null.replace("?", np.nan, inplace=True)
    df_realdataset_race = df_realdataset_with_null.dropna()
    df_realdataset = df_realdataset_race.drop("race", axis=1)
    df_realdataset.rename(columns={"sex": "z", "income": "y"}, inplace=True)
    categorical_columns = [
        "workclass",
        "education",
        "marital-status",
        "occupation",
        "relationship",
        "native-country",
    ]
    for column_name in categorical_columns:
        unique_labels = df_realdataset[column_name].unique()
        mapper = {}
        for i in range(len(unique_labels)):
            mapper[unique_labels[i]] = i + 1
        df_realdataset[column_name] = df_realdataset[column_name].map(mapper)
    all_columns = df_realdataset.columns.tolist()
    for column_name in all_columns:
        if column_name == "z" or column_name == "y":
            continue
        df_realdataset[column_name] = (
            df_realdataset[column_name] - df_realdataset[column_name].mean()
        ) / (df_realdataset[column_name].std() + 0.00001)
    dict_sex = {"Male": 0, "Female": 1}
    dict_income = {"<=50K": -1, ">50K": 1}
    df_realdataset["z"] = df_realdataset["z"].map(dict_sex)
    df_realdataset["y"] = df_realdataset["y"].map(dict_income)
    df_final_realdataset = df_realdataset.dropna()
    real_df_train = df_final_realdataset[: int(0.8 * len(df_final_realdataset))]
    real_df_test = df_final_realdataset[int(0.8 * len(df_final_realdataset)) :]
    real_df_train.to_csv("Train_Real_dataset.csv", index=False)
    real_df_test.to_csv("Test_Real_dataset.csv", index=False)
    print(
        "Real Dataset cleaned and saved as Train_Real_dataset.csv and Test_Real_dataset.csv"
    )
