"""Assignment 2: LIME explanations for the five selected instances."""

import numpy as np
import pandas as pd
import os

if __name__ == "__main__":
    # Fit a weighted linear model (closed form) to each model's outputs on the
    # perturbed samples, using weights exp(-hamming_distance^2 / 4).

    for fl_no in range(5):
        if os.path.exists(f"Local_Prediction_{fl_no}.csv"):
            df = pd.read_csv(f"Local_Prediction_{fl_no}.csv")
            wt = df["hamming_distance"].to_numpy()
            wt = np.exp(-(wt**2) / 4)
            df["age"] = np.where(df["age"] >= 39, 1, 0)
            df["balance"] = np.where(df["balance"] >= 448, 1, 0)
            df["education"] = np.where(df["education"] == 3, 0, 1)
            df["marital"] = np.where(df["marital"] == 1, 1, 0)
            x_train = df[
                ["age", "balance", "housing", "education", "marital", "loan"]
            ].to_numpy()
            x_train = np.hstack([x_train, np.ones((x_train.shape[0], 1))])
            y_train_accurate = df["predict_accurate"]
            y_train_fair = df["predict_fair"]

            beta1 = np.linalg.pinv(x_train.T @ np.diag(wt) @ x_train) @ (
                x_train.T @ np.diag(wt) @ y_train_accurate
            )
            beta2 = np.linalg.pinv(x_train.T @ np.diag(wt) @ x_train) @ (
                x_train.T @ np.diag(wt) @ y_train_fair
            )

            print(f"Model Accurate for Local_Prediction_{fl_no}.csv")
            print("Age coefficient : ", beta1[0])
            print("Balance coefficient : ", beta1[1])
            print("Housing coefficient : ", beta1[2])
            print("Education coefficient : ", beta1[3])
            print("Marital coefficient : ", beta1[4])
            print("Loan coefficient : ", beta1[5])
            print("Intercept : ", beta1[6])

            print()

            print(f"Model Fair for Local_Prediction_{fl_no}.csv")
            print("Age coefficient : ", beta2[0])
            print("Balance coefficient : ", beta2[1])
            print("Housing coefficient : ", beta2[2])
            print("Education coefficient : ", beta2[3])
            print("Marital coefficient : ", beta2[4])
            print("Loan coefficient : ", beta2[5])
            print("Intercept : ", beta2[6])

            print("\n\n\n")
        else:
            print("path not there")
