import cvxpy as cp
import numpy as np
import pandas as pd
import os
from ucimlrepo import fetch_ucirepo 

def logistic_regression(x,y,z,c):
    '''
        This function is used for logistic regression.So here we implement what was given in problem statement.We make use of the binary cross entropy cost
        So for each sample , the individual cost is log(1+exp(-yi*theta.Txi)) mathematically. For a average cost we sum this for all i and then divide them with N.
        I make use of atomic cvxpy operations with vectorised processing to get the convergence quicker. 
        cp.logistic(z) is basicaly used on a vector z and its like applying exponential on elements of a vector -z.
        And then we add 1 to it, and then for each of the elements in this 1+e^(-z) we apply the log operation.
        Then cp.sum(z) basicaly sums up all the elements in a vector z.cp.multiply(a,b) basicaly does position wise multiplication of 2 
        arrays a and b and then return another array of same size as a and b which has position wise multiplication of elements.Using these I make the constraints and
        objective function.Then we have prob.solve() which basicaly uses SCS solver, with max_iters=10k and eps-1e-4,i.e. the duality gap between orginal problem
        and its dual formulation must be less than 1e-4.
    '''
    theta=cp.Variable(x.shape[1])
    N=y.shape[0]
    zmean=np.mean(z)
    cnet=N*c
    Nnet=2*N
    constraints=[(cp.abs(cp.sum(cp.multiply(z-zmean,x@theta))))<=cnet]
    obj=cp.Minimize(cp.sum(cp.logistic(-cp.multiply(y,x@theta)))/(Nnet))
    prob=cp.Problem(obj,constraints)
    prob.solve(solver=cp.SCS,max_iters=10000,eps=1e-4,verbose=False)
    return theta.value

def testing(x_test,y_test,z_test,theta,c,train,test):
    '''
        This function just uses the optimal theta to predict the outcomes for xtest.And using ytest we compare
        the accuracy.Also using ztest we find the positive predictions for both z=1 and z=0 classes. Using this we calculate the 
        p% value.We print the accuracy and p% for the given gamma.
    '''
    tot_no_z_0=0
    tot_no_z_1=0
    positive_prediction_in_z_0=0
    positive_prediction_in_z_1=0
    no_of_correct_predictions=0
    N=y_test.shape[0]
    for i in range(N):
        if z_test[i]==0:
            tot_no_z_0=tot_no_z_0+1
            dtheta=x_test[i]@theta
            if dtheta>=0:
                positive_prediction_in_z_0=positive_prediction_in_z_0+1
                if y_test[i]==1:
                    no_of_correct_predictions=no_of_correct_predictions+1
            else:
                if y_test[i]==-1:
                    no_of_correct_predictions=no_of_correct_predictions+1
        else:
            tot_no_z_1=tot_no_z_1+1
            dtheta=x_test[i]@theta
            if dtheta>=0:
                positive_prediction_in_z_1=positive_prediction_in_z_1+1
                if y_test[i]==1:
                    no_of_correct_predictions=no_of_correct_predictions+1
            else:
                if y_test[i]==-1:
                    no_of_correct_predictions=no_of_correct_predictions+1
    p_0=positive_prediction_in_z_0/(tot_no_z_0+1e-6)
    p_1=positive_prediction_in_z_1/(tot_no_z_1+1e-6)
    r=p_0/(p_1+1e-8)
    p_percent=np.round(100*(min(r,1/(r+1e-8))),2)
    accuracy=np.round(100*(no_of_correct_predictions/(N+1e-4)),2)
    print(f"At c = {c} , Accuarcy = {accuracy}% , p% = {p_percent}% \n")


if __name__=="__main__":
    '''
        So first of all we data processing , using the uciml repo server we get the orginal data.Then we remove Nan from pdays
        and contact choices by randomly selecting some values. Then we drop the rows with nan for education.Once all these are
        done we go for shuffling the data randomly. After that we embedd the data, and then we normalise the data, split it
        and finally save it as .csv file.
    '''
    if not (os.path.exists("bank_data_test.csv") and os.path.exists("bank_data_train.csv")):

        print("Accessing the dataset from ucimlrepo.Please wait....")
        bank_marketing=fetch_ucirepo(id=222) 
        print("Access completed.Now cleaning the data")
        X=bank_marketing.data.features 
        Y=bank_marketing.data.targets
        
        dataset_with_na=pd.concat([X,Y],axis=1)
        print("Saving orginal dataset before cleaning as Orginal_Bank_Dataset.csv")
        dataset_with_na.to_csv("Orginal_Bank_Dataset.csv",index=False)
        na_mask_pdays=dataset_with_na['pdays'].isna()
        max_of_pdays=dataset_with_na['pdays'].max()
        dataset_with_na.loc[na_mask_pdays,'pdays']=np.random.randint(1,max_of_pdays+1,size=na_mask_pdays.sum())
        contact_choices=['cellular','telephone']
        na_mask_contact=dataset_with_na['contact'].isna()
        dataset_with_na.loc[na_mask_contact,'contact']=np.random.choice(contact_choices,size=na_mask_contact.sum())
        dataset_final=dataset_with_na.dropna(subset=['education']).copy()

        dataset_final=dataset_final.sample(frac=1).copy()
        no_samples=len(dataset_final)
        train_size=int(0.8*no_samples)
        test_size=no_samples-train_size
        interepretable_feature_dataset=dataset_final[['age','balance','housing','education','marital','loan']].copy()
        interepretable_feature_test_dataset=interepretable_feature_dataset.iloc[train_size:].copy()
        interepretable_feature_test_dataset.to_csv("interpretable_feature_test_dataset.csv",index=False)
        
        dataset_final.loc[:, 'z'] = dataset_final['age']
        dataset_final.loc[:, 'z'] = np.where(dataset_final['z'] >= 39, 1, 0)
        dataset_final.loc[:, 'default'] = dataset_final['default'].map({'yes':1,'no':0}).astype(int)
        dataset_final.loc[:, 'housing'] = dataset_final['housing'].map({'yes':1,'no':0}).astype(int)
        dataset_final.loc[:, 'loan'] = dataset_final['loan'].map({'yes':1,'no':0}).astype(int)


        categorical_features=['job','contact','month','poutcome']
        for column_name in categorical_features:
            unique_labels=dataset_final[column_name].unique()
            mapper={}
            for i in range(len(unique_labels)):
                mapper[unique_labels[i]]=i+1
            dataset_final.loc[:, column_name] = dataset_final[column_name].map(mapper)

        dataset_final.loc[:, 'marital'] = dataset_final['marital'].map({'married':1,'single':2,'divorced':3}).astype(int)
        dataset_final.loc[:, 'education'] = dataset_final['education'].map({'primary':1,'secondary':2,'tertiary':3}).astype(int)


        dataset_final.loc[:, 'y'] = dataset_final['y'].map({'yes':1,'no':-1}).astype(int)

        dataset_final_train=dataset_final.iloc[:train_size].copy()
        dataset_final_test=dataset_final.iloc[train_size:].copy()
        print(f"The number of samples in Training dataset = {dataset_final_train.shape[0]}.")
        print(f"The number of samples in Testing dataset = {dataset_final_test.shape[0]}.")
        dataset_final_train.to_csv("bank_data_train.csv", index=False)
        dataset_final_test.to_csv("bank_data_test.csv", index=False)
        print("The Dataset has been saved as bank_data_train.csv and bank_data_test.csv")
        print("The Interpretable Dataset with specified embedded feature is saved in interepretable_feature_test_dataset.csv")
    
    print("Now training the bank dataset using Assignment Task B's algorithm")
    list_of_features=pd.read_csv('bank_data_train.csv',nrows=0).columns.tolist()
    list_of_features.remove('y')
    list_of_features.remove('z')
    filenames=[["bank_data_train.csv","bank_data_test.csv","Bank Marketing Dataset",list_of_features]]
    threshold_value=[0.8,0.5,0.2,0]
    for temp in filenames:
        train=temp[0]
        test=temp[1]
        trainable_features=temp[3]
        try:
            df_train=pd.read_csv(train)
        except FileNotFoundError:
            print(f"File {train} not found.")
            continue
        feature_matrix_train=[]
        mean_feat=[]
        std_dev_feat=[]
        for feat in trainable_features:
            feature_matrix_train.append(df_train[feat].to_numpy())
            mean_feat.append(df_train[feat].mean())
            std_dev_feat.append(df_train[feat].std())
        mean_stddev_df=pd.DataFrame([mean_feat,std_dev_feat],columns=trainable_features)
        mean_stddev_df.to_csv("Mean_Stddev.csv",index=False)
        y=df_train['y'].to_numpy()
        z=df_train['z'].to_numpy()
        x_feat=np.column_stack(feature_matrix_train)
        for j in range(x_feat.shape[1]):
            x_feat[:,j]=(x_feat[:,j]-x_feat[:,j].mean())/(x_feat[:,j].std())
        N=y.shape[0]
        x=np.column_stack((x_feat,np.ones(N)))
        try:
            df_test=pd.read_csv(test)
        except FileNotFoundError:
            print(f"File {test} not found.")
            continue
        feature_matrix_test=[]
        for feat in trainable_features:
            feature_matrix_test.append(df_test[feat].to_numpy())
        y_test=df_test['y']
        z_test=df_test['z']
        x_test_feat=np.column_stack(feature_matrix_test)
        for j in range(x_test_feat.shape[1]):
            x_test_feat[:,j]=(x_test_feat[:,j]-x_test_feat[:,j].mean())/(x_test_feat[:,j].std())

        N_test=y_test.shape[0]
        x_test=np.column_stack((x_test_feat,np.ones(N_test)))
        
        print(f"\n{temp[2]} dataset")
        print(f"\nUsing {train} for training and {test} for testing\n")
        for c in threshold_value:
            theta_optimal=logistic_regression(x,y,z,c)
            testing(x_test,y_test,z_test,theta_optimal,c,train,test)
        print("\n\n")
        