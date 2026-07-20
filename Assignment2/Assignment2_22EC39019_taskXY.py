import cvxpy as cp
import numpy as np
import pandas as pd
import os
import random
from ucimlrepo import fetch_ucirepo 

def logistic_regression_task_B(x,y,z,c):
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

def testing_task_B(x_test,y_test,z_test,theta,c,train,test):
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
    prediction_model_accurate=[]
    for i in range(N):
        dtheta=x_test[i]@theta
        if dtheta>=0:
            prediction_model_accurate.append(1)
        else:
            prediction_model_accurate.append(0)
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
    print(f"Accuarcy = {accuracy}% , p% = {p_percent}% \n")
    return prediction_model_accurate

def unconstrained_logistic_regression_task_C(x,y):
    '''
        Used to find the optimal theta.We basically train x,y without any constraint and same objective function as task B
    '''
    theta=cp.Variable(x.shape[1])
    N=y.shape[0]
    constraints=[]
    obj=cp.Minimize(cp.sum(cp.logistic(-cp.multiply(y,x@theta)))/(2*N))
    prob=cp.Problem(obj,constraints)
    prob.solve()
    return theta.value

def logistic_regression_task_C(x,y,z,gamma):
    '''
        This is the logistic regression where we minimise the covariance and we have relaxation of losses as constriant.
        Here there are N constraints for relaxation, i.e. every individual loss function for all N points.
        This function doesnt work that nicely i.e. with increase in gamma the accuracy and p% values barely change despite long maxiters and low eps,
        Where eps is the difference between real problem and its dual formulation.The reason I believe this is happening is that because there are abt 8000 constraints to be satisfied,
        the wiggle room for theta is very less , as theta has dimension of no. of features+1,which is 3.So even one outlier among the individual causes
        theta to be constrained and hence not change much even with increasing gamma.
        I made use of atomic functions of cvxpy to parallelise the optimisation, for eg I used cp.logistic,cp.multiply,cp.sum etc
    '''
    theta=cp.Variable(x.shape[1])
    N=y.shape[0]
    zmean=np.mean(z)
    obj=cp.Minimize(cp.abs(cp.sum(cp.multiply(z-zmean,(x@theta)/N))))
    theta_star=unconstrained_logistic_regression_task_C(x,y)
    unconstrain_loss=cp.logistic(-cp.multiply(y,x@theta_star)).value
    netval=(1+gamma)*unconstrain_loss
    constraints=[cp.logistic(-cp.multiply(y,x@theta))<=netval]
    prob=cp.Problem(obj,constraints)
    prob.solve(solver=cp.SCS,max_iters=100000,eps=1e-3,verbose=False)
    return theta.value

def logistic_regression_modified_task_C(x,y,z,gamma):
    '''
        So here we use same as obective function as above logistic.We just make one modification in the constraint, i.e.
        instead of using individual constraint we take the average.In this we are able to observe the trend i.e. with increasing gamma 
        value accuracy drops but p% rises.Although at gamma = 4 p% reaches around 80%+.As a result I take gamma values for 3&4 apart from the ones mentioned in the list.
        Over that I have made use of atomic operations from cvxpy for vectorised optimisation at prob.solve().For a even more accurate reduce eps
        which is the duality gap and increase max_iters.
    '''
    theta=cp.Variable(x.shape[1])
    N=y.shape[0]
    zmean=np.mean(z)
    obj=cp.Minimize(cp.abs(cp.sum(cp.multiply(z-zmean,x@theta)/N)))
    theta_optimal_unconstrain=unconstrained_logistic_regression_task_C(x,y)
    upper_limit=(1+gamma)*(np.sum(np.log(1+np.exp(-np.multiply(y,x@theta_optimal_unconstrain)))))/N
    constraints=[cp.sum(cp.logistic(-cp.multiply(y,x@theta))/N)<=upper_limit]
    prob=cp.Problem(obj,constraints)
    prob.solve(solver=cp.SCS,max_iters=100000, eps=0.005,verbose=False)
    return theta.value

def testing_task_C(x_test,y_test,z_test,theta,gamma):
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
    prediction_model_fair=[]
    for i in range(N):
        dtheta=x_test[i]@theta
        if dtheta>=0:
            prediction_model_fair.append(1)
        else:
            prediction_model_fair.append(0)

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
    print(f"Accuarcy = {accuracy}% , p% = {p_percent}% \n")
    return prediction_model_fair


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
    

    """
    Now we train the trainset using Model accurate and Model Fair.Then we receive the theta_optimal for both the models.
    """
    list_of_features=pd.read_csv('bank_data_train.csv',nrows=0).columns.tolist()
    list_of_features.remove('y')
    list_of_features.remove('z')
    filenames=[["bank_data_train.csv","bank_data_test.csv","Bank Marketing Dataset",list_of_features]]
    threshold_value=[3]
    prediction_accurate=None
    print("Training the dataset using Model-Accurate")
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
            theta_optimal_accurate=logistic_regression_task_B(x,y,z,c)
            prediction_accurate=testing_task_B(x_test,y_test,z_test,theta_optimal_accurate,c,train,test)
        print("\n\n")
        
    prediction_fair=None
    gamma_values=[0.3]
    print("Training the dataset using Model-Fair")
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
        for feat in trainable_features:
            feature_matrix_train.append(df_train[feat].to_numpy())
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
        for gamma in gamma_values:
            theta_optimal_fair=logistic_regression_modified_task_C(x,y,z,gamma)
            #theta_optimal=logistic_regression_task_C(x,y,z,gamma)
            prediction_fair=testing_task_C(x_test,y_test,z_test,theta_optimal_fair,gamma)
        print("\n\n")


    """
    Now that we have the theta optimal for both the models, and we also have the prediction from the test dataset, what we do next
    is randomly select three outputs which have the same outputs for accurate and fair model, and then we also take 2 random samples 
    which have different prediction.Then we store the feature values for these sampled outputs.
    """
    samples_to_be_used=[]
    temp_cnt=0
    same_pred=[]
    diff_pred=[]
    for i in range(len(prediction_fair)):
        if prediction_fair[i]==prediction_accurate[i]:
            same_pred.append(i)
    for i in range(len(prediction_fair)):
        if prediction_fair[i]!=prediction_accurate[i]:
            diff_pred.append(i)

    random.shuffle(same_pred)
    random.shuffle(diff_pred)
    for i in range(3):
        samples_to_be_used.append(same_pred[i])
    for i in range(2):
        samples_to_be_used.append(diff_pred[i])

    five_instance=df_test.iloc[samples_to_be_used].copy()
    five_instance['prediction_fair']=[prediction_fair[i] for i in samples_to_be_used]
    five_instance['prediction_accurate']=[prediction_accurate[i] for i in samples_to_be_used]

    five_instance.to_csv("Five_Instances.csv",index=False)


    """
    Now that we got the five instances, for each of them we first embedd them in binary (for the interpretable feature).After that we
    perturb them , once we perturb them we get the new samples.We get 10 such new perturbed samples.Now for each of the perturbed sample,
    we assign a random value based on the binary value currently there.Now using the theta optimal that we had obtained from 
    both the models and then using sigmoid on top of that we store the outputs as probabilities.We save these outputs and features
    in  a csv file with the sample number, this csv file is used in task Z.
    """

    interpret_feature_column=['age','balance','loan','housing','education','marital']
    for i in range(5):
        curr_row=five_instance.iloc[[i]].copy().reset_index(drop=True)
        curr_row=curr_row.drop('y',axis=1)
        curr_row=curr_row.drop('z',axis=1)
        curr_row=curr_row.drop('prediction_accurate',axis=1)
        curr_row=curr_row.drop('prediction_fair',axis=1)
        embedded_version=curr_row.copy()
        curr_perturbation=curr_row.copy()
        if(embedded_version['age'].iloc[0]>=39):
            embedded_version.loc[0,'age']=1
        else:
            embedded_version.loc[0,'age']=0

        if(embedded_version['balance'].iloc[0]>=448):
            embedded_version.loc[0,'balance']=1
        else:
            embedded_version.loc[0,'balance']=0
        
        if(embedded_version['education'].iloc[0]<=2):
            embedded_version.loc[0,'education']=1
        else:
            embedded_version.loc[0,'education']=0
        
        if(embedded_version['marital'].iloc[0]==1):
            embedded_version.loc[0,'marital']=1
        else:
            embedded_version.loc[0,'marital']=0

        hamming_distance_column=[0]
        rows_list=[curr_row.copy()]
        for kk in range(10):
            curr=0
            hamming_distance=0
            curr_perturbation=curr_row.copy()
            if np.random.randn()>=0.5:
                curr=1-embedded_version['age'].iloc[0]
                hamming_distance=hamming_distance+1
            else:
                curr=embedded_version['age'].iloc[0]
            if(curr==0):
                curr_perturbation.loc[0,'age']=random.randint(20,38)
            else:
                curr_perturbation.loc[0,'age']=random.randint(39,95)
            

            if np.random.randn()>=0.5:
                curr=1-embedded_version['balance'].iloc[0]
                hamming_distance=hamming_distance+1
            else:
                curr=embedded_version['balance'].iloc[0]
            if(curr==0):
                curr_perturbation.loc[0,'balance']=random.randint(-50,487)
            else:
                curr_perturbation.loc[0,'balance']=random.randint(488,5000)
        

            if np.random.randn()>=0.5:
                curr=1-embedded_version['housing'].iloc[0]
                hamming_distance=hamming_distance+1
            else:
                curr=embedded_version['housing'].iloc[0]
            if(curr==0):
                curr_perturbation.loc[0,'housing']=0
            else:
                curr_perturbation.loc[0,'housing']=1
            

            if np.random.randn()>=0.5:
                curr=1-embedded_version['education'].iloc[0]
                hamming_distance=hamming_distance+1
            else:
                curr=embedded_version['education'].iloc[0]
            if(curr==0):
                curr_perturbation.loc[0,'education']=3
            else:
                curr_perturbation.loc[0,'education']=random.randint(1,2)


            if np.random.randn()>=0.5:
                curr=1-embedded_version['marital'].iloc[0]
                hamming_distance=hamming_distance+1
            else:
                curr=embedded_version['marital'].iloc[0]
            if(curr==0):
                curr_perturbation.loc[0,'marital']=random.randint(2,3)
            else:
                curr_perturbation.loc[0,'marital']=1


            if np.random.randn()>=0.5:
                curr=1-embedded_version['loan'].iloc[0]
                hamming_distance=hamming_distance+1
            else:
                curr=embedded_version['loan'].iloc[0]
            if(curr==0):
                curr_perturbation.loc[0,'loan']=0
            else:
                curr_perturbation.loc[0,'loan']=1
            
            rows_list.append(curr_perturbation.copy())
            hamming_distance_column.append(hamming_distance)

        final_dataframe=pd.concat(rows_list,ignore_index=True)
        eval_dataframe=final_dataframe.copy()
        for curr in eval_dataframe.columns.tolist():
            eval_dataframe[curr]=(eval_dataframe[curr]-mean_stddev_df[curr].iloc[0])/(mean_stddev_df[curr].iloc[1])
        
        #print(eval_dataframe)
        #print(final_dataframe)

        x_feat_matrix=eval_dataframe.to_numpy()
        x_feat_matrix=np.column_stack((x_feat_matrix,np.ones(x_feat_matrix.shape[0])))
        zz=(x_feat_matrix@theta_optimal_accurate)
        final_dataframe['predict_accurate']=1/(1+np.exp(-zz))

        zz=(x_feat_matrix@theta_optimal_fair)
        final_dataframe['predict_fair']=1/(1+np.exp(-zz))
        final_dataframe['hamming_distance']=hamming_distance_column
        
        final_dataframe.to_csv(f"Local_Prediction_{i}.csv",index=False)

        

    