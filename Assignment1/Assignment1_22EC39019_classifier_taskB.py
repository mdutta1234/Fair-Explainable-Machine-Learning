import cvxpy as cp
import numpy as np
import pandas as pd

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
        The main function basically loads the data from csv file into numpy arrays which can be directly passed into
        train and test functions.Note unless task A isnt run first then none of the csv files will be generated in the local directory.Thats 
        why its important to have all 4 codes from task A to D in the same directory and then first execute task A you get the datasets
        in the directory and then via relative addressing present here we load the datasets in this code.Once we generate np arrays out of the
        datasets we pass them into training and testing functions.
    '''
    filenames=[["Train_Synthetic_Data_0.125pi.csv","Test_Synthetic_Data_0.125pi.csv","pi/8",['x1','x2']],["Train_Synthetic_Data_0.167pi.csv","Test_Synthetic_Data_0.167pi.csv","pi/6",['x1','x2']],["Train_Synthetic_Data_0.25pi.csv","Test_Synthetic_Data_0.25pi.csv","pi/4",['x1','x2']],["Train_Synthetic_Data_0.5pi.csv","Test_Synthetic_Data_0.5pi.csv","pi/2",['x1','x2']],["Train_Synthetic_Data_1.0pi.csv","Test_Synthetic_Data_1.0pi.csv","pi",['x1','x2']],["Train_Real_dataset.csv","Test_Real_dataset.csv","Real Dataset",['age','workclass','fnlwgt','education','education-num','marital-status','occupation','relationship','capital-gain','capital-loss','hours-per-week','native-country']]]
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
        for feat in trainable_features:
            feature_matrix_train.append(df_train[feat].to_numpy())
        y=df_train['y'].to_numpy()
        z=df_train['z'].to_numpy()
        x_feat=np.column_stack(feature_matrix_train)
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
        N_test=y_test.shape[0]
        x_test=np.column_stack((x_test_feat,np.ones(N_test)))
        
        print(f"\n{temp[2]} dataset")
        print(f"\nUsing {train} for training and {test} for testing\n")
        for c in threshold_value:
            theta_optimal=logistic_regression(x,y,z,c)
            testing(x_test,y_test,z_test,theta_optimal,c,train,test)
        print("\n\n")
        