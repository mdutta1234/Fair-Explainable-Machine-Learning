import numpy as np
import pandas as pd
import cvxpy as cp

def rotate_xy(x,y,phi):
    x_prime=np.cos(phi)*x-np.sin(phi)*y
    y_prime=np.sin(phi)*x+np.cos(phi)*y
    return x_prime,y_prime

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
    constraints=[((1/N)*cp.sum(cp.multiply(z-zmean,x@theta)))<=c,((1/N)*cp.sum(cp.multiply(z-zmean,x@theta)))>=-c]
    obj=cp.Minimize(cp.sum(cp.logistic(-cp.multiply(y,x@theta)))/(2*N))
    prob=cp.Problem(obj,constraints)
    prob.solve()
    return theta.value

def unconstrained_logistic_regression(x,y):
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
        Same as in Task C.So as in task B I mentioned the functions of various atomic functions of cvxpy, using those we 
        make the constraints and objective function
    '''
    theta=cp.Variable(x.shape[1])
    N=y.shape[0]
    zmean=np.mean(z)
    obj=cp.Minimize(cp.abs(cp.sum(cp.multiply(z-zmean,x@theta))))/N
    theta_optimal_unconstrain=unconstrained_logistic_regression(x,y)
    upper_limit=(1+gamma)*(np.sum(np.log(1+np.exp(-np.multiply(y,x@theta_optimal_unconstrain)))))/N
    constraints=[cp.sum(cp.logistic(-cp.multiply(y,x@theta))/N)<=upper_limit]
    prob=cp.Problem(obj,constraints)
    prob.solve(solver=cp.SCS,eps=1e-3,verbose=False)
    return theta.value

def testing(x_test,y_test,z_test,theta):
    '''
        This function just uses the optimal theta to predict the outcomes for xtest.And using ytest we compare
        the accuracy.Also using ztest we find the positive predictions for both z=1 and z=0 classes. Using this we calculate the 
        p% value.We print the accuracy and p%.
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
    accuracy=np.round(100*(no_of_correct_predictions/(N+0.0001)),2)
    print(f"Accuarcy = {accuracy}% , p% = {p_percent} \n")

if __name__=='__main__':
    '''
        So here what we do is load the orginal x dataset which wasnt normalised and then we apply the equation as in assignment to get E(x) for different noise variance.
        And then we generate the noisy y.Using this noisy y we generate z after using pi/4 rotated version of x.We train the model on noisy data.Then we test it against
        clean test dataset for pi/4 rotation to see how well it fairs.
    '''
    df=pd.read_csv('Orginal_Synthetic_x_feature_values_not_normalised.csv')
    x1=df['x1'].to_numpy()
    x2=df['x2'].to_numpy()
    x=np.column_stack((x1,x2))
    meu1=np.array([1,-3])
    meu2=np.array([-3,2])
    sigma1=np.array([[3,1],[1,2]])
    sigma2=np.array([[7,1],[1,10]])
    N=x.shape[0]
    y=np.zeros(N)
    p_1=np.zeros(N)
    p_2=np.zeros(N)
    inv1=np.linalg.inv(sigma1)
    det1=np.linalg.det(sigma1)
    k1=(1/(2*np.pi*np.sqrt(det1)))
    for i in range(N):
         p_1[i]=(k1*np.exp(-0.5*(x[i]-meu1).T@inv1@(x[i]-meu1)))
    inv2=np.linalg.inv(sigma2)
    det2=np.linalg.det(sigma2)
    k2=(1/(2*np.pi*np.sqrt(det2)))
    for i in range(N):
         p_2[i]=(k2*np.exp(-0.5*(x[i]-meu2).T@inv2@(x[i]-meu2)))

    sigma_list=[0.4,0.7]
    x1_prime,x2_prime=rotate_xy(x1,x2,np.pi/4)
    x_prime=np.column_stack((x1_prime,x2_prime))
    p1_prime=np.zeros(N)
    p2_prime=np.zeros(N)
    for i in range(N):
         p1_prime[i]=(k1*np.exp(-0.5*(x_prime[i]-meu1).T@inv1@(x_prime[i]-meu1)))
    for i in range(N):
         p2_prime[i]=(k2*np.exp(-0.5*(x_prime[i]-meu2).T@inv2@(x_prime[i]-meu2)))

    prob_values=p1_prime/(p1_prime+p2_prime+0.00001)
    z=np.random.binomial(1,prob_values)
    x_norm=np.column_stack(((x1-np.mean(x1))/(np.std(x1)+0.00001),(x2-np.mean(x2))/(np.std(x2)+0.00001)))
    x_final=np.column_stack((x_norm,np.ones(N)))
    xtrain=x_final
    ztrain=z

    df_test=pd.read_csv('Test_Synthetic_Data_0.25pi.csv')
    xtest1=df_test['x1'].to_numpy()
    xtest2=df_test['x2'].to_numpy()
    x_test=np.column_stack((xtest1,xtest2))
    xtest=np.column_stack((x_test,np.ones(x_test.shape[0])))
    ztest=df_test['z'].to_numpy()
    ytest=df_test['y'].to_numpy()

    for sigma in sigma_list:
        epsilon=np.random.normal(0,sigma,N)
        temp=np.log(p_1/p_2)+epsilon
        for i in range(N):
            if temp[i]>=0:
                y[i]=1
            else:
                y[i]=-1
        ytrain=y
        print(f"Training as in Task B with sigma={sigma}")
        theta_optimal_taskb=logistic_regression_task_B(xtrain,ytrain,ztrain,0)
        testing(xtest,ytest,ztest,theta_optimal_taskb)
        
        print(f"Training as in Task C with sigma={sigma}")
        theta_optimal_taskc=logistic_regression_task_C(xtrain,ytrain,ztrain,0)
        testing(xtest,ytest,ztest,theta_optimal_taskc)


        
        
