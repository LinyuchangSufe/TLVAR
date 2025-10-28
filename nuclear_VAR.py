import numpy as np
import cvxpy as cp
from sklearn.model_selection import TimeSeriesSplit
from numpy.linalg import svd
from collections import namedtuple
from tensorOp import tensor_op
from basic_function import *

def VAR_NN(Y, p, lambda_value=None, clist=None, n_split=5):
    """
    Estimate VAR coefficients using nuclear norm regularization with time-series-specific cross-validation.
    
    Parameters:
    - Y (np.ndarray): The T x N time series dataset.
    - p (int): The lag order of the VAR model.
    - lambda_value (float, optional): The regularization parameter. If None, cross-validation is used.
    - clist (list, optional): List of scaling factors for lambda. Required if lambda_value is None.
    - n_split (int): Number of splits for time-series cross-validation.

    Returns:
    - A (np.ndarray): The estimated VAR coefficient matrix of shape (N, N*p).
    - best_lambda (float): The selected lambda value (if cross-validation is used).
    """
    T, N = Y.shape
    T_adjusted = T - p  # Adjusted time steps after considering lag

    # Create lagged matrix X_lagged
    X_lagged = get_X(Y,p)
    Y_target = Y[p:]
    Y_target.shape
    X_lagged.shape
    # Standardize loss function by dividing by (2 * T_adjusted)
    scale_factor = 2 * T_adjusted

    # Default lambda scaling factor
    lambda_scale = np.sqrt(N * p / T)

    if lambda_value is None:
        if clist is None:
            clist=[i/2.5 for i in range(1,11)]

        c_error = np.zeros(len(clist))

        # Time-series cross-validation with at least half the data for training
        initial_train_size = T_adjusted // 2
        remaining_indices = np.arange(initial_train_size, T_adjusted)

        for n, c in enumerate(clist):
            lamb = c * lambda_scale
            error_fold = np.zeros(n_split)

            tscv = TimeSeriesSplit(n_splits=n_split)
            for fold, (train_index, test_index) in enumerate(tscv.split(remaining_indices)):
                # Adjust train/test indices to include initial train set
                adjusted_train_index = np.concatenate([np.arange(initial_train_size), remaining_indices[train_index]])
                adjusted_test_index = remaining_indices[test_index]

                Y_train, Y_test = Y_target[adjusted_train_index], Y_target[adjusted_test_index]
                X_train = X_lagged[adjusted_train_index]
                X_test = X_lagged[adjusted_test_index]
                
                # Define optimization problem
                A_est = cp.Variable((N, N * p))
                residual = Y_train - X_train @ A_est.T
                objective = cp.Minimize(
                    lamb * cp.normNuc(A_est) + cp.norm(residual, "fro")**2 / scale_factor
                )
                problem = cp.Problem(objective)
                problem.solve(solver=cp.SCS)

                # Compute test error
                A_est_value = A_est.value
                residual_test = Y_test - X_test @ A_est_value.T
                error_fold[fold] = np.mean(np.sqrt(np.sum(residual_test**2, axis=1)))

            c_error[n] = np.mean(error_fold)

        # Select the best lambda
        idx = np.argmin(c_error)
        best_lambda = clist[idx] * lambda_scale
    else:
        best_lambda = lambda_value

    # Final estimation with the best lambda
    A_est = cp.Variable((N, N * p))
    residual = Y_target - X_lagged @ A_est.T
    objective = cp.Minimize(
        best_lambda * cp.normNuc(A_est) + cp.norm(residual, "fro")**2 / scale_factor
    )
    problem = cp.Problem(objective)
    problem.solve(solver=cp.SCS)

    A_norm = cp.normNuc(A_est).value


    
    return A_est.value, best_lambda


def VAR_SNN(Y, p, lambda_value=None, clist=None, n_split=5):
    """
    Estimate VAR coefficients using dual nuclear norm regularization with time-series-specific cross-validation.
    
    Parameters:
    - Y (np.ndarray): The T x N time series dataset.
    - p (int): The lag order of the VAR model.
    - lambda_value (float, optional): The regularization parameter. If None, cross-validation is used.
    - clist (list, optional): List of scaling factors for lambda. Required if lambda_value is None.
    - n_split (int): Number of splits for time-series cross-validation.

    Returns:
    - A (np.ndarray): The estimated VAR coefficient matrix of shape (N, N*p).
    - best_lambda (float): The selected lambda value (if cross-validation is used).
    """
    T, N = Y.shape
    T_adjusted = T - p  # Adjusted time steps after considering lag

    # Create lagged matrix X_lagged
    X_lagged = get_X(Y,p)
    Y_target = Y[p:]

    # Standardize loss function by dividing by (2 * T_adjusted)
    scale_factor = 2 * T_adjusted

    # Default lambda scaling factor
    lambda_scale = np.sqrt(p * N / T)/2

    if lambda_value is None:
        if clist is None:
            clist = [i / 5 for i in range(1, 11)]

        c_error = np.zeros(len(clist))

        # Time-series cross-validation with at least half the data for training
        initial_train_size = T_adjusted // 2
        remaining_indices = np.arange(initial_train_size, T_adjusted)

        for n, c in enumerate(clist):
            lamb = c * lambda_scale
            error_fold = np.zeros(n_split)

            tscv = TimeSeriesSplit(n_splits=n_split)
            for fold, (train_index, test_index) in enumerate(tscv.split(remaining_indices)):
                # Adjust train/test indices to include initial train set
                adjusted_train_index = np.concatenate([np.arange(initial_train_size), remaining_indices[train_index]])
                adjusted_test_index = remaining_indices[test_index]

                Y_train, Y_test = Y_target[adjusted_train_index], Y_target[adjusted_test_index]
                X_train = X_lagged[adjusted_train_index]
                X_test = X_lagged[adjusted_test_index]

                # Define optimization problem
                A_est = cp.Variable((N, N * p))
                A_parts = [A_est[:, i * N:(i + 1) * N] for i in range(p)]  # Split A into A_1, ..., A_p

                # Compute nuclear norms
                col_concat = cp.hstack(A_parts)  # ||[A_1, ..., A_p]||_nuc
                row_concat = cp.hstack([part.T for part in A_parts])  # ||[A_1^T; ...; A_p^T]||_nuc

                penalty = lamb * (cp.normNuc(col_concat) + cp.normNuc(row_concat))
                residual = Y_train - X_train @ A_est.T
                objective = cp.Minimize(penalty + cp.norm(residual, "fro")**2 / scale_factor)

                problem = cp.Problem(objective)
                problem.solve(solver=cp.SCS)

                # Compute test error
                A_est_value = A_est.value
                residual_test = Y_test - X_test @ A_est_value.T
                error_fold[fold] = np.mean(np.sqrt(np.sum(residual_test**2, axis=1)))

            c_error[n] = np.mean(error_fold)

        # Select the best lambda
        idx = np.argmin(c_error)
        best_lambda = clist[idx] * lambda_scale
    else:
        best_lambda = lambda_value

    # Final estimation with the best lambda
    A_est = cp.Variable((N, N * p))
    A_parts = [A_est[:, i * N:(i + 1) * N] for i in range(p)]  # Split A into A_1, ..., A_p
    col_concat = cp.hstack(A_parts)
    row_concat = cp.hstack([part.T for part in A_parts])

    
    penalty = best_lambda * (cp.normNuc(col_concat) + cp.normNuc(row_concat))
    residual = Y_target - X_lagged @ A_est.T
    objective = cp.Minimize(penalty + cp.norm(residual, "fro")**2 / scale_factor)

    problem = cp.Problem(objective)
    problem.solve(solver=cp.SCS)


    return A_est.value, best_lambda

def trunc_NN(A,s):
    U, eigen, _ = svd(A)
    idx = np.argmin((eigen[1:] + s)/(eigen[:-1] + s))
    return idx+1, U[:,:idx+1]

def get_initial_space_NN(K, Ys, N, ps, weight):
    """
    Calculate the shared and private space eigenvectors of parameters space and return them.
    """
     
    Phi_tensors = {}
    Uk = {}
    Vk = {}
    proj_U_share = np.zeros((N, N))
    proj_V_share = np.zeros((N, N)) 
    Js = {}
    proj_AU_share = np.zeros((N, N))
    proj_AV_share = np.zeros((N, N)) 
    APhi_tensors = {}
    for k in range(1,K+1):
        Y = Ys[k]
        T, _ = Y.shape
        p = ps[k]
        
        Phis, best_lambda= VAR_NN(Y, p, lambda_value=None, clist=None, n_split=5)
        print(best_lambda)
        Phi_tensors[k] =  tensor_op.fold(Phis,(N,N,p),0)
        Phi_parts = [Phis[:, i * N:(i + 1) * N] for i in range(p)]  # Split A into A_1, ..., A_p
        s=np.sqrt(p * N*np.log(T)/(10*T))
        
        
        # Compute nuclear norms
        col_concat = np.hstack(Phi_parts)  # ||[A_1, ..., A_p]||_nuc
        row_concat = np.hstack([part.T for part in Phi_parts])  # ||[A_1^T; ...; A_p^T]||_nuc

       
        
        # _, Uk[k] = trunc_NN(col_concat,s)
        # _, Vk[k] = trunc_NN(row_concat,s)
        
        U, eigen, _ = svd(col_concat)
        idx = np.argmin((eigen[1:] + s)/(eigen[:-1] + s))
        Uk[k] = U[:,:3]
        
        V, eigen, _ = svd(row_concat)
        idx = np.argmin((eigen[1:] + s)/(eigen[:-1] + s))
        Vk[k] = V[:,:3]

        proj_Us = Uk[k] @ Uk[k].T
        proj_Vs = Vk[k] @ Vk[k].T
        proj_U_share += weight[k] * proj_Us
        proj_V_share += weight[k] * proj_Vs

        APhi_tensors[k] =  tensor_op.fold(Phis,(N,N,p),0)
        Phi_parts = [Phis[:, i * N:(i + 1) * N] for i in range(p)]  # Split A into A_1, ..., A_p
        s=np.sqrt(N*p*np.log(T)/(10*T))
        
        # Compute nuclear norms
        col_concat = np.hstack(Phi_parts)  # ||[A_1, ..., A_p]||_nuc
        row_concat = np.hstack([part.T for part in Phi_parts])  # ||[A_1^T; ...; A_p^T]||_nuc


        proj_Us = col_concat @ col_concat.T
        proj_Vs = row_concat @ row_concat.T
        proj_AU_share += weight[k] * proj_Us
        proj_AV_share += weight[k] * proj_Vs

    # Calculate leading eigenvectors for the shared space ###
    Ubar,Ueigsh,_= svd(proj_U_share)
    Vbar,Veigsh,_= svd(proj_V_share)
   
    
    AUbar,AUeigsh,_= svd(proj_AU_share)
    AVbar,AVeigsh,_= svd(proj_AV_share)
    
    
    cumulative_sum = np.cumsum(Ueigsh)
    total_sum = np.sum(Ueigsh)
    threshold = 0.5 * total_sum
    index = np.where(cumulative_sum >= threshold)[0][0] 

    s1 = index+1
    Ubar = Ubar[:,:s1]
    AUbar = AUbar[:,:s1]
    
    cumulative_sum = np.cumsum(Veigsh)
    total_sum = np.sum(Veigsh)
    threshold = 0.5 * total_sum
    index = np.where(cumulative_sum >= threshold)[0][0] 
    
    s2 = index+1
    Vbar = Vbar[:,:s2]
    AVbar = AVbar[:,:s2]

    
    D_tensors = {}

    for k in range(1,K+1):
        # Calculate private space projection matrices and their eigenvectors
        # _, U_privacys[k] = eigsh(proj_U_share_perp @ proj_Us[k] @ proj_U_share_perp, k=multi_ranks[k][0] - s1, which='LA')
        # _, V_privacys[k] = eigsh(proj_V_share_perp @ proj_Vs[k] @ proj_V_share_perp, k=multi_ranks[k][1] - s2, which='LA')

        # U_new = np.hstack((Ubar, U_privacys[k]))
        # V_new = np.hstack((Vbar, V_privacys[k]))
        
        # Calculate the new projection matrix D[k]
        
        D_tensor = np.einsum('mi,ijk->mjk', Ubar.T, Phi_tensors[k])
        D_tensors[k] = np.einsum('nj,mjk->mnk', Vbar.T, D_tensor)
       
        
        Phi_tensor = np.einsum('mi,ijk->mjk', Ubar, D_tensors[k])
        Phi_tensors[k] = np.einsum('nj,mjk->mnk', Vbar, Phi_tensor)
   
    resultTuple = namedtuple('resultTuple', ["Ubar", "Vbar",  "D_tensors", "Phi_tensors","Uk","Vk"])
    
    result1 = resultTuple(Ubar = Ubar, Vbar = Vbar,
                        #  U_privacys = U_privacys, 
                        #  V_privacys = V_privacys, Js = Js, 
                        Uk = Uk,
                        Vk = Vk,
                         D_tensors = D_tensors, 
                         Phi_tensors = Phi_tensors)
    
    AD_tensors = {}

    for k in range(1,K+1):
        # Calculate private space projection matrices and their eigenvectors
        # _, U_privacys[k] = eigsh(proj_U_share_perp @ proj_Us[k] @ proj_U_share_perp, k=multi_ranks[k][0] - s1, which='LA')
        # _, V_privacys[k] = eigsh(proj_V_share_perp @ proj_Vs[k] @ proj_V_share_perp, k=multi_ranks[k][1] - s2, which='LA')

        # U_new = np.hstack((Ubar, U_privacys[k]))
        # V_new = np.hstack((Vbar, V_privacys[k]))
        
        # Calculate the new projection matrix D[k]
        
        AD_tensor = np.einsum('mi,ijk->mjk', AUbar.T, APhi_tensors[k])
        AD_tensors[k] = np.einsum('nj,mjk->mnk', AVbar.T, AD_tensor)
      
        APhi_tensor = np.einsum('mi,ijk->mjk', AUbar, AD_tensors[k])
        APhi_tensors[k] = np.einsum('nj,mjk->mnk', AVbar, APhi_tensor)
  
    resultTuple = namedtuple('resultTuple', ["Ubar", "Vbar",  "D_tensors", "Phi_tensors"])
    
    result2 = resultTuple(Ubar = AUbar, Vbar = AVbar,
                        #  U_privacys = U_privacys, 
                        #  V_privacys = V_privacys, Js = Js, 
                         D_tensors = AD_tensors, 
                         Phi_tensors = APhi_tensors)
    return result1, result2

# import matplotlib.pyplot as plt
# import numpy as np

# fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# # Define colorbar limits
# vmin, vmax = -1, 1

# # Ubar projection
# im1 = axes[0, 0].imshow(PUbar, cmap='coolwarm', interpolation='nearest', vmin=vmin, vmax=vmax)
# axes[0, 0].set_title("Projection of Ubar")
# axes[0, 0].set_xlabel("Columns")
# axes[0, 0].set_ylabel("Rows")
# plt.colorbar(im1, ax=axes[0, 0])

# # Vbar projection
# im2 = axes[0, 1].imshow(PVbar, cmap='coolwarm', interpolation='nearest', vmin=vmin, vmax=vmax)
# axes[0, 1].set_title("Projection of Vbar")
# axes[0, 1].set_xlabel("Columns")
# axes[0, 1].set_ylabel("Rows")
# plt.colorbar(im2, ax=axes[0, 1])

# # AUbar projection
# im3 = axes[1, 0].imshow(PAUbar, cmap='coolwarm', interpolation='nearest', vmin=vmin, vmax=vmax)
# axes[1, 0].set_title("Projection of AUbar")
# axes[1, 0].set_xlabel("Columns")
# axes[1, 0].set_ylabel("Rows")
# plt.colorbar(im3, ax=axes[1, 0])

# # AVbar projection
# im4 = axes[1, 1].imshow(PAVbar, cmap='coolwarm', interpolation='nearest', vmin=vmin, vmax=vmax)
# axes[1, 1].set_title("Projection of AVbar")
# axes[1, 1].set_xlabel("Columns")
# axes[1, 1].set_ylabel("Rows")
# plt.colorbar(im4, ax=axes[1, 1])

# # Adjust layout and show the plot
# plt.tight_layout()
# plt.savefig('Projection_Matrix_Heatmaps_Symmetric_Colorbar.png')
# plt.show()