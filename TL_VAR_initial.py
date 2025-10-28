import numpy as np

from scipy.sparse.linalg import eigsh
from collections import namedtuple
from tensorly.decomposition import tucker

from basic_function import *
from tensorOp import tensor_op
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

def RR_VAR(Y, p, X=None, r=None, method='rr'):
    """
    Return reduced rank VAR parameters with dimension: N*(Np).
    """
    method = method.lower()
    method_list = ['full', 'rr']
    if method not in method_list:
        raise ValueError(f"Method {method} is not in the given method list: {method_list}")
    if r is None and method == 'rr':
        raise ValueError('Please provide a rank r when using the reduced rank estimation method.')
    
    if X is None:
        X = get_X(Y, p)

    CovXX = X.T @ X
    CovXY = X.T @ Y[p:]
    CovXX_inv = np.linalg.inv(CovXX)
    
    if method == 'full':
        Phi_AR = CovXY.T @ CovXX_inv
    elif method == 'rr':
        pre_SVD = CovXY.T @ CovXX_inv @ CovXY
        _, A = eigsh(pre_SVD, k=r, which='LA')
        B = A.T @ CovXY.T @ CovXX_inv
        Phi_AR = A @ B
    
    return Phi_AR


def U2_update(Y, p, r2, U1, U3, core_1):
    T, N = Y.shape
    Xy = 0
    XX = 0
    for t in range(T-p):
        y = Y[t+p]
        X = Y[t:t+p][::-1].T
        X = U1 @ core_1 @ np.kron(U3.T @ X.T, np.eye(r2))
        Xy += X.T @ y
        XX += X.T @ X
    vecU2T = np.linalg.inv(XX) @ Xy
    U2 = vecU2T.reshape((N, r2), order = 'C')
    return U2

def derivative_U2(Y, p, r2, U1, U2, U3, core_1):
    T, N = Y.shape
    vecU2T =Y.ravel('C')
    de = 0
    for t in range(T-p):
        y = Y[t+p]
        X = Y[t:t+p][::-1].T
        X = U1 @ core_1 @ np.kron(U3.T @ X.T, np.eye(r2))
        e = y-X @ vecU2T
        de += X.T @ e/T
    de = vecU2T.reshape((N, r2), order = 'C')
    return U2


def U3_update(Y, p, r3, U1, U2, core_1):
    T, N = Y.shape
    Xy = 0
    XX = 0
    for t in range(T-p):
        y = Y[t+p]
        X = Y[t:t+p][::-1].T
        X = U1 @ core_1 @ np.kron(np.eye(r3), U2.T @ X)
        Xy += X.T @ y
        XX += X.T @ X
    vecU3 = np.linalg.inv(XX) @ Xy
    U3 = vecU3.reshape((p, r3), order = 'F')
    return U3

def derivative_U2(Y, p, r3, U1, U2, U3, core_1):
    T, N = Y.shape
    vecU3 = U3.ravel('F')
    de = 0
    for t in range(T-p):
        y = Y[t+p]
        X = Y[t:t+p][::-1].T
        X = U1 @ core_1 @ np.kron(np.eye(r3), U2.T @ X)
        e = y-X @ vecU3
        de += X.T @ e/T
    U3 = vecU3.reshape((p, r3), order = 'F')
    return U3

def core_1_update(Y, p, r1, r2, r3, U1, U2, U3):
    T, N = Y.shape
    Xy = 0
    XX = 0
    for t in range(T-p):
        y = Y[t+p]
        x = Y[t:t+p][::-1].ravel('C')
        X = np.kron(x @ np.kron(U3, U2), U1)
        Xy += X.T @ y
        XX += X.T @ X
    veccore_1 = np.linalg.inv(XX) @ Xy
    core_1 = veccore_1.reshape((r1, r2*r3), order = 'F')
    return core_1

# initial_Phi_tensor = Phi_true
# Tucker_rank = (3,3,2)
# Y = Ys[k+1]
def Tucker_VAR(initial_Phi_tensor, Tucker_rank, Y, p, iter_max = 50, tol = 1e-4):
    # T, N = Y.shape
    # initial_Phi_tensor = tensor_op.fold(initial_Phi_AR, (N, N, p), 0)
    
    core, [U1, U2, U3] = tucker(initial_Phi_tensor, rank=Tucker_rank)
    core_1 = tensor_op.unfold(core, 0).numpy()
    r1, r2, r3= Tucker_rank
    VAR_tensor = initial_Phi_tensor
    iter_num = 0
    for _ in range(iter_max):
        iter_num += 1
        
        X = get_X(Y, p)
        
        X_new = (core_1 @ np.kron(U3.T, U2.T) @ X.T).T
        
        U1_new = RR_VAR(Y, p, X = X_new, r = None, method = 'Full')
        U1_new = U1_new/ np.linalg.norm(U1_new, 'fro')
        U2_new = U2_update(Y, p, r2, U1_new, U3, core_1)
        U2_new = U2_new/ np.linalg.norm(U2_new, 'fro')
        U3_new = U3_update(Y, p, r3, U1_new, U2_new, core_1)
        U3_new = U3_new/ np.linalg.norm(U3_new, 'fro')
        core_1_new = core_1_update(Y, p, r1, r2, r3, U1_new, U2_new, U3_new)
        core_tensor = tensor_op.fold(core_1, (r1, r2, r3), 0)
        
        VAR_tensor_new = np.einsum('mi,ijk->mjk', U1_new, core_tensor)
        VAR_tensor_new = np.einsum('nj,mjk->mnk', U2_new, VAR_tensor_new)
        VAR_tensor_new = np.einsum('ok,mnk->mno', U3_new, VAR_tensor_new)
       
        VAR_tensor_diff = tensor_op.unfold(VAR_tensor - VAR_tensor_new,0).numpy()
        param_diff_sum = np.linalg.norm(VAR_tensor_diff, ord = 2)
        # print(param_diff_sum)
        U1, U2, U3, core_1 = U1_new, U2_new, U3_new, core_1_new
        VAR_tensor = VAR_tensor_new
        # print(param_diff_sum)
        if param_diff_sum < tol:
            break
    core = tensor_op.fold(core_1, (r1, r2, r3), 0)
    VAR_tensor = np.einsum('mi,ijk->mjk', U1, core)
    VAR_tensor = np.einsum('nj,mjk->mnk', U2, VAR_tensor)
    VAR_tensor = np.einsum('ok,mnk->mno', U3, VAR_tensor)
    core, [U1, U2, U3] = tucker(VAR_tensor, rank=Tucker_rank)
    # Phi = tensor_op.unfold(VAR_tensor, 0).numpy()
    resultTuple = namedtuple('resultTuple', ['Phi_tensor','core', 'U1','U2','U3', 'iter_num'])
    result = resultTuple(Phi_tensor = VAR_tensor, core =core, U1 =U1, U2 = U2, U3 = U3, iter_num = iter_num)
    return result


## single task initial value

def get_initial_single_value(K, Ys, N, p, multi_ranks, method='rr',TF = True):
    """
    Calculate the shared and private space eigenvectors of parameters space and return them.
    """
     
    Phi_tensors = {}
    Us = {}
    Vs = {}
    Ds = {}
    Ls = {}
    if TF:
        K = K+1 # 0 is target
    for k in range(K):
        Y = Ys[k]

        if p==1:
            r = multi_ranks[k]
        else:
            r = np.min(multi_ranks[k][:2])
        # note that reduced rank r should be chosen or be given
        Phi_tensors[k] = tensor_op.fold(RR_VAR(Y, p, r=r),(N,N,p),0)
        if method == 'rr' or p==1:
            # Phi_mode1 = tensor_op.unfold(Phi_tensors[k], 0).numpy()
            # Phi_mode2 = tensor_op.unfold(Phi_tensors[k], 1).numpy()
            # Us[k], _, _ = svds(Phi_mode1, k=r)
            # Vs[k], _, _ = svds(Phi_mode2, k=r)
            # Js[k] = np.ones((1,1))
            # Ds[k] = np.einsum('mi,ijk->mjk', Us[k].T, Phi_tensors[k])
            # Ds[k] = np.einsum('nj,mjk->mnk', Vs[k].T, Ds[k])
            Ds[k], [Us[k], Vs[k], Ls[k]] = tucker(Phi_tensors[k], rank=(r,r,p))
        else:
            # note that multi-rank r should be chosen or be given
            core, [U1, U2, U3] = tucker(Phi_tensors[k] , rank=Tucker_rank)
            core_1 = tensor_op.unfold(core, 0).numpy()
            core_2 = tensor_op.unfold(core, 1).numpy()
            core_3 = tensor_op.unfold(core, 2).numpy()
            T, N = Y.shape
            s = np.sqrt(N*p*np.log(T)/(10*T))
            r1,_ = trunc_NN(core_1,s)
            r2,_ = trunc_NN(core_2,s)
            r3,_ = trunc_NN(core_3,s)
            Tucker_rank = (r1, r2, r3)
                
            initial_Tucker = Tucker_VAR(Phi_tensors[k], multi_ranks, Y, p, iter_max = 500, tol = 1e-4)
            Phi_tensors[k] = initial_Tucker.Phi_tensor
            Us[k] = initial_Tucker.U1
            Vs[k] = initial_Tucker.U2
            Ls[k] = initial_Tucker.U3
            Ds[k] = np.einsum('mi,ijk->mjk', Us[k].T, Phi_tensors[k])
            Ds[k] = np.einsum('nj,mjk->mnk', Vs[k].T, Ds[k])
            Ds[k] = np.einsum('ok,mnk->mno', Ls[k].T, Ds[k])
            # Ds[k], [Us[k], Vs[k], Js[k]] = tucker(Phi_tensors[k], rank=(r,r,p))
    
    resultTuple = namedtuple('resultTuple', ["Us", "Vs", "Ls", "Phi_tensors"])

    result = resultTuple(Us= Us, Vs = Vs, Ls = Ls, 
                         Ds = Ds, Phi_tensors = Phi_tensors)
    return result

## reduced multi-rank VAR estimation

def get_initial_space(K, Ys, N, p, multi_ranks, s1, s2,s3, weight, method='tucker'):
    """
    Calculate the shared and private space eigenvectors of parameters space and return them.
    """
    Phi_tensors = {}
    Us = {}
    Vs = {}
    Ls = {}
    proj_Us = {}
    proj_Vs = {} 
    proj_Ls = {}   
    proj_U_share = np.zeros((N, N))
    proj_V_share = np.zeros((N, N)) 
    proj_L_share = 0
    for k in range(1,K+1):
        Y = Ys[k]

        
        if p==1:
            r = multi_ranks[k][0]
            # note that reduced rank r should be chosen or be given
            Phi_tensors[k] = tensor_op.fold(RR_VAR(Y, p, r=r),(N,N,p),0)
            D_tensor, [U, V, L] = tucker(Phi_tensors[k], rank=(r,r,p))
            
            # Phi_mode1 = tensor_op.unfold(Phi_tensors[k], 0).numpy()
            # Phi_mode2 = tensor_op.unfold(Phi_tensors[k], 1).numpy()
            # U, _, _ = svds(Phi_mode1, k=r)
            # V, _, _ = svds(Phi_mode2, k=r)
            # Js[k] = np.ones((1,1))
        elif method == 'rr':
            r = np.min(multi_ranks[k][:2])
            Phi_tensors[k] = tensor_op.fold(RR_VAR(Y, p, r=r),(N,N,p),0)
            D_tensor, [U, V, L] = tucker(Phi_tensors[k], rank=(r,r,multi_ranks[k][2]))
            
            # Phi_mode1 = tensor_op.unfold(Phi_tensors[k], 0).numpy()
            # Phi_mode2 = tensor_op.unfold(Phi_tensors[k], 1).numpy()
            # U, _, _ = svds(Phi_mode1, k=r)
            # V, _, _ = svds(Phi_mode2, k=r)
            # Js[k] = np.eye(p)
        else:
            r = np.min(multi_ranks[k][:2])
            Phi_tensors[k] = tensor_op.fold(RR_VAR(Y, p, r=r),(N,N,p),0)
            core, [U1, U2, U3] = tucker(Phi_tensors[k] , rank=multi_ranks[k])
            core_1 = tensor_op.unfold(core, 0).numpy()
            core_2 = tensor_op.unfold(core, 1).numpy()
            core_3 = tensor_op.unfold(core, 2).numpy()
            T, N = Y.shape
            s = np.sqrt(N*p*np.log(T)/(10*T))
            r1,_ = trunc_NN(core_1,s)
            r2,_ = trunc_NN(core_2,s)
            r3,_ = trunc_NN(core_3,s)
            # r3 = min(r3, 2)
            Tucker_rank = (r1, r2, r3)
            # note that multi-rank r should be chosen or be given
            initial_Tucker = Tucker_VAR(Phi_tensors[k], Tucker_rank, Y, p, iter_max = 500, tol = 1e-4)
            Phi_tensors[k] = initial_Tucker.Phi_tensor
            D_tensor, [U, V, L] = tucker(Phi_tensors[k], rank=Tucker_rank)
            # U = initial_Tucker.U1
            # V = initial_Tucker.U2
            # Js[k] = initial_Tucker.U3
        Us[k] = U
        Vs[k] = V
        Ls[k] = L
        proj_Us[k] = U @ U.T
        proj_Vs[k] = V @ V.T
        proj_Ls[k] = L @ L.T
        proj_U_share += weight[k] * proj_Us[k]
        proj_V_share += weight[k] * proj_Vs[k]
        proj_L_share += weight[k] * proj_Ls[k]
    # Calculate leading eigenvectors for the shared space
    eigs1, U = eigsh(proj_U_share,k=20)
    eigs2, V = eigsh(proj_V_share,k=20)
    eigs3, L = eigsh(proj_L_share)
    if s1 == 0:
        s1 = 6- np.argmax(eigs1[-6+1:]/eigs1[-6:-1])-1
        exp_1 = np.sum(eigs1[-3:])/np.sum(eigs1)

        s2 = 6- np.argmax(eigs2[-6+1:]/eigs2[-6:-1])-1
        exp_2 = np.sum(eigs2[-5:])/np.sum(eigs2)
        
        s3 = 4- np.argmax(eigs3[1:]/eigs3[:-1])-1
        exp_3 = np.sum(eigs3[-2:])/np.sum(eigs3)
    
    # import numpy as np
    # import matplotlib.pyplot as plt

    # # 假设 eigs1 是从小到大排序的特征值
    # eigs1 = np.array(eigs1)
    # eigs_sorted = eigs1[::-1]  # sort descending

    # # Explained variance ratio
    # explained_ratio = eigs_sorted / np.sum(eigs_sorted)

    # # Cumulative explained variance
    # cumulative_explained = np.cumsum(explained_ratio)

    # # Plot
    # plt.figure(figsize=(8, 5))
    # plt.plot(np.arange(1, len(eigs1) + 1), cumulative_explained, marker='o')
    # plt.xlabel('Number of Principal Components')
    # plt.ylabel('Cumulative Explained Variance Ratio')
    # plt.title('Cumulative Explained Variance Curve')
    # plt.grid(True)
    # plt.axhline(0.8, color='r', linestyle='--', label='80% Threshold')
    # plt.legend()

    # # Save as PDF
    # plt.tight_layout()
    # plt.savefig("explained_variance_curve_U.jpg")
    
    # # 假设 eigs1 是从小到大排序的特征值
    # eigs2 = np.array(eigs2)
    # eigs_sorted = eigs2[::-1]  # sort descending

    # # Explained variance ratio
    # explained_ratio = eigs_sorted / np.sum(eigs_sorted)

    # # Cumulative explained variance
    # cumulative_explained = np.cumsum(explained_ratio)

    # # Plot
    # plt.figure(figsize=(8, 5))
    # plt.plot(np.arange(1, len(eigs2) + 1), cumulative_explained, marker='o')
    # plt.xlabel('Number of Principal Components')
    # plt.ylabel('Cumulative Explained Variance Ratio')
    # plt.title('Cumulative Explained Variance Curve')
    # plt.grid(True)
    # plt.axhline(0.8, color='r', linestyle='--', label='80% Threshold')
    # plt.legend()

    # # Save as PDF
    # plt.tight_layout()
    # plt.savefig("explained_variance_curve_V.jpg")


    Ubar = U[:,-s1:]
    Vbar = V[:,-s2:]
    Lbar = L[:,-s3:]

    # for k in range(1,K+1):
    #     # print(Vs[k].shape)
    #     # a1,b1,c1 = svd((np.eye(N) - Ubar@ Ubar.T) @  Us[k])
    #     a1,b1,c1 = svd((np.eye(N) - Vbar@ Vbar.T) @  Vs[k])
    #     # a1,b1,c1 = svd((np.eye(p) - Lbar@ Lbar.T) @  Ls[k])
    #     print( b1)
   
    # for k in range(1,K+1):
    #     # print(Vs[k].shape)
    #     # a1,b1,c1 = svd((np.eye(N) -  PMTL_result1['Ubar']@  PMTL_result1['Ubar'].T) @  Us[k])
    #     a1,b1,c1 = svd((np.eye(N) -  PMTL_result1['Vbar']@  PMTL_result1['Vbar'].T) @  Vs[k])
    #     # a1,b1,c1 = svd((np.eye(p) - Lbar@ Lbar.T) @  Ls[k])
    #     print( b1)
    # proj_U_share_perp = np.eye(N) - Ubar @ Ubar.T
    # proj_V_share_perp = np.eye(N) - Vbar @ Vbar.T
 
    # U_privacys = {}
    # V_privacys = {}
    D_tensors = {}

    for k in range(1,K+1):
        # Calculate private space projection matrices and their eigenvectors
        # _, U_privacys[k] = eigsh(proj_U_share_perp @ proj_Us[k] @ proj_U_share_perp, k=multi_ranks[k][0] - s1, which='LA')
        # _, V_privacys[k] = eigsh(proj_V_share_perp @ proj_Vs[k] @ proj_V_share_perp, k=multi_ranks[k][1] - s2, which='LA')

        # U_new = np.hstack((Ubar, U_privacys[k]))
        # V_new = np.hstack((Vbar, V_privacys[k]))
        
        # Calculate the new projection matrix D[k]
        D_tensor = np.einsum('mi,ijk->mjk', Ubar.T, Phi_tensors[k])
        D_tensor = np.einsum('nj,mjk->mnk', Vbar.T, D_tensor)
        D_tensors[k] = np.einsum('ok,mnk->mno', Lbar.T, D_tensor)
        
        Phi_tensor = np.einsum('mi,ijk->mjk', Ubar, D_tensors[k])
        Phi_tensor = np.einsum('nj,mjk->mnk', Vbar, Phi_tensor)
        Phi_tensors[k] = np.einsum('ok,mnk->mno', Lbar, Phi_tensor)
        
    resultTuple = namedtuple('resultTuple', ["Ubar", "Vbar","Lbar",
                                             "Uk","Vk", "Lk", 
                                             "proj_Uk","proj_Vk", "proj_Lk", 
                                             "D_tensors", "Phi_tensors"])
    
    result = resultTuple(Ubar = Ubar, Vbar = Vbar, Lbar = Lbar,
                        Uk = Us,
                        Vk = Vs, Lk = Ls,
                        proj_Uk = proj_Us,
                        proj_Vk = proj_Vs, proj_Lk = proj_Ls,
                         D_tensors = D_tensors, 
                         Phi_tensors = Phi_tensors)
    return result

    # return Ubar, Vbar, U_privacys, V_privacys, Js, D_tensors, Phi_tensors
