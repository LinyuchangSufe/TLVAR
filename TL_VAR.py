import numpy as np
import copy
from basic_function import *
from tensorOp import tensor_op
from TL_VAR_initial import *
from sklearn.model_selection import TimeSeriesSplit
from joblib import Parallel, delayed
# def loss_single_var(Phi, R, Y, X, p, lam):
#     # Phi = tensor_op.unfold(Phi_tensor, 0).numpy()
#     T, _ = Y.shape

#     loss_k = 0.5 / T * np.linalg.norm(Y[p:].T - Phi @ X.T, 'fro') ** 2 + lam * np.linalg.norm(R,'fro')
#     return loss_k

def loss_single(x0_single, Y, X, p, a, b,lam):
    # Phi = tensor_op.unfold(Phi_tensor, 0).numpy()
    Phi_tensor = x0_single['Phi_tensor']
    Phi = tensor_op.unfold(Phi_tensor, 0).numpy()
    Ubar = x0_single['Ubar']
    Vbar = x0_single['Vbar']
    Lbar = x0_single['Lbar']
    R_tensor = x0_single['R_tensor']
    
    s1 = Ubar.shape[1]
    s2 = Vbar.shape[1]
    s3 = Lbar.shape[1]
    T, _ = Y.shape

    loss_k = 0.5 / (T-p) * np.linalg.norm(Y[p:].T - Phi @ X.T, 'fro') ** 2
    loss_k += a / 4 * (np.linalg.norm(Ubar.T @ Ubar - b ** 2 * np.eye(s1)) ** 2
                       + np.linalg.norm(Vbar.T @ Vbar - b ** 2 * np.eye(s2)) ** 2
                       + np.linalg.norm(Lbar.T @ Lbar - b ** 2 * np.eye(s3)) ** 2)
    loss_k += lam/np.sqrt(T-p) * np.linalg.norm(R_tensor)

    return loss_k

def Loss_all(x0, Ys, Xs, K, p, weight, a, b, lam):
    Loss = 0
    for k in range(1,K+1):
        x0_single = {
            'Ubar': x0['Ubar'],
            'Vbar': x0['Vbar'],
            'Lbar': x0['Lbar'],
            'R_tensor': x0['R_tensors'][k],
            'Phi_tensor': x0['Phi_tensors'][k]
            }
        Y = Ys[k]
        X = Xs[k]
        
        T, _ = Y.shape
        # X = get_X(Y, p)
        Loss += weight[k]*loss_single(x0_single, Y, X, p, a, b,lam)
       
    # Loss = Loss + a/4*(np.linalg.norm(Ubar.T@Ubar - b**2*np.eye(s1))**2
    #                         + np.linalg.norm(Vbar.T@ Vbar - b**2*np.eye(s2))**2)
    return Loss

def get_dL_dPhi_tensor(Phi, Y, X):
    '''
    Y' = Phi_tensor_(1) X' + E'
    return N*N*p tensor
    '''
    _, N = Y.shape
    _, Np = Phi.shape
    p = Np//N
    d_Phi = -(Y[p:].T - Phi @ X.T )@ X
    return tensor_op.fold(d_Phi, (N,N,p), 0)


def gradient_single(x0_single, Y, X, p, a, b):
    
    Ubar = x0_single['Ubar']
    Vbar = x0_single['Vbar']
    Lbar = x0_single['Lbar']
    # Js = x0['Js']
    D_tensor = x0_single['D_tensor']
    Phi_tensor = x0_single['Phi_tensor']
    
    Phi = tensor_op.unfold(Phi_tensor, 0).numpy()
    D_mode1 = tensor_op.unfold(D_tensor, 0).numpy()
    D_mode2 = tensor_op.unfold(D_tensor, 1).numpy()
    D_mode3 = tensor_op.unfold(D_tensor, 2).numpy()
    # Y 的维度
    T, _ = Y.shape

    # 计算 dL_dPhi_tensor
    dL_dPhi_tensor = get_dL_dPhi_tensor(Phi, Y, X)
    dL_dPhi_mode1 = tensor_op.unfold(dL_dPhi_tensor, 0).numpy()
    dL_dPhi_mode2 = tensor_op.unfold(dL_dPhi_tensor, 1).numpy()
    dL_dPhi_mode3 = tensor_op.unfold(dL_dPhi_tensor, 2).numpy()

    # 计算 dL_dUbar
    s1 = Ubar.shape[1]
    dL_dUbar_k = 1/ (T-p) * dL_dPhi_mode1 @ np.kron(Lbar,Vbar) @ D_mode1.T + \
                 a * (Ubar @ (Ubar.T @ Ubar - b ** 2 * np.eye(s1)))

    # 计算 dL_dVbar
    s2 = Vbar.shape[1]
    dL_dVbar_k = 1 / (T-p) * dL_dPhi_mode2 @ np.kron(Lbar,Ubar) @ D_mode2.T + \
                 a * (Vbar @ (Vbar.T @ Vbar - b ** 2 * np.eye(s2)))

    # 计算 dL_dLbar
    s3 = Lbar.shape[1]
    dL_dLbar_k = 1 / (T-p) * dL_dPhi_mode3 @ np.kron(Vbar,Ubar) @ D_mode3.T + \
                 a * (Lbar @ (Lbar.T @ Lbar - b ** 2 * np.eye(s3)))
    
    # 计算 dL_dD_tensor
    dL_dD_tensor = np.einsum('mi,ijk->mjk', Ubar.T, dL_dPhi_tensor)
    dL_dD_tensor = np.einsum('nj,mjk->mnk', Vbar.T, dL_dD_tensor)
    dL_dD_tensor_k = 1 / (T-p) * np.einsum('ok,mnk->mno', Lbar.T, dL_dD_tensor)
    gradient_single_result = {
        'dL_dUbar': dL_dUbar_k,
        'dL_dVbar': dL_dVbar_k,
        'dL_dLbar': dL_dLbar_k,
        'dL_dD_tensor': dL_dD_tensor_k
    }
    return gradient_single_result

def gradient_cal(x0, Ys, Xs, p, K, weight, a, b):

    dL_dUbar = 0
    dL_dVbar = 0
    dL_dLbar = 0
    dL_dD_tensors = {}

    for k in range(1, K + 1):
        # Phi_tensor = Phi_tensors[k]
        # D_tensor = D_tensors[k]
        Y = Ys[k]
        X = Xs[k]

        x0_single = {
            'Ubar': x0['Ubar'],
            'Vbar': x0['Vbar'],
            'Lbar': x0['Lbar'],
            'D_tensor':x0['D_tensors'][k],
            'Phi_tensor': x0['Phi_tensors'][k]
            }
        gradient_single_result = gradient_single(
            x0_single, Y, X, p, a, b
        )

        # 累加梯度
        dL_dUbar += weight[k]*gradient_single_result['dL_dUbar']
        dL_dVbar += weight[k]*gradient_single_result['dL_dVbar']
        dL_dLbar += weight[k]*gradient_single_result['dL_dLbar']
        dL_dD_tensors[k] = gradient_single_result['dL_dD_tensor']

    # 返回整体梯度
    gradient = {
        'dL_dUbar': dL_dUbar,
        'dL_dVbar': dL_dVbar,
        'dL_dLbar': dL_dLbar,
        'dL_dD_tensors': dL_dD_tensors
    }
    return gradient


 
def update_parameter_single(x0, lr, gradient):
    new_x0 = {
        'Ubar': x0['Ubar'] - lr * gradient['dL_dUbar'],
        'Vbar': x0['Vbar'] - lr * gradient['dL_dVbar'],
        'Lbar': x0['Lbar'] - lr * gradient['dL_dLbar'],
        'D_tensor': x0['D_tensor'] - lr * gradient['dL_dD_tensor'],
        'R_tensor': x0['R_tensor']
    }
    
    S_tensor = np.einsum('mi,ijk->mjk', new_x0['Ubar'], 
                            new_x0['D_tensor'])
    S_tensor = np.einsum('nj,mjk->mnk', new_x0['Vbar'],
                            S_tensor)
    new_x0['S_tensor'] = np.einsum('ok,mnk->mno', new_x0['Lbar'],
                            S_tensor)
    new_x0['Phi_tensor'] =  new_x0['S_tensor'] + new_x0['R_tensor']
    return new_x0

def update_parameters(x0, lr, gradient):
    new_x0 = {
        'Ubar': x0['Ubar'] - lr * gradient['dL_dUbar'],
        'Vbar': x0['Vbar'] - lr * gradient['dL_dVbar'],
        # 'U_privacys': {key: value - lr * gradient['dL_dU_privacys'][key] for key, value in x0['U_privacys'].items()},
        # 'V_privacys': {key: value - lr * gradient['dL_dV_privacys'][key] for key, value in x0['V_privacys'].items()},
        'Lbar': x0['Lbar'] - lr * gradient['dL_dLbar'],
        'D_tensors': {key: value - lr * gradient['dL_dD_tensors'][key] for key, value in x0['D_tensors'].items()},
        'R_tensors': {key: value for key, value in x0['R_tensors'].items()}
    }
    
    # new_x0 = {
    #     'U_share': x0['U_share'] - lr * gradient['dL_dU_share'],
    #     'V_share': x0['V_share'] - lr * gradient['dL_dV_share'],
    #     'U_privacys': {key: value - lr * gradient['dL_dU_privacys'][key] for key, value in x0['U_privacys'].items()},
    #     'V_privacys': {key: value - lr * gradient['dL_dV_privacys'][key] for key, value in x0['V_privacys'].items()},
    #     'Js': {key: value - lr * gradient['dL_dJs'][key] for key, value in x0['Js'].items()},
    #     'D_tensors': {key: value - lr * gradient['dL_dD_tensors'][key] for key, value in x0['D_tensors'].items()}
    # }
    new_x0['S_tensors'] = {}
    new_x0['Phi_tensors'] = {}
    for k in x0['S_tensors'].keys():
        S_tensors = np.einsum('mi,ijk->mjk', new_x0['Ubar'], 
                                new_x0['D_tensors'][k])
        S_tensors = np.einsum('nj,mjk->mnk', new_x0['Vbar'],
                                S_tensors)
        new_x0['S_tensors'][k] = np.einsum('ok,mnk->mno', new_x0['Lbar'],
                                S_tensors)
        new_x0['Phi_tensors'][k] = new_x0['S_tensors'][k]+ new_x0['R_tensors'][k]
        # new_x0['Phi_tensors'][k] = np.einsum('ok,mnk->mno', new_x0['Js'][k], Phi_tensors)
    return new_x0


def TL_VAR(ini_x0, Ys, p, K, weight,a,b, lrs, iter_max = 50, tol = 1e-4):
    # U_share, V_share, U_privacys, V_privacys, Js, D_tensors, Phi_tensors = initial_params
    # x0
    x0 = {
    'Ubar': b*ini_x0.Ubar,
    'Vbar': b*ini_x0.Vbar,
    'Lbar': b*ini_x0.Lbar,
    'D_tensors': {key: value/(b**2) for key, value in ini_x0.D_tensors.items()},
    'R_tensors':{key: np.zeros_like(value) for key, value in ini_x0.Phi_tensors.items()},
    'S_tensors':{key: value for key, value in ini_x0.Phi_tensors.items()},
    'Phi_tensors': {key: value for key, value in ini_x0.Phi_tensors.items()}
    }
    Xs = {k: get_X(Ys[k], p) for k in range(1,K+1)}
    
    # gradient descent
    Loss_all_old = Loss_all(x0, Ys, Xs, K, p, weight, a, b, 0)
    for _ in range(iter_max):
        # gradient
        gradient = gradient_cal(x0, Ys, Xs, p, K, weight, a,b)
        
        ## try and choose best lr
        best_lr = 0
        best_loss = Loss_all(x0, Ys, Xs, K, p, weight, a, b, 0)
        best_x0 = copy.deepcopy(x0)
        for lr in lrs:
            new_x0 = update_parameters(x0, lr, gradient)
            new_loss = Loss_all(new_x0, Ys, Xs, K, p, weight, a, b, 0)
        
            if new_loss < best_loss:
                best_loss = new_loss
                best_lr = lr
                best_x0 = new_x0
        
        x0 = best_x0
        Loss_all_new = best_loss
        # print(_,best_lr, (abs(Loss_all_old - Loss_all_new) / abs(Loss_all_old)*1000).round(3))
        if abs(Loss_all_old - Loss_all_new) / abs(Loss_all_old) < tol:
            # print("Converged")
            break
        
        Loss_all_old = Loss_all_new
        
    return x0


def proximal_operator_F(R_tensor_k, lambda_k, lr, gradient_k):
    update = R_tensor_k - lr * gradient_k
    norm_update = np.linalg.norm(update)
    scaling_factor = 1- (lr * lambda_k) / norm_update 
    if scaling_factor <0:
        scaling_factor =0
    R_tensor_k_next = scaling_factor * update
    return R_tensor_k_next

# def proximal_operator_nuclear(R_tensor_k, lambda_k, lr, gradient_k):
#     # Compute the update step
#     update = R_tensor_k - lr * gradient_k

#     # Perform Singular Value Decomposition (SVD)
#     U, S, Vt = np.linalg.svd(tensor_op.unfold(update,0).numpy(), full_matrices=False)

#     # Apply soft thresholding to the singular values
#     S_thresholded = np.maximum(S - lambda_k * lr, 0)

#     # Reconstruct the matrix from the thresholded singular values
#     R_tensor_k_next = tensor_op.fold(U @ np.diag(S_thresholded) @ Vt,R_tensor_k.shape, 0)

#     return R_tensor_k_next

# def proximal_operator_sparse(R_tensor_k, lambda_k, lr, gradient_k):
#     # Compute the update step
#     update = R_tensor_k - lr * gradient_k
    
#     # Apply element-wise soft thresholding
#     # Element-wise thresholding: apply lambda_k*lr to each element
#     R_tensor_k_next = np.where(
#         np.abs(update) > lambda_k * lr,
#         update - lambda_k * lr * np.sign(update),
#         0
#     )
    
#     return R_tensor_k_next

def sparse_factor(U, trunc):
    U[np.sum(U**2,1) < trunc, :] = 0
    # column_norms = np.linalg.norm(U, axis=0)
    # column_norms[column_norms == 0] = 1  # 防止归一化时出现除以零
    # U_trunc = U / column_norms
    return U
# result1 = PTL_VAR(ini_x0, Ys, ps, K, weight,a,b, c, lrs, iter_max = 50, tol = 1e-4)
# result2 = PTL_VAR(ini_x0, Ys, ps, K, weight,a,b, c, lrs, iter_max = 50, tol = 1e-4, trunc = 0.1)
# result2['Ubar']
# ini_x0 = ini_x01.Phi_tensors[1].shape
# ini_x01.Ubar

def PTL_VAR(ini_x0, Ys, p, K, weight,a,b, c, lrs, iter_max = 500, tol = 1e-4, trunc = 0):
    # U_share, V_share, U_privacys, V_privacys, Js, D_tensors, Phi_tensors = initial_params
    # x0
    x0 = {
    'Ubar': b*ini_x0.Ubar,
    'Vbar': b*ini_x0.Vbar,
    'Lbar': b*ini_x0.Lbar,
    'D_tensors': {key: value/(b**2) for key, value in ini_x0.D_tensors.items()},
    'R_tensors':{key: np.zeros_like(value) for key, value in ini_x0.Phi_tensors.items()},
    'S_tensors':{key: value for key, value in ini_x0.Phi_tensors.items()},
    'Phi_tensors': {key: value for key, value in ini_x0.Phi_tensors.items()}
    }
    N = Ys[1].shape[1]
    Xs = {k: get_X(Ys[k], p) for k in range(1,K+1)}
    s1, s2, s3 = x0['D_tensors'][1].shape
    lam = c * np.sqrt(N*N*p+N*np.log(N*(K)))
    Loss_all_old = Loss_all(x0, Ys, Xs, K, p, weight, 0, 0,lam)
    for _ in range(iter_max):
        
        for k in range(K):
            
            Y_k = Ys[k+1]
            X_k = Xs[k+1]
            
            T_k, N = Y_k.shape
            Lipsz= 1/(T_k-p) * np.linalg.norm(X_k, ord=2)**2
            lambda_k = lam/np.sqrt(T_k-p)
            Phi_k = tensor_op.unfold(x0['Phi_tensors'][k+1], 0).numpy()
            R_tensor_k = x0['R_tensors'][k+1]
            gradient_k =  1/(T_k-p) * get_dL_dPhi_tensor(Phi_k, Y_k, X_k)
            
            best_lr = 0
            best_R_tensor_k = x0['R_tensors'][k+1]
            x0_single = {'Ubar': x0['Ubar'],
                         'Vbar': x0['Vbar'],
                         'Lbar': x0['Lbar'],
                         'S_tensor': x0['S_tensors'][k+1],
                        'Phi_tensor': x0['Phi_tensors'][k+1],
                        'R_tensor': x0['R_tensors'][k+1]} 

            # best_loss = loss_single(x0_single, Y_k, X_k, p, 0, 0,lam)
            
            R_tensor_k = proximal_operator_F(R_tensor_k, lambda_k, 1/(Lipsz + 1e-3), gradient_k)
            x0_single['R_tensor'] = R_tensor_k 
            x0_single['Phi_tensor'] = x0_single['S_tensor'] + x0_single['R_tensor']
            # best_loss = loss_single(x0_single, Y_k, X_k, p, 0, 0,lam)
            # for lr in [0, 1e-3, 1e-2, 1e-1, 1]:
            #     if lr ==0:
            #         R_tensor_k = np.zeros_like(x0_single['R_tensor'])
            #     else:
            #         R_tensor_k = proximal_operator_F(R_tensor_k, lambda_k, lr, gradient_k)
            #     x0_single['R_tensor'] = R_tensor_k 
            #     x0_single['Phi_tensor'] = x0_single['S_tensor'] + x0_single['R_tensor']
            #     loss = loss_single(x0_single, Y_k, X_k, p, 0, 0,lam)
            #     if loss < best_loss:
            #         best_lr = lr
            #         best_loss = loss
            #         best_R_tensor_k = R_tensor_k
                # print(best_lr)
            x0['R_tensors'][k+1] = R_tensor_k
            x0['Phi_tensors'][k+1] = x0['S_tensors'][k+1] + x0['R_tensors'][k+1]
        # gradient descent
        sub_Loss_all_old = Loss_all(x0, Ys, Xs, K, p, weight, a, b, 0 )
        for __ in range(iter_max):
            # gradient
            gradient = gradient_cal(x0, Ys, Xs, p, K, weight, a,b)
            
            ## try and choose best lr
            best_lr = 0
            best_loss = Loss_all(x0, Ys, Xs, K, p, weight, a, b, 0 )
            best_x0 = copy.deepcopy(x0)
            for lr in lrs:
                new_x0 = update_parameters(x0, lr, gradient)
                
                new_loss = Loss_all(new_x0, Ys, Xs, K, p, weight, a, b, 0 )
            
                if new_loss < best_loss:
                    best_loss = new_loss
                    best_lr = lr
                    best_x0 = new_x0
            
            x0 = best_x0
            # x0['Ubar'] = sparse_factor(x0['Ubar'], trunc)
            # x0['Vbar'] = sparse_factor(x0['Vbar'], trunc)
            sub_Loss_all_new = Loss_all(x0, Ys, Xs, K, p, weight, a, b, 0 )
            # sub_Loss_all_new = best_loss
            # print(_,best_lr, (abs(sub_Loss_all_old - sub_Loss_all_new) / abs(sub_Loss_all_old)*1000).round(3))
            if abs(sub_Loss_all_old - sub_Loss_all_new) / abs(sub_Loss_all_old) < 1e-5:
                # print("Converged")
                break
            
            sub_Loss_all_old = sub_Loss_all_new
        Loss_all_new = Loss_all(x0, Ys, Xs, K, p, weight, 0, 0, lam )
        if abs(Loss_all_old - Loss_all_new) / abs(Loss_all_old) < tol:
                # print("Converged")
            break
        Loss_all_old = Loss_all_new
    return x0


def single_prediction(Phi, X):
    y_pred = X @ Phi.T
    return y_pred
def Multi_prediction(Xs, Phis):
    y_preds={}
    for k, X in Xs.items():
        Phi = tensor_op.unfold(Phis[k],0).numpy()
        y_preds[k] = single_prediction(Phi, X)
    return y_preds



def timecv(clist, n_split, ini_x0, Ys, p, K ,a,b, lrs, iter_max = 50, tol = 1e-4):
        # Prepare train/test splits for each series
    T_min = np.inf
    for k in range(1, K+1):
        T_min = min(T_min, Ys[k].shape[0])
        
    c_error = np.zeros(len(clist))
    
    for n, c in enumerate(clist):
        initial_train_indies = {}
        remaining_indies = {}
        Y_trains = {}
        Y_tests = {}
        Xs = {}
        Ts = {}
        for k in range(1,K+1):
            Y = Ys[k]
            T,N = Y.shape
            Ts[k] = T-p
            initial_train_size = T - T_min // 2
            initial_train_indies[k]= np.arange(initial_train_size)  # 前一半的数据索引
            remaining_indies[k] = np.arange(initial_train_size, T)  # 后一半的数据索引
            tscv = TimeSeriesSplit(n_splits=n_split)
            Y_trains[k] = {}
            Y_tests[k] = {}
            Xs[k] = {}
            for fold, (train_index, test_index) in enumerate(tscv.split(remaining_indies[k])):
                adjusted_train_index = np.concatenate([initial_train_indies[k], remaining_indies[k][train_index]])
                adjusted_test_index = remaining_indies[k][test_index]
                Y_trains[k][fold], Y_tests[k][fold] = Ys[k][adjusted_train_index], Ys[k][adjusted_test_index]
                Xs[k][fold] = get_X(np.vstack((Y_trains[k][fold], Y_tests[k][fold] )),p) [-len(adjusted_test_index):]
       
        error_fold = np.zeros(n_split)
        for fold in range(n_split):
            Y_trains_fold = {k: Y_trains[k][fold] for k in range(1,K+1)}
            Y_tests_fold = {k: Y_tests[k][fold] for k in range(1,K+1)}
            Xs_fold = {k: Xs[k][fold] for k in range(1,K+1)}
            
            Ts = [len(Y_trains_fold[k])-p for k in range(1,K+1)]
            weight = Ts / np.sum(Ts)
            weight = np.append(1, weight)
            PTLVAR_result = PTL_VAR(ini_x0, Y_trains_fold, p,K, weight,a,b, c, lrs, iter_max = iter_max, tol = tol)
            y_preds = Multi_prediction(Xs_fold, PTLVAR_result['Phi_tensors'])
            error_fold[fold] = np.sum([np.sum((y_preds[k] - Y_tests_fold[k])**2) for k in range(1,K+1)])
            # print(1)
        c_error[n] = np.sum(error_fold**2)
    idx = np.argmin(c_error)
    cbest = clist[idx]
    return cbest, c_error
            

# def timecv(clist, ini_x0, Ys, p, K, a, b, lrs, iter_max=50, tol=1e-4, n_jobs=-1, trunc = 0):
#     """
#     时间序列交叉验证，使用后30%的数据作为测试集，滚动预测，并行处理。
#     """
#     c_error = np.zeros(len(clist))  # 用于存储每个超参数 c 的误差

#     # 获取所有时间序列的长度
#     Ts = [Ys[k].shape[0]-p for k in Ys.keys()]
#     T_test = int(0.1 * np.min(Ts))  # 测试集大小为所有时间序列长度最小值的 20%

#     # 定义单步滚动预测的计算函数
#     def rolling_step(i, c):
#         """
#         单步滚动预测的计算逻辑
#         """
#         Y_train = {}
#         X_test = {}
#         Y_test = {}
#         Ts = np.zeros(K)

#         for k in range(1, K + 1):

#             Xs = get_X(Ys[k], p)
#             # 分割数据，前80%为初始训练集，后20%为测试集
#             Y_train[k] = Ys[k][:-i-1]
#             X_test[k] = Xs[-i-1]
#             Y_test[k] = Ys[k][-i-1]
#             Ts[k-1]= Y_train[k].shape[0]-p

#         # 计算权重
#         weight = Ts / np.sum(Ts)
#         weight = np.append(1, weight)

#         # 在滚动训练数据上拟合模型
#         PTLVAR_result = PTL_VAR(ini_x0, Y_train, p, K, weight, a, b, c, lrs, iter_max=iter_max, tol=tol, trunc = trunc)

#         # 进行预测
#         y_preds = Multi_prediction(X_test, PTLVAR_result['Phi_tensors'])

#         # 计算当前滚动预测误差
#         error_current = np.mean([
#             np.sqrt(np.sum((Y_test[k] - y_preds[k]) ** 2)) for k in range(1, K + 1)
#         ])
#         return error_current

#     # 对每个超参数 c 进行滚动预测
#     for n, c in enumerate(clist):
#         # 使用 joblib 并行化滚动预测
#         error_rolling = Parallel(n_jobs=n_jobs)(
#             delayed(rolling_step)(i, c) for i in range(T_test)
#         )

#         # 计算超参数 c 的平均误差
#         c_error[n] = np.mean(error_rolling)

#     # 选择误差最小的超参数
#     idx = np.argmin(c_error)
#     cbest = clist[idx]
#     return cbest, c_error
   


def target_PTL_VAR(ini_x0, Yt, p,K, c, iter_max = 50, tol = 1e-4):
    # U_share, V_share, U_privacys, V_privacys, Js, D_tensors, Phi_tensors = initial_params
    # x0
    x0 = {
    'Ubar': ini_x0['Ubar'],
    'Vbar': ini_x0['Vbar'],
    'Lbar': ini_x0['Lbar'],
    'D_tensor': ini_x0['D_tensor'],
    'R_tensor':np.zeros_like(ini_x0['Phi_tensor']),
    'S_tensor':ini_x0['Phi_tensor'],
    'Phi_tensor': ini_x0['Phi_tensor']
    }
    T_0, N = Yt.shape
    _, s1 = x0['Ubar'].shape
    _, s2 = x0['Vbar'].shape
    _, s3 = x0['Lbar'].shape
    X = get_X(Yt, p)
    Lipsz= 1/(T_0-p) * np.linalg.norm(X, ord=2)**2
    lam = c * np.sqrt(N*N*p+N*np.log(N))/np.sqrt(T_0)
    Loss_all_old = loss_single(x0, Yt, X, p, 0, 0,lam)
    for _ in range(iter_max):
        
        
        Phi_0 = tensor_op.unfold(x0['Phi_tensor'], 0).numpy()
        R_tensor_0 = x0['R_tensor']
        gradient_0 =  1/(T_0-p) * get_dL_dPhi_tensor(Phi_0, Yt, X)
        x0_single = {'Ubar': x0['Ubar'],
                    'Vbar': x0['Vbar'],
                    'Lbar': x0['Lbar'],
                    'S_tensor': x0['S_tensor'],
                    'Phi_tensor': x0['Phi_tensor'],
                    'R_tensor': x0['R_tensor']} 
        # best_loss = loss_single(x0_single, Yt, X, p, 0, 0,lam)
        # best_lr = 0

        
        R_tensor_0 = proximal_operator_F(R_tensor_0, lam, 1/(Lipsz + 1e-3), gradient_0)
        # x0_single['R_tensor'] = R_tensor_0
        # x0_single['Phi_tensor'] = x0_single['S_tensor'] + x0_single['R_tensor']
        x0['R_tensor'] = R_tensor_0
        x0['Phi_tensor'] = x0['S_tensor'] + x0['R_tensor']
        D_init = core_1_update(Yt, p, s1, s2, s3, x0['Ubar'], x0['Vbar'], x0['Lbar'])
        x0['D_tensor'] = tensor_op.fold(D_init, (s1, s2, s3), 0)
        S_tensor = np.einsum('mi,ijk->mjk', x0['Ubar'], 
                                x0['D_tensor'])
        S_tensor = np.einsum('nj,mjk->mnk', x0['Vbar'],
                                S_tensor)
        x0['S_tensor'] = np.einsum('ok,mnk->mno', x0['Lbar'],
                                S_tensor)
        x0['Phi_tensor'] = x0['S_tensor']+ x0['R_tensor']
        Loss_all_new = loss_single(x0, Yt, X, p, 0, 0,lam)
        if abs(Loss_all_old - Loss_all_new) / abs(Loss_all_old) < tol:
                # print("Converged")
            break
        Loss_all_old = Loss_all_new
    return x0
# # debias

# def proximal_operator_l2(Ubar_perp, U, lam):
#     Ubar_perp_T_U = Ubar_perp.T @ U

#     U_svd, sigma, V_svd = np.linalg.svd(Ubar_perp_T_U,full_matrices=False)
#     N,s = U.shape
#     norm_sigma = np.linalg.norm(sigma, 2)

#     if norm_sigma > lam:
#         sigma_prox = sigma * (1 - lam / norm_sigma)
#     else:
#         sigma_prox = np.zeros_like(sigma)  
#     Ubar_perp_T_U_prox = (U_svd[:,:s] @ np.diag(sigma_prox) @ V_svd)

#     return Ubar_perp_T_U_prox

# def debias_TL_VAR(target_Phi_TL, Ubar, Vbar, Y, p, multirank, a, b, c, lrs, iter_max = 50, tol = 1e-4):
#     # x0
#     r=multirank
#     Tucker_rank=[r,r,p]
#     # ini_x0 = Tucker_VAR(target_Phi_TL, Tucker_rank, Y, p, iter_max = 50, tol = 1e-4)
    
#     # ridge type ratio selection
#     # D_tensor, U, V, J = ini_x0.core, ini_x0.U1, ini_x0.U2, ini_x0.U3
#     D_tensor, [U, V, J] = tucker(target_Phi_TL, rank=Tucker_rank)
#     Phi_tensor = np.einsum('mi,ijk->mjk', U, D_tensor)
#     Phi_tensor = np.einsum('nj,mjk->mnk', V, Phi_tensor)
#     _, s1 = Ubar.shape
#     _, s2 = Vbar.shape
#     T, N = Y.shape
#     x0_single = {
#         'Ubar': b*U,
#         'Vbar': b*V,
#         'D_tensor': D_tensor/(b**2) ,
#         'Phi_tensor': Phi_tensor
#         }
#     X = get_X(Y, p)
#     lam = c*b*np.sqrt((2*N*r+r*r)/T)
#     QU, __ = np.linalg.qr(Ubar, mode='complete')
#     Ubar_perp = QU[:, s1:]
#     QV, __ = np.linalg.qr(Vbar, mode='complete')
#     Vbar_perp = QV[:, s2:]
#     Loss_old = loss_single(x0_single, Y, X, p, a, b)\
#         +lam* (np.linalg.norm(Ubar_perp.T @ x0_single['Ubar'],'fro')
#                 +np.linalg.norm(Vbar_perp.T @ x0_single['Vbar'],'fro'))
#     # gradient descent
#     for _ in range(iter_max):
#         for subloop in range(500):
#             # gradient
#             gradient = gradient_single(x0_single, Y, X, p, a, b)
#             # Loss
#             sub_Loss_old = loss_single(x0_single, Y, X, p, a, b)
#             ## try and choose best lr
#             best_lr = None
#             best_loss = float('inf')
#             best_x0_single = copy.deepcopy(x0_single)
#             for lr in lrs:
#                 new_x0_single = update_parameter_single(x0_single, lr, gradient)
#                 new_loss = loss_single(new_x0_single, Y, X, p, a, b)
            
#                 if new_loss < best_loss:
#                     best_loss = new_loss
#                     best_lr = lr
#                     best_x0_single = new_x0_single
#             x0_single = best_x0_single
#             sub_Loss_new = best_loss
            
#             # print(subloop,best_lr, (abs(sub_Loss_old - sub_Loss_new) / abs(sub_Loss_old)*1000).round(3))
#             if abs(sub_Loss_old - sub_Loss_new)/abs(sub_Loss_old) < tol:
#                 # print("Converged")
#                 break
#         # proximal
        
#         U = x0_single['Ubar']
#         proxi_U =  Ubar @ Ubar.T @ U + Ubar_perp @ proximal_operator_l2(Ubar_perp, U, lam)
#         U, __, __ = np.linalg.svd(proxi_U, full_matrices=False)
#         x0_single['Ubar'] = U[:,:r]
        
#         V = x0_single['Vbar']
        
#         proxi_V =  Vbar @ Vbar.T @ V + Vbar_perp @ proximal_operator_l2(Vbar_perp, V, lam)
#         V, __, __ = np.linalg.svd(proxi_V, full_matrices=False)
#         x0_single['Vbar'] = V[:,:r]
#         D_init = core_1_update(Y, p, r, r, p, x0_single['Ubar'], x0_single['Vbar'], np.eye(p))
#         D_tensor = tensor_op.fold(D_init, (r, r, p), 0)       
#         # Phi_tensor = x0_single['Phi_tensor']
#         # D_tensor = np.einsum('mi,ijk->mjk', proxi_U.T, Phi_tensor)
#         # D_tensor = np.einsum('nj,mjk->mnk', proxi_V.T, D_tensor)
        
#         Phi_tensor = np.einsum('mi,ijk->mjk', x0_single['Ubar'], D_tensor)
#         Phi_tensor = np.einsum('nj,mjk->mnk', x0_single['Vbar'], Phi_tensor)

#         x0_single['D_tensor'] = D_tensor
#         x0_single['Phi_tensor'] = Phi_tensor
        
#         Loss_new = loss_single(x0_single, Y, X, p, a, b)\
#             +lam* (np.linalg.norm(Ubar_perp.T @ x0_single['Ubar'],'fro')
#                 +np.linalg.norm(Vbar_perp.T @ x0_single['Vbar'],'fro'))
#         # print(_, (abs(Loss_old - Loss_new) / abs(Loss_old)*1000).round(3))
#         x0_single['loss'] = loss_single(x0_single, Y, X, p, a, b)
#         if abs(Loss_old - Loss_new) / abs(Loss_old) < tol:     
#             break
#         Loss_old = Loss_new
#     return x0_single

# def debias_Loss(x0, Phi_TL, Y, X, p, a, b, c):
    
#     Phi_tensor = x0['Phi_tensor']
#     Phi = tensor_op.unfold(Phi_tensor, 0).numpy()
#     U = x0['U']
#     V = x0['V']
#     # J = x0['Js'][k]
#     r = U.shape[1]
#     T, N = Y.shape
#     # X = get_X(Y, p)
#     lam = c * np.sqrt((2*N*r+r*r)/T)
#     Loss_single = 0.5/T*np.linalg.norm(Y[p:].T - Phi @ X.T ,'fro')**2
#     Loss = Loss_single + lam* np.sqrt(np.sum((Phi_tensor - Phi_TL)**2)) + a/4*(np.linalg.norm(U.T@U - b**2*np.eye(r))**2
#                             + np.linalg.norm(V.T@V - b**2*np.eye(r))**2)
#     return Loss



# def debias_gradient_cal(x0, Phi_TL, Y, X, p, a, b, c):
#     U = x0['U']
#     V = x0['V']
#     # U_privacys = x0['U_privacys']
#     # V_privacys = x0['V_privacys']
#     # Js = x0['Js']
#     D_tensor = x0['D_tensor']
#     Phi_tensor = x0['Phi_tensor']
    
#     r = U.shape[1]
#     # s2 = Vbar.shape[1]
    
#     # dU
    
#     Phi = tensor_op.unfold(Phi_tensor,0).numpy()
#     T,N = Y.shape
#     lam = c * np.sqrt((2*N*r+r*r)/T)
    
#     D = tensor_op.unfold(D_tensor,0).numpy()
        
#     dL_dPhi_tensor = get_dL_dPhi_tensor(Phi, Y, X)
#     dL_dPhi_mode1 = tensor_op.unfold(dL_dPhi_tensor, 0).numpy()
#     dL_dPhi_mode2 = tensor_op.unfold(dL_dPhi_tensor, 1).numpy()
#     dL_dPhi_mode3 = tensor_op.unfold(dL_dPhi_tensor, 2).numpy()
        
#     dde_dA = tensor_op.unfold( lam * (Phi_tensor - Phi_TL)/np.sqrt(np.sum((Phi_tensor - Phi_TL)**2)), 0).numpy()
#     # d U

#     dL_dU = 1/T * dL_dPhi_mode1 @ V @ D.T+ dde_dA @ V @ D.T+\
#             a*(U @(U.T @ U - b**2 *np.eye(r))) 
#     # d V
#     dL_dV = 1/T * dL_dPhi_mode2 @ U @ D+ dde_dA.T @ U @ D +\
#             a*(V @(V.T @ V - b**2 *np.eye(r)))
#     # d D 
#     dL_dD_tensor = np.einsum('mi,ijk->mjk', U.T, dL_dPhi_tensor)
#     dL_dD_tensor = 1/T * np.einsum('nj,mjk->mnk', V.T, dL_dD_tensor)
#     D_shape = dL_dD_tensor.shape
#     dL_dD_tensor += tensor_op.fold(U.T @ dde_dA @ V, D_shape, 0) 
#     # dL_dD_tensors[k] = weight[k] * np.einsum('ok,mnk->mno', J.T, dL_dD_tensor)
    
    
#     gradient = {
#     'dL_dU': dL_dU,
#     'dL_dV': dL_dV,
#     # 'dL_dU_privacys': dL_dU_privacys,
#     # 'dL_dV_privacys': dL_dV_privacys,
#     # 'dL_dJs': dL_dJs,
#     'dL_dD_tensor': dL_dD_tensor
#     }
#     return gradient
#     # return dL_dU_share, dL_dV_share, dL_dU_privacys , dL_dV_privacys, dL_dJs, dL_dD_tensors

# def debias_update_parameters(x0, lr, gradient):
#     new_x0 = {
#         'U': x0['U'] - lr * gradient['dL_dU'],
#         'V': x0['V'] - lr * gradient['dL_dV'],
#         'D_tensor': x0['D_tensor'] - lr * gradient['dL_dD_tensor']
#     }
    
#     # new_x0['Phi_tensor'] = {}
#     Phi_tensor = np.einsum('mi,ijk->mjk', new_x0['U'], 
#                             new_x0['D_tensor'])
#     new_x0['Phi_tensor'] = np.einsum('nj,mjk->mnk', new_x0['V'],
#                             Phi_tensor)
#         # new_x0['Phi_tensors'][k] = np.einsum('ok,mnk->mno', new_x0['Js'][k], Phi_tensors)
#     return new_x0

# def debias_TL_VAR(ini_x0, Phi_TL, Y, p, r, a, b, c, lrs, iter_max = 50, tol = 1e-10):
#     # U_share, V_share, U_privacys, V_privacys, Js, D_tensors, Phi_tensors = initial_params
#     D_tensor, [U, V, J] = tucker(ini_x0, rank=(r,r,p))
#     Phi_tensor = ini_x0
    
#     # Phi_mode1 = tensor_op.unfold(ini_x0, 0).numpy()
#     # Phi_mode2 = tensor_op.unfold(ini_x0, 1).numpy()
#     # U, _, _ = svds(Phi_mode1, k=r)
#     # V, _, _ = svds(Phi_mode2, k=r)
#     # D_tensor = np.einsum('mi,ijk->mjk', U.T, ini_x0)
#     # D_tensor = np.einsum('nj,mjk->mnk', V.T, D_tensor)
#     # Phi_tensor = np.einsum('mi,ijk->mjk', U, D_tensor)
#     # Phi_tensor = np.einsum('nj,mjk->mnk', V, Phi_tensor)
#     # x0
#     x0 = {
#     'U': b*U,
#     'V': b*V,
#     'D_tensor': D_tensor/(b**2) ,
#     'Phi_tensor': Phi_tensor
#     }
#     X = get_X(Y, p)
#     # gradient descent
#     for _ in range(iter_max):
#         # gradient
#         gradient = debias_gradient_cal(x0, Phi_TL, Y, X, p, a, b, c)
#         # Loss
#         Loss_all_old = debias_Loss(x0, Phi_TL, Y, X, p, a, b, c)
#         ## try and choose best lr
#         best_lr = None
#         best_loss = float('inf')
#         best_x0 = x0
#         for lr in lrs:
#             new_x0 = debias_update_parameters(x0, lr, gradient)
#             new_loss = debias_Loss(new_x0, Phi_TL, Y, X, p, a, b, c)
        
#             if new_loss < best_loss:
#                 best_loss = new_loss
#                 best_lr = lr
#                 best_x0 = new_x0

#         x0 = best_x0
#         Loss_all_new = best_loss
#         # print(_,best_lr, ((Loss_all_old - Loss_all_new)*10000).round(3))
#         if abs(Loss_all_old - Loss_all_new) < tol:
#             # print("Converged")
#             break
        
#         Loss_all_old = Loss_all_new
        
#     return x0

# from sklearn.linear_model import RidgeCV
# from sklearn.model_selection import TimeSeriesSplit
# from statsmodels.tsa.api import VAR
# from sklearn.metrics import mean_squared_error

# from sklearn.linear_model import Ridge

# def var_ridge_cv(Y, p, Phi_ini = None, alphas=np.logspace(-6, 6, 13), step_size = 1):

#     T, N = Y.shape
#     if Phi_ini is None:
#         Phi_ini = np.zeros((N,N*p))
#     X = get_X(Y,p)
#     Y_rec = np.zeros_like(Y)
#     Y_rec[p:] = Y[p:] -  X @ Phi_ini.T
#     T, N = Y.shape
#     train_size = int(0.8 * (T-p))
#     cv_errors = []
#     for alpha in alphas:
#         errors = []
#         for start in range(p, T - train_size, step_size):
#             end = start + train_size
#             Y_train = Y_rec[start:end]
#             X_train = get_X(Y[start-p:end],p)
            
#             Y_val = Y_rec[end:end+step_size]
#             X_val = get_X(Y[end-p:end+step_size],p)
            
#             model = Ridge(alpha=alpha)
#             model.fit(X_train, Y_train)
#             Y_pred = model.predict(X_val)
            
#             error = mean_squared_error(Y_val, Y_pred)
#             errors.append(error)
        
#         avg_error = np.mean(errors)
#         cv_errors.append((alpha, avg_error))
#     best_lama = min(cv_errors, key=lama x: x[1])[0]

#     return best_lama
# var_ridge_cv(Ys[0], ps[0], Phi_ini = tensor_op.unfold(TLVAR_result['Phi_tensors'][0],0).numpy(), alphas=np.logspace(-6, 6, 13), step_size = 1)

# model = Ridge(alpha=1000)
# model.fit(X_train, Y_train)

# Y = Ys[1]
# Y = Ys[0]
# result = var_ridge_cv(Ys[1], 1)
# result['beta_ridge'].shape
# result['beta_ridge']-RR_VAR(Ys[0], ps[0], method='full')



# K=4
# rranks = [3,3,3,3,3]  
# weight = Ts[:K+1]/ np.sum(Ts[:K+1])
# ini_x0 = get_initial_space(K, Ys, N, ps, rranks, multi_ranks, s1, s2, weight, method='11')
# ini_x0.U_privacys.keys()

# lrs = [3e-5,3e-4, 3e-3,3e-2, 3e-1]
# a=1
# b=1
# TLVAR_result = TL_VAR(ini_x0, Ys, ps, K, weight,a,b, lrs, iter_max = 500, tol = 1e-6)

# np.linalg.norm(ini_x0.Ubar@ ini_x0.Ubar.T - DGP.Ubar@ DGP.Ubar.T,'fro')
# np.linalg.norm(ini_x0.Phi@ ini_x0.U_share.T - DGP.U_share[0]@ DGP.U_share[0].T,'fro')

# np.linalg.norm(TLVAR_result['U_share']@ TLVAR_result['U_share'].T - DGP.U_share[0]@ DGP.U_share[0].T,'fro')



# np.linalg.norm(ini_x0.U_share@ ini_x0.U_share.T - DGP.U_share[0]@ DGP.U_share[0].T,'fro')


# np.linalg.norm(tensor_op.unfold(TLVAR_result['Phi_tensors'][0],0) - DGP.Phis[0],'fro')
# np.linalg.norm(tensor_op.unfold(ini_x0.Phi_tensors[0],0)- DGP.Phis[0],'fro')
# Phi_tensor = tensor_op.fold(RR_VAR(Ys[0], ps[0], r=3),(N,N,ps[0]),0)
# np.linalg.norm(tensor_op.unfold(Phi_tensor,0)- DGP.Phis[0],'fro')
# X = get_X(Ys[0], ps[0])
# lam=10
# Phi_debias = (Ys[0][ps[0]:].T @ X + lam*Ts[0]*tensor_op.unfold(TLVAR_result['Phi_tensors'][0],0).numpy()) @ np.linalg.inv((X.T @ X + lam*Ts[0]*np.eye(N*ps[0])))
# np.linalg.norm(Phi_debias- DGP.Phis[0],'fro')

# Phi_debias = (Ys[0][ps[0]:].T @ X + lam*Ts[0]*tensor_op.unfold(ini_x0.Phi_tensors[0],0).numpy()) @ np.linalg.inv((X.T @ X + lam*Ts[0]*np.eye(N*ps[0])))
# np.linalg.norm(Phi_debias- DGP.Phis[0],'fro')

# # TLVAR_result['U_share'].T @ TLVAR_result['U_share']
