import numpy as np
import copy
from basic_function import *
from tensorOp import tensor_op
from TL_VAR_initial import *
from sklearn.model_selection import TimeSeriesSplit

def loss_single(x0_single, Y, X, p, a, b,lam):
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
        Loss += weight[k]*loss_single(x0_single, Y, X, p, a, b,lam)
       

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

    T, _ = Y.shape


    dL_dPhi_tensor = get_dL_dPhi_tensor(Phi, Y, X)
    dL_dPhi_mode1 = tensor_op.unfold(dL_dPhi_tensor, 0).numpy()
    dL_dPhi_mode2 = tensor_op.unfold(dL_dPhi_tensor, 1).numpy()
    dL_dPhi_mode3 = tensor_op.unfold(dL_dPhi_tensor, 2).numpy()


    s1 = Ubar.shape[1]
    dL_dUbar_k = 1/ (T-p) * dL_dPhi_mode1 @ np.kron(Lbar,Vbar) @ D_mode1.T + \
                 a * (Ubar @ (Ubar.T @ Ubar - b ** 2 * np.eye(s1)))


    s2 = Vbar.shape[1]
    dL_dVbar_k = 1 / (T-p) * dL_dPhi_mode2 @ np.kron(Lbar,Ubar) @ D_mode2.T + \
                 a * (Vbar @ (Vbar.T @ Vbar - b ** 2 * np.eye(s2)))


    s3 = Lbar.shape[1]
    dL_dLbar_k = 1 / (T-p) * dL_dPhi_mode3 @ np.kron(Vbar,Ubar) @ D_mode3.T + \
                 a * (Lbar @ (Lbar.T @ Lbar - b ** 2 * np.eye(s3)))
    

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

def sparse_factor(U, trunc):
    U[np.sum(U**2,1) < trunc, :] = 0
    return U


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