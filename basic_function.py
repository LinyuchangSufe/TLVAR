import numpy as np
from scipy.sparse.linalg import svds, eigsh
import tensorly as tl
from tensorly.decomposition import tucker


def split_dict(input_dict):
    dict1 = {}
    dict2 = {}
    dict3 = {}
    
    for key, value in input_dict.items():
        dict1[key] = value[0]
        dict2[key] = value[1]
        dict3[key] = value[2]
    
    return dict1, dict2, dict3


def get_X(Y, p):
    # Assuming Y is a 2D numpy array of shape (T, N)
    T, N = Y.shape
    X = np.zeros((T-p, N*p))
    for i in range(T-p):
        X[i] = Y[i:i+p][::-1].ravel('C')
    return X

def dist_space(A, B):
    return np.linalg.norm(A.T@A - B.T@B)

def qr_with_positive_diagonal_elements(A):
    Q, R = np.linalg.qr(A)
    D = np.diag(np.sign(np.diag(R)))
    Q = Q @ D
    R = D @ R
    return Q, R


def trunc_NN(A,s):
    U, eigen, _ = np.linalg.svd(A)
    idx = np.argmin((eigen[1:] + s)/(eigen[:-1] + s))
    return idx+1, U[:,:idx+1]