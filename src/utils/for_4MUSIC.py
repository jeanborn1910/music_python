# =====================================================================
# for 4-MUSIC
# Matlab version : C. JOUD 2025
# Python version : J. BORNERT 2026
#
# Functions used in the 4-MUSIC process (originally, MEX C codes)
# =====================================================================

# =====================================================================
# Imports
# =====================================================================
import numpy as np
from numba import njit

@njit
def khatri_rao_red4(A):
    M, N = A.shape
    S = M * (M + 1) // 2
    out = np.zeros((S, N), dtype=np.float64)
    
    for n in range(N):
        k = 0
        for m in range(M):
            for p in range(m, M):
                out[k, n] = A[m, n] * A[p, n]
                k += 1
    return out

@njit
def Moment4(A):
    # Attention: A correspond à X' de MATLAB, donc de taille (K, N)
    K, N = A.shape
    S = N * (N + 1) // 2
    Mt = np.zeros((S, K), dtype=np.float64)
    M4 = np.zeros(S, dtype=np.float64)
    
    for k in range(K):
        i = 0
        for m in range(N):
            for p in range(m, N):
                Mt[i, k] = A[k, m] * A[k, p]
                M4[i] += Mt[i, k]
                i += 1
                
    for p in range(S):
        M4[p] = M4[p] / K
        
    return Mt, M4

@njit
def QuadriCovFromMoments(Mx, m2, m4):
    M = m2.shape[0]
    S = M * (M + 1) // 2
    Qx = np.zeros((S, S), dtype=np.float64)
    
    k = 0
    for n in range(M):
        for m in range(n, M):
            p = 0
            for i in range(M):
                for j in range(i, M):
                    # Numba gère les indices 2D directement, plus besoin
                    # de faire l'aplatissement (n+M*j) comme dans le C de MATLAB !
                    Qx[p, k] = Mx[p, k] - m2[n, j]*m2[i, m] - m2[n, i]*m2[m, j] - m4[k]*m4[p]
                    p += 1
            k += 1
    return Qx

@njit
def spectre_1d_real(E, A):
    N, P = E.shape
    _, M = A.shape
    spectre = np.zeros(M, dtype=np.float64)
    
    for m in range(M):
        norm_num = 0.0
        norm_den = 0.0
        for p in range(P):
            tmp = 0.0
            for n in range(N):
                tmp += E[n, p] * A[n, m]
                if p == 0:
                    norm_den += A[n, m] * A[n, m]
            norm_num += tmp * tmp
        spectre[m] = norm_num / norm_den
        
    return spectre