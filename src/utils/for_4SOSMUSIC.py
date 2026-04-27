# =====================================================================
# for 4-SOS-MUSIC
# Matlab version : C. JOUD 2025
# Python version : J. BORNERT 2026
#
# Functions used in the 4-SOS-MUSIC process (originally, MEX C codes)
# =====================================================================

# =====================================================================
# Imports
# =====================================================================
import numpy as np
from numba import njit, prange

# =====================================================================
# 1. CUMULANTS ET QUADRICOVARIANCE (Ordre 4)
# =====================================================================
@njit(parallel=True, fastmath=True) 
def Moment4(A):
    K, N = A.shape
    S = N * (N + 1) // 2
    Mt = np.zeros((S, K), dtype=np.float64)
    M4 = np.zeros(S, dtype=np.float64)
    
    for k in prange(K): 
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
                    Qx[p, k] = Mx[p, k] - m2[n, j]*m2[i, m] - m2[n, i]*m2[m, j] - m4[k]*m4[p]
                    p += 1
            k += 1
    return Qx

def Calcul_QuadriCov(X):
    K = X.shape[1]
    M2 = (X @ X.T) / K
    Mt, M4 = Moment4(X.T)
    Mx = (Mt @ Mt.T) / K
    C4 = QuadriCovFromMoments(Mx, M2, M4)
    return C4, Mt, M4

# =====================================================================
# 2. MÉTRIQUES ET GRADIENTS SOS-MUSIC (Ordre 4)
# =====================================================================
@njit
def CalculQuotientMUSIC4(G, c, Es):
    N = G.shape[0]
    Gc = G @ c
    N_red = N * (N + 1) // 2
    G5red = np.zeros(N_red, dtype=np.float64)
    
    idx = 0
    for i in range(N):
        for j in range(i, N):
            G5red[idx] = Gc[i] * Gc[j]
            idx += 1
            
    val = np.sum(G5red * G5red)
    G6 = Es.T @ G5red
    val2 = np.sum(G6 * G6)
    
    return val, val2

@njit(fastmath=True)
def GradientORdre4(G, c, Es):
    N, P_sources = G.shape
    Gc = G @ c
    
    N_red = N * (N + 1) // 2
    G5 = np.zeros(N_red, dtype=np.float64)
    
    idx = 0
    for i in range(N):
        for j in range(i, N):
            G5[idx] = Gc[i] * Gc[j]
            idx += 1
            
    val = np.sum(G5 * G5)
    
    G6 = Es.T @ G5
    val2 = np.sum(G6 * G6)
    
    G7 = Es @ G6
    
    vec = np.zeros(P_sources, dtype=np.float64)
    vec2 = np.zeros(P_sources, dtype=np.float64)
    vec3 = np.zeros(P_sources, dtype=np.float64)
    vec4 = np.zeros(P_sources, dtype=np.float64)
    
    for d in range(P_sources):
        s_vec = 0.0
        s_vec2 = 0.0
        s_vec3 = 0.0
        s_vec4 = 0.0
        
        idx = 0
        for i in range(N):
            for j in range(i, N):
                g10_val = G[i, d] * Gc[j]
                g8_val = Gc[i] * G[j, d]
                
                g5_val = G5[idx]
                g7_val = G7[idx]
                
                s_vec += g10_val * g5_val
                s_vec2 += g8_val * g5_val
                s_vec4 += g10_val * g7_val
                s_vec3 += g8_val * g7_val
                
                idx += 1
                
        vec[d] = s_vec
        vec2[d] = s_vec2
        vec3[d] = s_vec3
        vec4[d] = s_vec4
        
    return val, val2, vec, vec2, vec3, vec4

# =====================================================================
# 3. CALCUL DU PAS OPTIMAL (Polynômes)
# =====================================================================
@njit
def kron_reduced_vec(c1, c2):
    N = len(c1)
    res = np.zeros(N * (N + 1) // 2, dtype=np.float64)
    idx = 0
    for i in range(N):
        for j in range(i, N):
            res[idx] = c1[i] * c2[j]
            idx += 1
    return res

@njit
def CoeffPolyPasOpti4(c, Grad_c, G, E):
    Gc = G @ c
    Ggrad = G @ Grad_c

    G3 = kron_reduced_vec(Gc, Gc)
    G4 = kron_reduced_vec(Ggrad, Ggrad)
    G7 = kron_reduced_vec(Ggrad, Gc)
    G8 = kron_reduced_vec(Gc, Ggrad)

    val = np.dot(G3, G3)
    val4 = np.dot(G4, G4)
    val8 = np.dot(G3, G7)
    val9 = np.dot(G3, G8)
    val5 = np.dot(G8, G8)
    val6 = np.dot(G7, G7)
    val7 = np.dot(G3, G4)
    val3 = np.dot(G8, G7)
    val2 = np.dot(G8, G4)
    val1 = np.dot(G7, G4)

    G5 = E.T @ G3
    scal = np.dot(G5, G5)
    G6 = E.T @ G4
    scal4 = np.dot(G6, G6)

    G10 = E.T @ G7
    G9 = E @ G10
    scal8 = np.dot(G3, G9)

    G11 = E.T @ G8
    G12 = E @ G11
    scal9 = np.dot(G3, G12)

    G13 = E @ G6
    scal5 = np.dot(G8, G12)
    scal6 = np.dot(G7, G9)
    scal7 = np.dot(G3, G13)
    scal3 = np.dot(G8, G9)
    scal2 = np.dot(G8, G13)
    scal1 = np.dot(G7, G13)

    coefb4 = val4
    coefb3 = -2.0 * val2 - 2.0 * val1
    coefb2 = val5 + val6 + 2.0 * val7 + 2.0 * val3
    coefb1 = -2.0 * val8 - 2.0 * val9
    coefb0 = val

    coefa4 = scal4
    coefa3 = -2.0 * scal2 - 2.0 * scal1
    coefa2 = scal5 + scal6 + 2.0 * scal7 + 2.0 * scal3
    coefa1 = -2.0 * scal8 - 2.0 * scal9
    coefa0 = scal

    return coefa0, coefa1, coefa2, coefa3, coefa4, coefb0, coefb1, coefb2, coefb3, coefb4

def CalculPasOptPolyn6(gradx, x, G, Es):
    tadp = 1.0
    coefa0, coefa1, coefa2, coefa3, coefa4, coefb0, coefb1, coefb2, coefb3, coefb4 = CoeffPolyPasOpti4(x, gradx, G, Es)
    
    u_prime = np.array([4*coefa4, 3*coefa3, 2*coefa2, coefa1])
    v = np.array([coefb4, coefb3, coefb2, coefb1, coefb0])
    u = np.array([coefa4, coefa3, coefa2, coefa1, coefa0])
    v_prime = np.array([4*coefb4, 3*coefb3, 2*coefb2, coefb1])
    
    polyuprimev = np.convolve(u_prime, v)
    polyuvprime = np.convolve(u, v_prime)
    polynomeFinal = polyuprimev - polyuvprime
    
    if np.sum(np.isnan(polynomeFinal)) > 1:
        racines = np.array([1.0])
    else:
        racines = np.roots(polynomeFinal)
        
    if len(racines) == 0:
        racines = np.array([0.0])
        
    Val_f = np.zeros(len(racines))
    
    for i in range(len(racines)):
        if np.isreal(racines[i]) or np.abs(np.imag(racines[i])) < 1e-12:
            r = np.real(racines[i])
            val, val2 = CalculQuotientMUSIC4(G, x - r * gradx, Es)
            if val != 0:
                Val_f[i] = 1 - (val2 / val)
            else:
                Val_f[i] = 500000000000
        else:
            Val_f[i] = 500000000000
            
    ind = np.argmin(Val_f)
    t = np.real(racines[ind])
    
    return t, tadp