# =====================================================================
# MUSIC-4 method
# Matlab version : C. JOUD 2025
# Python version : J. BORNERT 2026

# Inputs : 
# X : mesures EEG (numpy array 2D)
# G : dictionnaire de sources possibles (numpy array 2D)
# P : nombre de sources épileptiques (entier)
# =====================================================================

# =====================================================================
# Imports
# =====================================================================
import numpy as np
from scipy.sparse.linalg import eigsh

from src.utils.for_4MUSIC import Moment4, QuadriCovFromMoments, khatri_rao_red4, spectre_1d_real

# =====================================================================
# Calcul_QuadriCov
# Computes fourth order reduced quadricovariance matrix of real random 
# process X of a size (N*N, N*N)
# =====================================================================
def Calcul_QuadriCov(X):
    K = X.shape[1]
    
    M2 = (X @ X.T) / K
    
    Mt, M4 = Moment4(X.T)
    
    Mx = (Mt @ Mt.T) / K
    
    C4 = QuadriCovFromMoments(Mx, M2, M4)
    
    return C4, Mt, M4


def MUSIC_4(X, G, P):
    Xm = np.mean(X, axis=1, keepdims=True)
    X = X - Xm
    
    # Calcul quadricovariance
    Qx, _, _ = Calcul_QuadriCov(X)
    
    # Extraction du Sous-espace SIGNAL (Es)
    try:
        # selection des plus grandes valeurs propres réelles
        _, eigenvects = eigsh(Qx, k=P, which='LA')
    except:
        _, eigenvects = np.linalg.eigh(Qx)
        eigenvects = eigenvects[:, -P:]
        
    Es = np.ascontiguousarray(eigenvects[:, ::-1])
    
    G4 = khatri_rao_red4(G)
    
    p = spectre_1d_real(Es, G4)
    
    p = np.squeeze(p) 
    
    ind = np.argsort(p)[-P:][::-1]
    
    return ind, p