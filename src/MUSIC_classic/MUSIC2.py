# =====================================================================
# MUSIC-2 method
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

def MUSIC_2(X, G, P):

    Xm = np.mean(X, axis=1, keepdims=True)
    K = X.shape[1]
    
    Cov = (X @ X.T) / K - (Xm @ Xm.T)
 
    # Décomposition en valeurs propres de la matrice de covariance
    _, eigenvects = np.linalg.eigh(Cov) 
    
    E_Signal = eigenvects[:, -P:]
    
    # Projecteur sous-espace signal
    Ps = E_Signal @ E_Signal.T
    
    nb_sources = G.shape[1]
    spectre = np.zeros(nb_sources)
    
    for p in range(nb_sources):
        g_p = G[:, p] # Extrait la p-ième colonne
        # Calcul du numérateur et du dénominateur
        spectre[p] = (g_p.T @ Ps @ g_p) / (g_p.T @ g_p)
        
    ind_max_grille = np.argsort(spectre)[-P:][::-1]
    val = spectre[ind_max_grille]
    
    return ind_max_grille, val, spectre