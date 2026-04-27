# =====================================================================
# for 2-SOS-MUSIC
# Matlab version : C. JOUD 2025
# Python version : J. BORNERT 2026
#
# Functions used in the 2-SOS-MUSIC process
# =====================================================================

# =====================================================================
# Imports
# =====================================================================
import numpy as np
from numba import njit

@njit
def GradientRayleigh(G, c, E_signal):
    """
    Calcul du gradient du quotient de Rayleigh.
    """
    Gc = G @ c
    vec = G.T @ Gc
    val = np.dot(c, vec) 
    
    Ec = E_signal.T @ Gc
    vec2 = G.T @ (E_signal @ Ec)
    val2 = np.dot(c, vec2)
    
    return val, val2, vec, vec2

@njit
def calcul_pas_opt_Rayleigh(G, c, gradt, E_signal):
    """
    Calcul des coefficients pour le pas optimal.
    """
    Gc = G @ c
    G_gradt = G @ gradt
    
    vec_c = G.T @ Gc          
    vec_gradt = G.T @ G_gradt 
    
    Ec = E_signal.T @ Gc
    vec2_c = G.T @ (E_signal @ Ec) 
    
    E_G_gradt = E_signal.T @ G_gradt
    vec2_gradt = G.T @ (E_signal @ E_G_gradt) 

    scal = np.dot(gradt, vec2_c)        
    scal6 = np.dot(gradt, vec_c)        
    scal2 = np.dot(gradt, vec2_gradt)   
    scal5 = np.dot(gradt, vec_gradt)    
    scal4 = np.dot(c, vec_c)            
    scal3 = np.dot(c, vec2_c)           
    
    a = -2.0 * scal2 * scal6 + 2.0 * scal * scal5
    b = 2.0 * scal2 * scal4 - 2.0 * scal3 * scal5
    gamma = -2.0 * scal * scal4 + 2.0 * scal3 * scal6
    
    return a, b, gamma