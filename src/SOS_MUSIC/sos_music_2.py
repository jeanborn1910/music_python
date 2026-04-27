# =====================================================================
# 2-SOS-MUSIC method
# Matlab version : C. JOUD 2025
# Python version : J. BORNERT 2026
#
# This function estimates the source activity using a second-order 
# SOS-MUSIC algorithm with deflation stratey and ISTA solver.
#
# INPUTS:
#   P             - Source number -- to be known a priori
#   X             - Observed EEG data matrix -- data
#   G             - Gain (lead field) matrix
#   iter_max      - Maximum number of iterations allowed
#   nbCorr          - 1: if correlated sources, 0 otherwise
#   pCorr         - Correlated sources number, pCorr=2 for the scenario.
#
# OUTPUTS:
#   Pindices      - Indices of the detected active sources
#   SolV          - Final solution vector (source activation amplitudes)
#   IterStop      - Iteration number where the algorithm stopped
#   LambdasForP   - Lambda parameters used for estimation
#   v_initForP    - Initial vector used for the best source activation vector estimation
# =====================================================================

# =====================================================================
# Imports
# =====================================================================
import numpy as np
from scipy.sparse.linalg import eigsh
from joblib import Parallel, delayed
from src.utils.for_2SOSMUSIC import GradientRayleigh, calcul_pas_opt_Rayleigh

def _worker_ista(c_init, lambda_val, G, E_signal, A, B, nb_iter_for_test, nb_corr, p, D):

    c = c_init.copy()
    
    for _ in range(nb_iter_for_test):
        val, val2, vec, vec2 = GradientRayleigh(G, c, E_signal)
        
        if val == 0:
            break
            
        gradt = -2 * (val * vec2 - val2 * vec) / (val * val)
        a, b, gamma = calcul_pas_opt_Rayleigh(G, c, gradt, E_signal)
        
        discriminant = b*b - 4*a*gamma
        if discriminant < 0 or a == 0:
            pas = 0 
        else:
            pas = (-b - np.sqrt(discriminant)) / (2*a)
        
        # Soft thresholding algorithm
        c = c - pas * gradt
        c = np.maximum(np.abs(c) - lambda_val * pas, 0) * np.sign(c)
        
        if np.linalg.norm(c) < np.finfo(float).eps:
            break

    music_met = 0.0
    ind_kept = 0
    
    if np.linalg.norm(c) > np.finfo(float).eps:
        if nb_corr == 1:
            k = 3 - p 
            if k <= 0: k = 1
            innd = np.argsort(np.abs(c))[-k:][::-1]
            
            cccc = np.zeros(D)
            cccc[innd] = 1.0
            music_met = (cccc.T @ A @ cccc) / (cccc.T @ B @ cccc)
            ind_kept = innd[0]
        else:
            innd = np.argmax(np.abs(c))
            cccc = np.zeros(D)
            cccc[innd] = 1.0
            
            music_met = (cccc.T @ A @ cccc) / (cccc.T @ B @ cccc)
            ind_kept = innd

    return c, music_met, ind_kept


def best_initfor_2ForGrid5000(E_signal, G, nb_iter_for_test, nbEssai, nb_corr, p):
    D = G.shape[1]
    v = np.random.rand(D, nbEssai)
    TabLambdaAleat = np.array([0.001, 0.01])
    len_lambda = len(TabLambdaAleat)
    
    A = G.T @ (E_signal @ E_signal.T) @ G
    B = G.T @ G
    
    # 1. Préparation de toutes les tâches indépendantes
    tasks = []
    for L, lambda_val in enumerate(TabLambdaAleat):
        for i in range(nbEssai):
            c_init = v[:, i]
            tasks.append((c_init, lambda_val, G, E_signal, A, B, nb_iter_for_test, nb_corr, p, D, L, i))

    # 2. Exécution en parallèle
    print(f"Lancement de {len(tasks)} tests ISTA en parallèle...")
    results = Parallel(n_jobs=-1, backend="loky")(
        delayed(_worker_ista)(
            task[0], task[1], task[2], task[3], task[4], task[5], task[6], task[7], task[8], task[9]
        ) for task in tasks
    )

    # 3. Reconstruction des résultats
    cc = np.zeros((len_lambda, nbEssai, D))
    MUSIC_MET = np.zeros((len_lambda, nbEssai))
    IndexInitForLambdasKept = np.zeros(len_lambda, dtype=int)
    ValInitForLambdasKept = np.zeros(len_lambda)
    
    idx = 0
    for L in range(len_lambda):
        for i in range(nbEssai):
            c_out, met_out, ind_out = results[idx]
            cc[L, i, :] = c_out
            MUSIC_MET[L, i] = met_out
            idx += 1
            
        ValInitForLambdasKept[L] = np.max(MUSIC_MET[L, :])
        IndexInitForLambdasKept[L] = np.argmax(MUSIC_MET[L, :])
        
    # 4. Sélection
    maxx = np.max(ValInitForLambdasKept)
    IndexLambdas = np.argmax(ValInitForLambdasKept)
    
    v_init_best = v[:, IndexInitForLambdasKept[IndexLambdas]]
    lambda_select = TabLambdaAleat[IndexLambdas]
    csorti = cc[IndexLambdas, IndexInitForLambdasKept[IndexLambdas], :]
    
    if np.sum(ValInitForLambdasKept == maxx) > 1:
        IndexLambdas = np.where(ValInitForLambdasKept == maxx)[0][-1] 
        v_init_best = v[:, IndexInitForLambdasKept[IndexLambdas]]
        lambda_select = TabLambdaAleat[IndexLambdas]
        csorti = cc[IndexLambdas, IndexInitForLambdasKept[IndexLambdas], :]
        
    return v_init_best, lambda_select, csorti

def DefSOSMUSICOrder2(P, X, G, iter_max, nbCorr):
    N_sensors, N_sources = G.shape
    
    # Stockage
    Pindices = np.zeros(P, dtype=int)
    IterStop = np.zeros(P, dtype=int)
    LambdasForP = np.zeros(P)
    v_initForP = np.zeros((N_sources, P))
    
    SolV_list = []
    AContrib_list = []
    
    # METHOD: Améliorer le conditionnement des matrices G
    G_init = G.copy()
    X_init = X.copy()
    
    Fcout = np.zeros((P, iter_max))

    for p in range(P):
        # Stat mise à jour
        Xm = np.mean(X, axis=1, keepdims=True)
        X = X - Xm
        Cov = (X @ X.T) / X.shape[1] # Matrice symétrique
        
        # Projecteur sous-espace signal
        if nbCorr == 1:
            Nb_sourcesEp = 1
        else:
            Nb_sourcesEp = P - p
            
        # Décomposition en valeurs propres:  "eigh" car Cov est symétrique
        _, eigenvects = np.linalg.eigh(Cov)
        E_signal = np.ascontiguousarray(eigenvects[:, -Nb_sourcesEp:])
        
        B = G.T @ G
        A = G.T @ E_signal @ E_signal.T @ G
        
        # Multi-initialisation pour le vecteur d'initialisation et le lambda
        nbIterTestsISTA = 50
        nbTestsCombinaisons = 300
        
        _, lambda_val, csorti = best_initfor_2ForGrid5000(
            E_signal, G, nbIterTestsISTA, nbTestsCombinaisons, nbCorr, p + 1
        )
        
        v_initForP[:, p] = csorti
        LambdasForP[p] = lambda_val
        
        # ISTA
        iter_count = 0
        c = csorti.copy()
        
        while iter_count < iter_max:
            c_old = c.copy()
            iter_count += 1
            
            val, val2, vec, vec2 = GradientRayleigh(G, c, E_signal)
            gradtSignal = -2 * (val * vec2 - val2 * vec) / (val * val)
            
            a, b, gamma = calcul_pas_opt_Rayleigh(G, c, gradtSignal, E_signal)
            t = (-b - np.sqrt(b*b - 4*a*gamma)) / (2*a)
            
            # Soft thresholding algorithm
            c = c - t * gradtSignal
            c = np.maximum(np.abs(c) - lambda_val * t, 0) * np.sign(c)

            if np.linalg.norm(c) < np.finfo(float).eps:
                if iter_count > 50:
                    c = c_old.copy()
                break
                
            # check stop criteria
            F = 1 - ((c.T @ A @ c) / (c.T @ B @ c)) + lambda_val * np.linalg.norm(c, 1)
            Fcout[p, iter_count - 1] = F
            
            Fold = 1 - ((c_old.T @ A @ c_old) / (c_old.T @ B @ c_old)) + lambda_val * np.linalg.norm(c_old, 1)
            e = np.linalg.norm(c - c_old)
            
            if e < 0.00001 or abs(F - Fold) < 0.00001:
                break

        IterStop[p] = iter_count
        SolV_list.append(c)
        
        Indice_pieme = np.argmax(np.abs(c))
        Pindices[p] = Indice_pieme

        if p < P - 1:
            ak = G_init[:, Indice_pieme:Indice_pieme+1]
            AContrib_list.append(ak)
            
            # Matrice des contributions des sources epileptiques
            AContrib = np.column_stack(AContrib_list)
            
            # Matrice de projection sur le sous-espace orthog à A pour annuler 
            inv_term = np.linalg.inv(AContrib.T @ AContrib)
            Aperp = np.eye(N_sensors) - (AContrib @ inv_term @ AContrib.T)
            
            # Mise à jour du dictionnaire et des données
            G = Aperp @ G_init
            X = Aperp @ X_init
            
    # Conversion de la liste de vecteurs en matrice finale
    SolV = np.column_stack(SolV_list)

    return Pindices, SolV, IterStop, LambdasForP, v_initForP, Fcout