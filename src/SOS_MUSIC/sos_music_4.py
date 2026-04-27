# =====================================================================
# 4-SOS-MUSIC method
# Matlab version : C. JOUD 2025
# Python version : J. BORNERT 2026
#
# This function estimates the source activity using a fourth-order 
# SOS-MUSIC algorithm with deflation stratey and ISTA solver.
#
# INPUTS:
#   P             - Source number -- to be known a priori
#   rx            - Quadricovariance matrix rank 
#   X             - Observed EEG data matrix --data
#   G             - Gain (lead field) matrix
#   iter_max      - Maximum number of iterations allowed
#   corr          - 1: if correlated sources, 0 otherwise
#   pCorr         - Correlated sources number, pCorr=2 for the scenario.
#
# OUTPUTS:
#   Pindices      - Indices of the detected active sources
#   SolV          - Final solution vector (source activation amplitudes)
#   IterStop      - Iteration number where the algorithm stopped
#   LambdasForP   - Lambda parameters used for estimation
#   v_initForP    - Initial vector used for the best source estimation
#   FList         - List of cost function values across iterations
# =====================================================================

# =====================================================================
# Imports
# =====================================================================
import numpy as np
from joblib import Parallel, delayed
import scipy.linalg as la
from scipy.sparse.linalg import eigsh

from src.utils.for_4SOSMUSIC import (
    Calcul_QuadriCov, 
    GradientORdre4, 
    CalculPasOptPolyn6, 
    CalculQuotientMUSIC4
)

def _worker_ista_ordre4(c_init, lambda_val, G, Es, nb_iter, corr1, p, D):
    c = c_init.copy()

    for _ in range(nb_iter):
        val, val2, vec, vec2, vec3, vec4 = GradientORdre4(G, c, Es)

        gradt = -(2.0 / (val * val)) * (val * (vec3 + vec4) - val2 * (vec + vec2))
        l_pas, _ = CalculPasOptPolyn6(gradt, c, G, Es)

        c = c - l_pas * gradt
        c = np.maximum(np.abs(c) - lambda_val * l_pas, 0) * np.sign(c)

        if np.linalg.norm(c) < np.finfo(float).eps:
            break

    music_met = 0.0
    ind_kept = 0

    if np.linalg.norm(c) > np.finfo(float).eps:
        if corr1 == 1:
            k = 3 - p
            if k <= 0: k = 1
            innd = np.argsort(np.abs(c))[-k:][::-1]

            cccc = np.zeros(D)
            cccc[innd] = 1.0
            valQuot1, val2Quot1 = CalculQuotientMUSIC4(G, cccc, Es)
            music_met = val2Quot1 / valQuot1
            ind_kept = innd[0]
        else:
            innd = np.argmax(np.abs(c))
            cccc = np.zeros(D)
            cccc[innd] = 1.0
            valQuot, val2Quot = CalculQuotientMUSIC4(G, cccc, Es)
            music_met = val2Quot / valQuot
            ind_kept = innd

    return c, music_met, ind_kept


def multi_init_ordre4_GridGrid5000(Es, G, nb_iter_for_test, nbEssai, corr1, p):
    D = G.shape[1]
    v = np.random.rand(D, nbEssai)
    TabLambdaAleat = np.array([0.000001])
    len_lambda = len(TabLambdaAleat)

    tasks = []
    for L, lambda_val in enumerate(TabLambdaAleat):
        for i in range(nbEssai):
            tasks.append((v[:, i], lambda_val, G, Es, nb_iter_for_test, corr1, p, D, L, i))

    print(f"Lancement de {len(tasks)} tests ISTA (Ordre 4) en parallèle...")
    results = Parallel(n_jobs=-1, backend="loky")(
        delayed(_worker_ista_ordre4)(*task[:8]) for task in tasks
    )

    cc = np.zeros((len_lambda, nbEssai, D))
    MUSIC_MET = np.zeros((len_lambda, nbEssai))
    ValInitForLambdasKept = np.zeros(len_lambda)
    IndexInitForLambdasKept = np.zeros(len_lambda, dtype=int)

    idx = 0
    for L in range(len_lambda):
        for i in range(nbEssai):
            c_out, met_out, _ = results[idx]
            cc[L, i, :] = c_out
            MUSIC_MET[L, i] = met_out
            idx += 1

        ValInitForLambdasKept[L] = np.max(MUSIC_MET[L, :])
        IndexInitForLambdasKept[L] = np.argmax(MUSIC_MET[L, :])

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


def DefSOSMUSICOrder4(P, X, G, iter_max, corr):
    _, N_sources = G.shape

    Pindices = np.zeros(P, dtype=int)
    IterStop = np.zeros(P, dtype=int)
    LambdasForP = np.zeros(P)
    v_initForP = np.zeros((N_sources, P))
    FList = np.zeros((P, iter_max))

    SolV_list = []
    AContrib_list = []

    G_init = G.copy()
    X_init = X.copy()

    for p in range(P):
        if corr == 1:
            Nb_sourcesEp = 1
        else:
            Nb_sourcesEp = P - p

        Xm = np.mean(X, axis=1, keepdims=True)
        X_centree = X - Xm

        # Qx: matrice statistique réduite
        Qx, _, _ = Calcul_QuadriCov(X_centree) 

        try:
            _, eigenvects = eigsh(Qx, k=Nb_sourcesEp, which='LA')
        except:
            _, eigenvects = np.linalg.eigh(Qx)
            eigenvects = eigenvects[:, -Nb_sourcesEp:]
        
        Es = np.ascontiguousarray(eigenvects[:, ::-1])
        
        nbIterTestsISTA = 75
        nbTestsCombinaisons = 100

        _, lambda_val, csorti = multi_init_ordre4_GridGrid5000(
            Es, G, nbIterTestsISTA, nbTestsCombinaisons, corr, p + 1
        )

        LambdasForP[p] = lambda_val
        c0 = csorti.copy()
        v_initForP[:, p] = c0

        cold = c0.copy()
        c = c0.copy()
        iter_count = 0

        while iter_count < iter_max:
            iter_count += 1

            val, val2, vec, vec2, vec3, vec4 = GradientORdre4(G, c, Es)
            gradt = -(2.0 / (val * val)) * (val * (vec3 + vec4) - val2 * (vec + vec2))

            l_pas, _ = CalculPasOptPolyn6(gradt, c, G, Es)

            c = c - l_pas * gradt
            c = np.maximum(np.abs(c) - lambda_val * l_pas, 0) * np.sign(c)

            if np.linalg.norm(c) < np.finfo(float).eps:
                if iter_count > 1:
                    c = cold.copy()
                break

            valQuotold, val2Quotold = CalculQuotientMUSIC4(G, cold, Es)
            Fold = (1 - (val2Quotold / valQuotold)) + lambda_val * np.linalg.norm(cold, 1)

            valQuot, val2Quot = CalculQuotientMUSIC4(G, c, Es)
            F = (1 - (val2Quot / valQuot)) + lambda_val * np.linalg.norm(c, 1)

            FList[p, iter_count - 1] = F
            e = np.linalg.norm(c - cold)

            if e < 0.00001 or abs(F - Fold) < 0.00001:
                break

            cold = c.copy()

        SolV_list.append(c)
        IterStop[p] = iter_count
        Indice_pieme = np.argmax(np.abs(c))
        Pindices[p] = Indice_pieme

        if p < P - 1:
            ak = G_init[:, Indice_pieme:Indice_pieme+1]
            AContrib_list.append(ak)
            AContrib = np.column_stack(AContrib_list)
            
            # décomposition QR
            Q, _ = la.qr(AContrib, mode='economic')

            # Projection : X_proj = (I - QQ^T) * X
            G = G_init - Q @ (Q.T @ G_init)
            X = X_init - Q @ (Q.T @ X_init)

    SolV = np.column_stack(SolV_list)

    return Pindices, SolV, IterStop, LambdasForP, v_initForP, FList