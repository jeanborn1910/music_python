# =====================================================================
# Scenario 1 - Python version
# Matlab version : C. JOUD 2025
# Python version : J. BORNERT 2026
# 
# Localization of two epileptic sources with SNR variation (no correlation)
# =====================================================================

import sys
from pathlib import Path

Pathname = Path(__file__).resolve().parent.parent
sys.path.append(str(Pathname))

# =====================================================================
# IMPORTS
# =====================================================================
import time
import numpy as np
from scipy.io import savemat

from src.MUSIC_classic.MUSIC2 import MUSIC_2
from src.MUSIC_classic.MUSIC4 import MUSIC_4
from src.SOS_MUSIC.sos_music_2 import DefSOSMUSICOrder2
from src.SOS_MUSIC.sos_music_4 import DefSOSMUSICOrder4
# from src.others.mce import <nom de la fonction>

from src.utils.data_generators import (
    SelectionIndicesParReal, 
    GenererXsXbfor1ou2sources, 
    GenererEEGNoisefromXsXb
)

# =====================================================================
# CONFIGURATION DES CHEMINS
# =====================================================================
cheminsrc = Pathname/'src'
cheminResults = Pathname/'Results'/'scenario1'
chemindata = Pathname/'data'

# =====================================================================
# PARAMÈTRES FIXES
# =====================================================================
nb_iterations_max_SO = 1500       # Iterations ISTA SO
nb_iterations_max_FO = 1000       # Iterations ISTA FO
P = 2                             # 2 sources a priori
Correlation = 0                   # Si correlation entre les sources -> mettre 1 sinon 0
Plage_SNR = np.arange(-35, 20, 5) # Plage SNR de -35 à 15
D = 8000                          # Numbers of dipoles
Nb_real_total = 3                 # 3 realisations max

# =====================================================================
# BOUCLE PRINCIPALE
# =====================================================================
for nb_real in range(1, Nb_real_total + 1):
    
    # 1. Sélection des indices
    fichier_indices = chemindata/'IndexesGroundTruth'/f'Indices_{nb_real}.txt'
    Indice = SelectionIndicesParReal(str(fichier_indices), P)
    
    # 2. Simulation des données
    gain_file = chemindata/'SimulEEG'/'gain'/'MFM_gainEEG257_white8000V_ratio1_40_div1000.asc'
    Mesh_file = chemindata/'SimulEEG'/'mesh'/'MFM_cortex_8000V_iso2mesh.vtk'
    
    Xs, Xb, G, _, S, pics = GenererXsXbfor1ou2sources(P, str(gain_file), str(Mesh_file), Indice, nb_real, str(chemindata))
    
    dossier_real = cheminResults / f'Realisation{nb_real}'
    dossier_real.mkdir(parents=True, exist_ok=True)
    
    savemat(dossier_real/'Xs.mat', {'Xs': Xs})
    savemat(dossier_real/'Xb.mat', {'Xb': Xb})
    savemat(dossier_real/'S.mat', {'S': S})
    
    CPUTIMEMUSIC = np.zeros((2, 1))
    
    # =================================================================
    # BOUCLE SNR
    # =================================================================
    for nb_SNR in range(len(Plage_SNR)):
        
        # Simulation X
        X = GenererEEGNoisefromXsXb(Xs, Xb, Plage_SNR[nb_SNR])
        
        dossier_snr = dossier_real/f'SNR{nb_SNR + 1}'
        dossier_snr.mkdir(parents=True, exist_ok=True)
        
        savemat(dossier_snr/'X.mat', {'X': X})
        
        # X_Avg for MCE
        vecsumPointsdeTemps = np.sum(X, axis=0)
        TempsForMCE = np.argsort(vecsumPointsdeTemps)[-200:]
        X_Avg = np.mean(X[:, TempsForMCE], axis=1, keepdims=True)
        savemat(dossier_snr/'X_Avg.mat', {'X_Avg': X_Avg})
        
        # ==============================================================
        # MÉTHODES MUSIC CLASSIQUES
        # ==============================================================
        print('MUSIC 2')
        tStart = time.perf_counter()
        _, _, spectre2 = MUSIC_2(X, G, P)
        CPUTIMEMUSIC[0, 0] = time.perf_counter() - tStart
        savemat(dossier_snr/'ResultsMUSIC2.mat', {'spectre2': spectre2})
        
        print('MUSIC 4')
        tStart = time.perf_counter()
        _, spectre4 = MUSIC_4(X, G, P)
        CPUTIMEMUSIC[1, 0] = time.perf_counter() - tStart
        savemat(dossier_snr/'ResultsMUSIC4.mat', {'spectre4': spectre4})
        savemat(dossier_snr/'CPUTIMEMUSIC2et4.mat', {'CPUTIMEMUSIC': CPUTIMEMUSIC})

        # ==============================================================
        # MÉTHODES MUSIC AVEC SOS
        # ==============================================================
        # Initialisations
        ResultsSOSMUSICSO = np.zeros((D, P))
        ResultsSOSMUSICFO = np.zeros((D, P))
        LambdaSO = np.zeros((P, 1))
        v0SO = np.zeros((D, P))
        v0FO = np.zeros((D, P))
        LambdaFO = np.zeros((P, 1))
        IterationsNotesSO = np.zeros((P, 1))
        IterationsNotesFO = np.zeros((P, 1))
        
        # ==============================================================
        # SOS MUSIC SO
        # ==============================================================
        print('SOS MUSIC SO')
        tStart = time.perf_counter()
        _, cc, nbIterSO, LSO, VOSO, FcoutSO = DefSOSMUSICOrder2(P, X, G, nb_iterations_max_SO, Correlation)
        CPUTIMESO = time.perf_counter() - tStart
        
        ResultsSOSMUSICSO[:, :P] = cc
        IterationsNotesSO[:P, 0] = nbIterSO
        v0SO[:, :P] = VOSO
        LambdaSO[:, 0] = LSO
        
        savemat(dossier_snr/'ResultsSOSMUSICSOmultinit.mat', {'ResultsSOSMUSICSO': ResultsSOSMUSICSO})
        savemat(dossier_snr/'VINITSOSMUSICSO.mat', {'v0SO': v0SO})
        savemat(dossier_snr/'FcoutSO.mat', {'FcoutSO': FcoutSO})
        
        # ==============================================================
        # SOS MUSIC FO
        # ==============================================================
        print('SOS MUSIC FO')
        tStart = time.perf_counter()
        _, cc, nbIterFO, LFO, VOFO, FcoutFO = DefSOSMUSICOrder4(P, X, G, nb_iterations_max_FO, Correlation)
        CPUTIMEFO = time.perf_counter() - tStart
        
        ResultsSOSMUSICFO[:, :P] = cc
        IterationsNotesFO[:P, 0] = nbIterFO
        LambdaFO[:, 0] = LFO
        v0FO[:, :P] = VOFO
        
        savemat(dossier_snr/'ResultsSOSMUSICFOmultinit.mat', {'ResultsSOSMUSICFO': ResultsSOSMUSICFO})
        savemat(dossier_snr/'FcoutFO.mat', {'FcoutFO': FcoutFO})
        savemat(dossier_snr/'VINITSOSMUSICFO.mat', {'v0FO': v0FO})

        
        # Save comparaison Results
        savemat(dossier_snr/'IterationsNotes2et4SOSMUSIC.mat', {'IterationsNotesSO': IterationsNotesSO, 'IterationsNotesFO': IterationsNotesFO})
        savemat(dossier_snr/'CPUTIMES2et4SOSMUSIC.mat', {'CPUTIMESO': CPUTIMESO, 'CPUTIMEFO': CPUTIMEFO})
        savemat(dossier_snr/'Lambdas2et4SOSMUSIC.mat', {'LambdaSO': LambdaSO, 'LambdaFO': LambdaFO})
        
        # # ==============================================================
        # # MCE
        # # ==============================================================
        # print('MCE')
        # tab_lambda_MCE = [0.0001, 0.001, 0.01, 0.1]
        # ResultsMCE = np.zeros((len(tab_lambda_MCE), D))
        # CPUTIME_MCE = np.zeros((len(tab_lambda_MCE), 1))
        # Iterations_MCE = np.zeros((len(tab_lambda_MCE), 1))
        # v_init = np.random.rand(D, 1)
        # y_init = np.random.rand(D, 1)
        
        # savemat(dossier_snr/'Tab_Lambda_MCE.mat', {'tab_lambda_MCE': tab_lambda_MCE})
        # savemat(dossier_snr/'V_Y_INIT_MCE.mat', {'v_init': v_init, 'y_init': y_init})
        
        # for nb_lambda, current_lambda in enumerate(tab_lambda_MCE):
        #     tStart = time.perf_counter()
        #     R, iterStop = MCE(X_Avg, G, nb_iterations_max_SO, current_lambda, v_init, y_init)
            
        #     ResultsMCE[nb_lambda, :] = R.flatten() # S'assure que le vecteur rentre bien dans la ligne
        #     Iterations_MCE[nb_lambda, 0] = iterStop
        #     CPUTIME_MCE[nb_lambda, 0] = time.perf_counter() - tStart
            
        #     savemat(dossier_snr/'Results_MCE.mat', {'ResultsMCE': ResultsMCE})
        #     savemat(dossier_snr/'CPUTIME_MCE.mat', {'CPUTIME_MCE': CPUTIME_MCE})
        #     savemat(dossier_snr/'ITER_MCE.mat', {'Iterations_MCE': Iterations_MCE})