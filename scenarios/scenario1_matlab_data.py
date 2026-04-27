# =====================================================================
# Scenario 1 - Python version
# 
# Matlab version : C. JOUD 2025
# Python version : J. BORNERT 2026
#
# Localization of two epileptic sources with SNR variation (no correlation)
# (data generation is done using matlab scripts)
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
from scipy.io import savemat, loadmat
import mat73

from src.MUSIC_classic.MUSIC2 import MUSIC_2
from src.MUSIC_classic.MUSIC4 import MUSIC_4
from src.SOS_MUSIC.sos_music_2 import DefSOSMUSICOrder2
from src.SOS_MUSIC.sos_music_4 import DefSOSMUSICOrder4
# from src.others.mce import <nom de la fonction>

# =====================================================================
# CONFIGURATION DES CHEMINS
# =====================================================================
cheminsrc = Pathname / 'src'
cheminResults = Pathname / 'Results' / 'scenario1_TEST_MATLAB' 

# LE NOUVEAU CHEMIN VERS TES DONNÉES MATLAB
chemindata_matlab = Path(r"C:/Users/Dell/Documents/Jean-Eudes/music_python/data/test_data_matlab")

# =====================================================================
# PARAMÈTRES FIXES
# =====================================================================
nb_iterations_max_SO = 1500       # Iterations ISTA SO
nb_iterations_max_FO = 1000       # Iterations ISTA FO
P = 2                             # 2 sources a priori
Correlation = 0                   # Si correlation entre les sources -> mettre 1 sinon 0
Plage_SNR = np.arange(-35, 20, 5) # Plage SNR de -35 à 15 (20 exclu)
D = 8000                          # Numbers of dipoles
Nb_real_total = 3                 # 3 realisations 

# =====================================================================
# BOUCLE PRINCIPALE
# =====================================================================
for nb_real in range(1, Nb_real_total + 1):
    
    dossier_source_real = chemindata_matlab / f'Realisation{nb_real}'
    dossier_result_real = cheminResults / f'Realisation{nb_real}'
    dossier_result_real.mkdir(parents=True, exist_ok=True)
    
    print(f"\n=================== RÉALISATION {nb_real} ===================")
    
    # 1. Chargement de la matrice de Gain G depuis les données MATLAB
    # (loadmat renvoie un dictionnaire, on extrait directement la clé 'G')
    fichier_G = dossier_source_real / 'G.mat'
    try:
        G = mat73.loadmat(fichier_G)['G']
    except TypeError:
        # Fallback de sécurité au cas où ce soit un vieux .mat
        G = loadmat(fichier_G)['G']
        
    
    CPUTIMEMUSIC = np.zeros((2, 1))
    
    # =================================================================
    # BOUCLE SNR
    # =================================================================
    for nb_SNR in range(len(Plage_SNR)):
        
        dossier_source_snr = dossier_source_real / f'SNR{nb_SNR + 1}'
        dossier_result_snr = dossier_result_real / f'SNR{nb_SNR + 1}'
        dossier_result_snr.mkdir(parents=True, exist_ok=True)
        
        print(f"--- Traitement SNR index {nb_SNR + 1} ({Plage_SNR[nb_SNR]} dB) ---")
        
        # 2. Chargement du signal EEG bruité X depuis MATLAB
        fichier_X = dossier_source_snr / 'X.mat'
        if not fichier_X.exists():
            print(f"ATTENTION : Fichier {fichier_X} introuvable.")
            continue
            
        try:
            X = mat73.loadmat(fichier_X)['X']
        except TypeError:
            X = loadmat(fichier_X)['X']
        
        # ==============================================================
        # MÉTHODES MUSIC CLASSIQUES
        # ==============================================================
        print('-> MUSIC 2')
        tStart = time.perf_counter() 
        _, _, spectre2 = MUSIC_2(X, G, P)
        CPUTIMEMUSIC[0, 0] = time.perf_counter() - tStart
        savemat(dossier_result_snr / 'ResultsMUSIC2.mat', {'spectre2': spectre2})
        
        print('-> MUSIC 4')
        tStart = time.perf_counter()
        _, spectre4 = MUSIC_4(X, G, P)
        CPUTIMEMUSIC[1, 0] = time.perf_counter() - tStart
        savemat(dossier_result_snr / 'ResultsMUSIC4.mat', {'spectre4': spectre4})
        savemat(dossier_result_snr / 'CPUTIMEMUSIC2et4.mat', {'CPUTIMEMUSIC': CPUTIMEMUSIC})

        # ==============================================================
        # MÉTHODES MUSIC AVEC SOS
        # ==============================================================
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
        print('-> SOS MUSIC SO')
        tStart = time.perf_counter()
        _, cc, nbIterSO, LSO, VOSO, FcoutSO = DefSOSMUSICOrder2(P, X, G, nb_iterations_max_SO, Correlation)
        CPUTIMESO = time.perf_counter() - tStart
        
        ResultsSOSMUSICSO[:, :P] = cc
        IterationsNotesSO[:P, 0] = nbIterSO
        v0SO[:, :P] = VOSO
        LambdaSO[:, 0] = LSO
        
        savemat(dossier_result_snr / 'ResultsSOSMUSICSOmultinit.mat', {'ResultsSOSMUSICSO': ResultsSOSMUSICSO})
        savemat(dossier_result_snr / 'VINITSOSMUSICSO.mat', {'v0SO': v0SO})
        savemat(dossier_result_snr / 'FcoutSO.mat', {'FcoutSO': FcoutSO})
        
        # ==============================================================
        # SOS MUSIC FO
        # ==============================================================
        print('-> SOS MUSIC FO')
        tStart = time.perf_counter()
        _, cc, nbIterFO, LFO, VOFO, FcoutFO = DefSOSMUSICOrder4(P, X, G, nb_iterations_max_FO, Correlation)
        CPUTIMEFO = time.perf_counter() - tStart
        
        ResultsSOSMUSICFO[:, :P] = cc
        IterationsNotesFO[:P, 0] = nbIterFO
        LambdaFO[:, 0] = LFO
        v0FO[:, :P] = VOFO
        
        savemat(dossier_result_snr / 'ResultsSOSMUSICFOmultinit.mat', {'ResultsSOSMUSICFO': ResultsSOSMUSICFO})
        savemat(dossier_result_snr / 'FcoutFO.mat', {'FcoutFO': FcoutFO})
        savemat(dossier_result_snr / 'VINITSOSMUSICFO.mat', {'v0FO': v0FO})
        
        # Save comparaison Results
        savemat(dossier_result_snr / 'IterationsNotes2et4SOSMUSIC.mat', {'IterationsNotesSO': IterationsNotesSO, 'IterationsNotesFO': IterationsNotesFO})
        savemat(dossier_result_snr / 'CPUTIMES2et4SOSMUSIC.mat', {'CPUTIMESO': CPUTIMESO, 'CPUTIMEFO': CPUTIMEFO})
        savemat(dossier_result_snr / 'Lambdas2et4SOSMUSIC.mat', {'LambdaSO': LambdaSO, 'LambdaFO': LambdaFO})