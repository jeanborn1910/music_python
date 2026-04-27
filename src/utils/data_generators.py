# =====================================================================
# Data generators
# Matlab version : C. JOUD 2025
# Python version : J. BORNERT 2026
#
# This code has functions used to generate EEG data
# =====================================================================

import numpy as np
from pathlib import Path

from src.utils.data_loaders import load_mesh, load_gain, load_class_vertex, load_patchid, rm_red, load_src, normalize_dynamics, load_des

def SelectionIndicesParReal(pathFichier, P):
    """
    Lit les indices dans un fichier texte.
    """
    data = np.loadtxt(pathFichier, dtype=int)
    
    if P == 1:
        Indice = np.atleast_1d(data)
    else:
        if data.ndim > 1:
            Indice = data[:, 0]
        else:
            Indice = np.atleast_1d(data)
            
    return Indice

def GenererXsXbfor1ou2sources(P, namefich_G, name_mesh, ind_Source, nb_realisation, pathSimulEEG):
    """
    Genere des sources decorellees non etendues, 1 ou 2 patchs a une source.
    """
    pathSimulEEG = Path(pathSimulEEG)
    
    if P == 1:
        patch_files = [pathSimulEEG / 'SimulEEG' / 'patch' / f'Patch1dipole{ind_Source[0]}.txt']
        dyn_files = [pathSimulEEG / 'SimulEEG' / 'dyn-pointes' / '500pop_10s_512Hz_x3.bin']
    else: # P == 2
        patch_files = [
            pathSimulEEG / 'SimulEEG' / 'patch' / f'Patch1dipole{ind_Source[0]}.txt',
            pathSimulEEG / 'SimulEEG' / 'patch' / f'Patch1dipole{ind_Source[1]}.txt'
        ]
        dyn_files = [
            pathSimulEEG / 'SimulEEG' / 'dyn-pointes' / '500pop_10s_512Hz_x3.bin',
            pathSimulEEG / 'SimulEEG' / 'dyn-pointes' / '500pop_10s_512Hz_x3.bin'
        ]
        
    mesh_file = name_mesh
    gain_file = namefich_G
    class_file = pathSimulEEG / 'SimulEEG' / 'clas' / 'cortex8000V_clustering_1000.clas'
    bkg_file = pathSimulEEG / 'SimulEEG' / 'dyn-bkg' / 'bkg_1000pop_10s_512hz_x2.36.bin'

    NumActivity = nb_realisation
    mode_dyn = 1
    mode_bkg = 1
    
    normalize_bkg = 0
    normalize_dyn = 0
    
    mesh = load_mesh(mesh_file)
    G_data = load_gain(gain_file)
    
    # G_data.shape = (N, n_F)
    N, n_F = G_data.shape
    
    if not class_file.exists():
        class_data = np.ones(n_F, dtype=int)
    else:
        class_data = load_class_vertex(class_file)
        
    dyn_files_ell = []
    if P == 1:
        base_name = str(dyn_files[0])[:-4]
        dyn_files_ell.append(f"{base_name}_{NumActivity}.bin")
        bkg_file_ell = f"{str(bkg_file)[:-4]}_{NumActivity}.bin" if bkg_file else None
        
    elif P == 2:
        base_name = str(dyn_files[0])[:-4]
        if nb_realisation <= 19:
            dyn_files_ell.append(f"{base_name}_{NumActivity}.bin")
            dyn_files_ell.append(f"{base_name}_{NumActivity + 1}.bin")
        else:
            dyn_files_ell.append(f"{base_name}_{NumActivity}.bin")
            dyn_files_ell.append(f"{base_name}_{NumActivity - 5}.bin")
            
        bkg_file_ell = f"{str(bkg_file)[:-4]}_{NumActivity}.bin" if bkg_file else None

    LengthPatchFiles = len(patch_files)
    X_cell = [None] * LengthPatchFiles
    patch_cell = [None] * LengthPatchFiles
    S_cell = [None] * LengthPatchFiles
    As_cell = [None] * LengthPatchFiles
    Pics = np.zeros((P, 1))
    
    patch_total = []

    for p in range(LengthPatchFiles):
        patch_courant = load_patchid(patch_files[p])
        patch_cell[p] = rm_red(patch_courant)

        patch_cell[p] = patch_cell[p] - 1 
        
        patch_total.extend(patch_cell[p])
        S_cell[p] = load_src(dyn_files_ell[p], None, mode_dyn)
        
    patch_total = np.array(patch_total)

    K = S_cell[0].shape[1]
    Xs = np.zeros((N, K))
    S_corr = np.zeros((P, K))
    
    for p in range(P):
        if normalize_dyn:
            S_cell[p] = normalize_dynamics(S_cell[p], None)
            
        As_cell[p] = G_data[:, patch_cell[p]]
        len_patch = len(patch_cell[p])
        X_cell[p] = As_cell[p] @ S_cell[p][:len_patch, :]
        
        Pics[p, 0] = np.max(X_cell[p])
        S_corr[p, :] = S_cell[p][:len_patch, :]
        Xs = Xs + X_cell[p]
        
    S = S_cell
        
    if bkg_file_ell:
        noise_mask = np.ones(n_F, dtype=bool)
        noise_mask[patch_total] = False
        noise = np.where(noise_mask)[0]
        
        noise_class = class_data[noise]
        
        classes_uniques = np.unique(noise_class)
        Nclass = len(classes_uniques)
        A_red = np.zeros((N, Nclass))
        
        for n, c in enumerate(classes_uniques):
            idx_in_noise = np.where(noise_class == c)[0]
            real_cols = noise[idx_in_noise]
            A_red[:, n] = np.sum(G_data[:, real_cols], axis=1)

        des = load_des(f"{str(bkg_file)[:-4]}.des")
        Kb = des['nbsamples']
        Kmax = Kb
        
        Xb = np.zeros((N, Kb))
        nbseg = int(np.ceil(Kb / Kmax))
        
        for n in range(nbseg):
            start_idx = n * Kmax
            end_idx = min((n + 1) * Kmax, Kb)
            
            B = load_src(bkg_file_ell, None, mode_bkg, [start_idx, end_idx])
            fact = int(np.ceil(Nclass / B.shape[0]))
            
            vec = np.tile(np.arange(B.shape[0]), fact)[:Nclass]
            
            if normalize_bkg:
                B[vec, :] = normalize_dynamics(B[vec, :])
                
            Xb[:, start_idx:end_idx] = A_red @ B[vec, :]
            
    else:
        Xb = np.zeros((N, K))
        
    return Xs, Xb, G_data, mesh, S, Pics


def GenererEEGNoisefromXsXb(Xs, Xb, SNR):
    """
    Sommer et bruiter le signal en fonction d'un SNR (en dB).
    """
    norm_Xs = np.linalg.norm(Xs, ord='fro')
    norm_Xb = np.linalg.norm(Xb, ord='fro')
    
    SigmaB = (10 ** (-SNR / 20.0)) * (norm_Xs / norm_Xb)
    
    K = min(Xs.shape[1], Xb.shape[1])
    
    X = Xs[:, :K] + SigmaB * Xb[:, :K]
    
    return X