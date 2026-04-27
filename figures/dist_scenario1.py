# =====================================================================
# Figure for scenario 1
# J. BORNERT 2026
#
# Functions used to display euclidian distance between GT and estimated 
# truth for each SNR (-35 dB --> 15 dB) 
# We compute the mean for each realisation of the same SNR
# =====================================================================

# =====================================================================
# Imports
# =====================================================================
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.io import loadmat
import sys

Pathname = Path(__file__).resolve().parent.parent
sys.path.append(str(Pathname))

# Si tu as une fonction load_mesh dans tes utilitaires, importe-la :
from src.utils.data_loaders import load_mesh

# =====================================================================
# VARIABLES ET CHEMINS
# =====================================================================
P = 2
nb_real = 3
snr_suite = np.arange(-35, 20, 5)
nb_snr = len(snr_suite)

data_path = Path(r"C:\Users\Dell\Documents\Jean-Eudes\music_python\data")
result_path = Path(r"C:\Users\Dell\Documents\Jean-Eudes\music_python\results\scenario1_TEST_MATLAB")

# =====================================================================
# CHARGEMENT DU MAILLAGE (Mesh)
# =====================================================================
mesh_path = data_path / "SimulEEG" / "mesh" / "MFM_cortex_8000V_iso2mesh.vtk"

mesh_data = load_mesh(mesh_path)

if isinstance(mesh_data, dict):
    v = mesh_data['v']
else:
    v = mesh_data.v


# =====================================================================
# TABLEAUX DE SORTIE
# =====================================================================
distances_2MUSIC    = np.zeros((nb_real, nb_snr))
distances_4MUSIC    = np.zeros((nb_real, nb_snr))
distances_2SOSMUSIC = np.zeros((nb_real, nb_snr))
distances_4SOSMUSIC = np.zeros((nb_real, nb_snr))

# =====================================================================
# BOUCLE DE CALCUL DES DISTANCES
# =====================================================================
for i in range(1, nb_real + 1):
    # Lecture des indices Vérité Terrain (Ground Truth)
    gt_file = data_path / "IndexesGroundTruth" / f"Indices_{i}.txt"
    
    # MATLAB est 1-based, Python est 0-based : on retire 1 !
    gt_indices = np.loadtxt(gt_file, dtype=int) - 1 
    gt_positions = v[gt_indices, :]
    
    for j, snr in enumerate(snr_suite):
        dossier_snr = result_path / f"Realisation{i}" / f"SNR{j+1}"
        
        # --- 2-MUSIC ---
        spectre2 = loadmat(dossier_snr / "ResultsMUSIC2.mat")['spectre2'].flatten()
        indices_2m = np.argsort(spectre2)[-P:][::-1] # maxk(spectre, P)
        positions_2m = v[indices_2m, :]
        dist_dir = np.mean(np.linalg.norm(gt_positions - positions_2m, axis=1))
        dist_cro = np.mean(np.linalg.norm(gt_positions - positions_2m[::-1], axis=1))
        distances_2MUSIC[i-1, j] = min(dist_dir, dist_cro)
        
        # --- 4-MUSIC ---
        spectre4 = loadmat(dossier_snr / "ResultsMUSIC4.mat")['spectre4'].flatten()
        indices_4m = np.argsort(spectre4)[-P:][::-1]
        positions_4m = v[indices_4m, :]
        dist_dir = np.mean(np.linalg.norm(gt_positions - positions_4m, axis=1))
        dist_cro = np.mean(np.linalg.norm(gt_positions - positions_4m[::-1], axis=1))
        distances_4MUSIC[i-1, j] = min(dist_dir, dist_cro)

        # --- 2-SOS-MUSIC ---
        spectre_sos2 = loadmat(dossier_snr / "ResultsSOSMUSICSOmultinit.mat")['ResultsSOSMUSICSO']
        # argmax sur l'axe 0 correspond au [~, indices] = max(spectre) de MATLAB
        indices_s2 = np.argmax(np.abs(spectre_sos2), axis=0) 
        positions_s2 = v[indices_s2, :]
        dist_dir = np.mean(np.linalg.norm(gt_positions - positions_s2, axis=1))
        dist_cro = np.mean(np.linalg.norm(gt_positions - positions_s2[::-1], axis=1))
        distances_2SOSMUSIC[i-1, j] = min(dist_dir, dist_cro)
        
        # --- 4-SOS-MUSIC ---
        spectre_sos4 = loadmat(dossier_snr / "ResultsSOSMUSICFOmultinit.mat")['ResultsSOSMUSICFO']
        indices_s4 = np.argmax(np.abs(spectre_sos4), axis=0)
        positions_s4 = v[indices_s4, :]
        dist_dir = np.mean(np.linalg.norm(gt_positions - positions_s4, axis=1))
        dist_cro = np.mean(np.linalg.norm(gt_positions - positions_s4[::-1], axis=1))
        distances_4SOSMUSIC[i-1, j] = min(dist_dir, dist_cro)

# =====================================================================
# CALCUL DES MOYENNES
# =====================================================================
d2_mean = np.mean(distances_2MUSIC, axis=0)
d4_mean = np.mean(distances_4MUSIC, axis=0)
dsos2_mean = np.mean(distances_2SOSMUSIC, axis=0)
dsos4_mean = np.mean(distances_4SOSMUSIC, axis=0)

# =====================================================================
# AFFICHAGE DE LA FIGURE
# =====================================================================
plt.figure(figsize=(10, 6), facecolor='white')

plt.plot(snr_suite, d2_mean, '--o', color='#0066B2', linewidth=3, label='MUSIC 2')
plt.plot(snr_suite, d4_mean, '--s', color='#CC3319', linewidth=2, markerfacecolor='#CC3319', label='MUSIC 4')
plt.plot(snr_suite, dsos2_mean, ':d', color='#E5B219', linewidth=2, markerfacecolor='#E5B219', markersize=8, label='SOS MUSIC 2')
plt.plot(snr_suite, dsos4_mean, '-.^', color='#801A80', linewidth=2, markerfacecolor='#801A80', markersize=8, label='SOS MUSIC 4')

plt.xlabel('SNR (dB)', fontsize=12)
plt.ylabel('Distance euclidienne médiane [mm]', fontsize=12)
plt.xlim(min(snr_suite), max(snr_suite))
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend(loc='best', fontsize=11)

plt.tight_layout()
plt.show()