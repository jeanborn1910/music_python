# =====================================================================
# data loaders
# Matlab version : C. JOUD 2025
# Python version : J. BORNERT 2026
#
# READ FUNCTIONS (I/O) AND TOOLS
# =====================================================================

# =====================================================================
# Imports
# =====================================================================
import numpy as np
import os
import re

def load_mesh(filename):
    """
    Lit le fichier .vtk avec PyVista (Support natif du format POLYDATA).
    Imite la structure MATLAB en retournant un objet avec mesh.v et mesh.f.
    """
    import pyvista as pv
    import os
    
    _, ext = os.path.splitext(filename)
    ext = ext.lower()
    
    if ext != '.vtk':
        raise ValueError(f"Format non supporté par ce lecteur: {ext}")
        
    try:
        # 1. PyVista lit le fichier VTK sans aucun problème
        polydata = pv.read(filename)
        
        # 2. On extrait les coordonnées géométriques (vertices)
        vertices = polydata.points
        
        # 3. On extrait les triangles (faces)
        faces_plates = polydata.faces
        faces = faces_plates.reshape(-1, 4)[:, 1:]
        
        # 4. On crée une petite classe vide pour imiter la "structure" MATLAB (mesh.v, mesh.f)
        class MatlabMesh:
            pass
            
        mesh = MatlabMesh()
        mesh.v = vertices
        mesh.f = faces
        mesh.vpf = 3
        
        return mesh
        
    except Exception as e:
        raise ValueError(f"Erreur lors de la lecture PyVista du maillage {filename}. Détail: {e}")


def load_patchid(filename):
    """
    Traduction de load_patchid.m
    Lit le fichier, extrait la taille et les indices du patch avec des Regex.
    """
    with open(filename, 'r') as f:
        content = f.read()
        
    # Séparation par ':' comme dans le MATLAB
    inter = content.split(':')
    
    # Récupération de la taille (avant-dernière section)
    # re.search('\d+', ...) trouve la première suite de chiffres
    size_patch_match = re.search(r'\d+', inter[-2])
    size_patch = int(size_patch_match.group())
    
    # Récupération des IDs du patch (dernière section)
    patch_str = inter[-1].split()
    patch_id = np.unique(np.array(patch_str, dtype=int))
    
    if size_patch != len(patch_id):
        raise ValueError('Something went wrong when reading patch file (size mismatch)')
        
    return patch_id


def normalize_dynamics(S, baseline=None):
    """
    Traduction de normalize_dynamics.m
    Normalise le bruit de fond (background) entre -1 et 1
    """
    P, K = S.shape
    
    if baseline is None:
        baseline = np.ones((P, K))
        
    # max(abs(S.*baseline), [], 2)
    # keepdims=True est crucial pour pouvoir diviser la matrice correctement ensuite
    ref = np.max(np.abs(S * baseline), axis=1, keepdims=True)
    
    # Sécurité pour éviter la division par zéro
    ref[ref == 0] = 1.0 
    
    Snorm = S / ref
    return Snorm


def rm_red(v):
    """
    Traduction de rm_red.m (Supprime les redondances)
    En MATLAB, le code préservait l'ordre d'apparition. 
    Ici on utilise np.unique qui fait le même travail mais trie le tableau.
    """
    return np.unique(v)


def load_class_vertex(filename):
    """
    Traduction de load_class_vertex.m
    """
    # En MATLAB, cela renvoyait une structure C avec C.data et C.filename.
    # Pour s'adapter à ton data_generators.py, on renvoie directement l'array.
    return np.loadtxt(filename, dtype=float)


def load_des(filename):
    """
    Traduction de load_des.m
    Parseur robuste pour lire le fichier descripteur d'Amadeus.
    """
    des = {
        'patient': '', 'date': '', 'time': '', 'extractedFrom': '',
        'samplingfreq': 0, 'nbsegments': 0, 'nbsamples': 0,
        'segmentsize': 0, 'segmentInitialTimes': 0.0,
        'nbchannels': 0, 'channelnames': []
    }
    
    if not os.path.exists(filename):
        return des

    with open(filename, 'r') as f:
        lines = f.readlines()

    # Lecture robuste: au lieu de compter exactement les lignes, on cherche les tags [nom]
    for line in lines:
        line = line.strip()
        if not line or not line.startswith('['):
            continue
            
        parts = line.split(']', 1)
        if len(parts) == 2:
            tag = parts[0][1:].strip() # Extrait 'nbsamples' de '[nbsamples]'
            val = parts[1].strip()
            
            if tag in ['patient', 'date', 'time', 'extractedFrom']:
                des[tag] = val
            elif tag in ['samplingfreq', 'nbsegments', 'nbsamples', 'segmentsize', 'nbchannels']:
                try: 
                    des[tag] = int(val.split()[0])
                except ValueError: 
                    pass
            elif tag == 'segmentInitialTimes':
                try: 
                    des[tag] = float(val.split()[0])
                except ValueError: 
                    pass

    return des


def load_gain(filename):
    _, ext = os.path.splitext(filename)
    ext = ext.lower()
    
    if ext == '.bin':
        data = np.fromfile(filename, dtype=np.float64)
        print("ATTENTION: Le gain .bin a été lu en 1D. Un reshape est sûrement nécessaire.")
        return data
        
    elif ext in ['.asc', '.gain']:
        try:
            matrix = np.loadtxt(filename)
        except ValueError:
            with open(filename, 'r') as f:
                lines = f.readlines()
                
            data = []
            for line in lines:
                parts = line.strip().split()
                if not parts: 
                    continue
                
                try:
                    float(parts[-1])
                    float(parts[-2])
                    
                    row = []
                    for p in parts:
                        try:
                            row.append(float(p))
                        except ValueError:
                            pass
                            
                    if row:
                        data.append(row)
                except ValueError:
                    continue
            
            matrix = np.array(data)
            
        if matrix.shape[0] > matrix.shape[1]:
            matrix = matrix.T
        
        return matrix

    else:
        raise ValueError(f"Format de fichier non supporté : {filename}")


def load_src(dyn_file, arg2=None, mode_dyn=1, range_limit=None):
    """
    Lit un fichier binaire (.bin) et utilise son fichier (.des) pour le redimensionner.
    """
    # 1. Lecture brute du fichier binaire en 1D
    data_1d = np.fromfile(dyn_file, dtype=np.float32)
    
    # 2. Chercher le fichier .des correspondant pour avoir les dimensions
    base_name, _ = os.path.splitext(dyn_file)
    des_file = f"{base_name}.des"
    
    if os.path.exists(des_file):
        des = load_des(des_file)
        nb_channels = des.get('nbchannels', 0)
        nb_samples = des.get('nbsamples', 0)
        
        # Vérification de sécurité
        if nb_channels > 0 and nb_samples > 0:
            # En MATLAB, les données lues avec fread(..., [lignes, colonnes]) 
            # sont rangées en ordre 'Fortran' (colonne par colonne).
            try:
                data = data_1d.reshape((nb_channels, nb_samples), order='F')
            except ValueError:
                # Si la taille ne correspond pas, on laisse en 1D pour l'instant
                print(f"ATTENTION: Impossible de reshape {dyn_file} avec {nb_channels}x{nb_samples}.")
                data = data_1d
        else:
            data = data_1d
    else:
        # S'il n'y a pas de fichier .des, on est bloqué en 1D
        print(f"ATTENTION: Aucun fichier .des trouvé pour {dyn_file}. Données laissées en 1D.")
        data = data_1d

    # 3. Application du filtre de plage (range_limit) si demandé
    if range_limit is not None and data.ndim == 2:
        start_idx = int(range_limit[0])
        end_idx = int(range_limit[1])
        data = data[:, start_idx:end_idx]
        
    return data