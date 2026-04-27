# MUSIC_python



## Setup 
Open anaconda prompt
Type in the command : 
``` Powershell
conda create --name for_music python=3.10 numpy scipy numba matplotlib pyvista -y
```
Now navigate to the src folder
```powershell
cd <path_to_the_folder>/MUSIC_python
```
Type in the command : 
```powershell
conda activate for_music
```

Whenever you want to re-access the env, just type in : 
```powershell
conda activate for_music
```

Add folder "results" and subfolder "scenario1" in the main folder

Then, run the command : 
```powershell
python scenarios/scenario1
```