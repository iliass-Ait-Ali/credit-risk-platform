# 🛠️ Commandes Utiles pour le Projet

## 📦 Installation et Configuration

```powershell
# Créer l'environnement virtuel
python -m venv venv

# Activer l'environnement (Windows PowerShell)
.\venv\Scripts\activate

# Activer l'environnement (Windows CMD)
venv\Scripts\activate.bat

# Installer les dépendances
pip install -r requirements.txt

# Vérifier l'installation
pip list

# Mettre à jour pip
python -m pip install --upgrade pip
```

---

## 📓 Jupyter Notebook

```powershell
# Lancer Jupyter Notebook
jupyter notebook

# Lancer Jupyter Lab (interface moderne)
jupyter lab

# Lancer un notebook spécifique
jupyter notebook notebooks/01_EDA.ipynb

# Convertir notebook en Python
jupyter nbconvert --to python notebooks/01_EDA.ipynb

# Convertir notebook en HTML
jupyter nbconvert --to html notebooks/01_EDA.ipynb

# Convertir notebook en PDF (nécessite LaTeX)
jupyter nbconvert --to pdf notebooks/01_EDA.ipynb
```

---

## 🐍 Python Interactif

```powershell
# Lancer Python interactif
python

# Lancer IPython (meilleure interface)
ipython

# Exécuter un script
python src/data_processing.py

# Exécuter avec profiling
python -m cProfile src/modeling.py
```

---

## 📊 Exemples d'Utilisation des Modules

### Test rapide des modules
```powershell
# Tester le module data_processing
python -c "from src.data_processing import DataLoader; print('✅ DataLoader OK')"

# Tester tous les modules
python -c "from src import data_processing, feature_engineering, modeling, evaluation, visualization; print('✅ Tous les modules OK')"
```

---

## 🔍 Exploration Rapide des Données

```powershell
# Afficher les premières lignes
python -c "import pandas as pd; df = pd.read_csv('data/raw/application_train.csv'); print(df.head())"

# Afficher les dimensions
python -c "import pandas as pd; df = pd.read_csv('data/raw/application_train.csv'); print(f'Shape: {df.shape}')"

# Afficher les colonnes
python -c "import pandas as pd; df = pd.read_csv('data/raw/application_train.csv'); print(df.columns.tolist())"

# Informations sur le dataset
python -c "import pandas as pd; df = pd.read_csv('data/raw/application_train.csv'); df.info()"
```

---

## 🧹 Nettoyage

```powershell
# Supprimer les fichiers __pycache__
Get-ChildItem -Path . -Recurse -Filter "__pycache__" | Remove-Item -Recurse -Force

# Supprimer les checkpoints Jupyter
Get-ChildItem -Path . -Recurse -Filter ".ipynb_checkpoints" | Remove-Item -Recurse -Force

# Nettoyer tous les fichiers temporaires
Get-ChildItem -Path . -Recurse -Include "*.pyc","*.pyo" | Remove-Item -Force
```

---

## 📦 Git (si vous versionnez)

```powershell
# Initialiser Git
git init

# Ajouter tous les fichiers (sauf .gitignore)
git add .

# Commit initial
git commit -m "Initial commit: Credit Risk ML Project"

# Créer une branche pour développement
git checkout -b development

# Voir le statut
git status

# Voir l'historique
git log --oneline --graph

# Créer un tag de version
git tag -a v1.0 -m "Version 1.0 - Initial release"
```

---

## 🔬 Tests et Validation

```powershell
# Installer pytest (si pas déjà fait)
pip install pytest

# Créer des tests unitaires (exemple)
# tests/test_data_processing.py

# Exécuter les tests
pytest tests/

# Exécuter avec coverage
pytest --cov=src tests/
```

---

## 📈 Performance et Profilage

```powershell
# Profiler un script
python -m cProfile -o profile_output.prof src/modeling.py

# Visualiser le profiling
python -m pstats profile_output.prof

# Mesurer le temps d'exécution
Measure-Command { python src/modeling.py }

# Utiliser memory_profiler
pip install memory_profiler
python -m memory_profiler src/data_processing.py
```

---

## 🖥️ Variables d'Environnement

```powershell
# Définir une variable d'environnement (session)
$env:RANDOM_STATE = "42"

# Définir de façon permanente (Windows)
[System.Environment]::SetEnvironmentVariable('RANDOM_STATE', '42', 'User')

# Utiliser un fichier .env
pip install python-dotenv
# Créer .env avec: RANDOM_STATE=42
```

---

## 📊 Visualisation Rapide

```powershell
# Générer un rapport pandas profiling
pip install pandas-profiling
python -c "import pandas as pd; from pandas_profiling import ProfileReport; df = pd.read_csv('data/raw/application_train.csv'); profile = ProfileReport(df); profile.to_file('reports/profiling_report.html')"
```

---

## 🚀 Workflows Typiques

### Workflow 1: Exploration Initiale
```powershell
# 1. Activer l'environnement
.\venv\Scripts\activate

# 2. Lancer Jupyter
jupyter notebook

# 3. Ouvrir 01_EDA.ipynb et exécuter
```

### Workflow 2: Test de Module
```powershell
# 1. Activer l'environnement
.\venv\Scripts\activate

# 2. Lancer Python interactif
ipython

# 3. Importer et tester
# >>> from src.data_processing import DataLoader
# >>> loader = DataLoader('data/raw')
# >>> df = loader.load_application_data()
```

### Workflow 3: Entraînement de Modèle
```powershell
# 1. Activer l'environnement
.\venv\Scripts\activate

# 2. Créer un script d'entraînement (train.py)
# 3. Exécuter
python train.py

# 4. Vérifier les résultats
ls models/
ls reports/figures/
```

---

## 🔧 Dépannage

### Problème: Module non trouvé
```powershell
# Solution 1: Réinstaller
pip install -r requirements.txt --force-reinstall

# Solution 2: Ajouter au PYTHONPATH
$env:PYTHONPATH = "."
```

### Problème: Kernel Jupyter pas trouvé
```powershell
# Installer ipykernel
pip install ipykernel

# Créer le kernel
python -m ipykernel install --user --name=credit_risk --display-name="Credit Risk ML"
```

### Problème: Mémoire insuffisante
```powershell
# Lire les données par chunks
# df = pd.read_csv('data.csv', chunksize=10000)
```

---

## 📚 Ressources et Documentation

```powershell
# Ouvrir la documentation locale
start PROJECT_SUMMARY.md
start QUICKSTART.md
start README.md

# Générer documentation Sphinx (si installé)
sphinx-build -b html docs/ docs/_build/
```

---

## ⚡ Raccourcis Pratiques

```powershell
# Alias PowerShell (ajouter à $PROFILE)
function jnb { jupyter notebook }
function jlab { jupyter lab }
function activate { .\venv\Scripts\activate }
function nb { jupyter notebook notebooks/01_EDA.ipynb }

# Recharger le profil
. $PROFILE
```

---

**💡 Astuce:** Gardez ce fichier ouvert pendant votre travail pour un accès rapide aux commandes !
