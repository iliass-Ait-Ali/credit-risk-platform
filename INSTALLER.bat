@echo off
echo ============================================
echo  Installation du Projet Credit Risk ML
echo ============================================
echo.

REM Vérifier si Python est installé
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERREUR] Python n'est pas installe!
    echo Telechargez Python depuis: https://www.python.org/downloads/
    pause
    exit /b 1
)

echo [1/4] Creation de l'environnement virtuel...
python -m venv .venv

echo [2/4] Activation de l'environnement...
call .venv\Scripts\activate.bat

echo [3/4] Mise a jour de pip...
python -m pip install --upgrade pip

echo [4/4] Installation des dependances...
pip install -r requirements_share.txt

echo.
echo ============================================
echo  Installation terminee avec succes!
echo ============================================
echo.
echo Pour activer l'environnement:
echo   .venv\Scripts\activate
echo.
echo Pour lancer Jupyter:
echo   jupyter notebook
echo.
echo Ou ouvrir VS Code et lancer les notebooks.
echo.
pause
