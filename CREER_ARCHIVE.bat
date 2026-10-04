@echo off
echo ============================================
echo  Creation Archive Projet Credit Risk ML
echo ============================================
echo.

set PROJECT_NAME=CreditRisk_ML_Project

echo Choisir le type d'archive:
echo.
echo [1] Version LEGERE (~50 MB)
echo     - Notebooks + Code + Config
echo     - Sans donnees (telecharger Kaggle)
echo.
echo [2] Version COMPLETE SANS RAW (~200 MB)  
echo     - Notebooks + Code + Modeles + Processed data
echo     - Sans donnees brutes Kaggle
echo.
echo [3] Version COMPLETE (~5 GB)
echo     - TOUT inclus (donnees Kaggle incluses)
echo.

set /p choice=Entrer votre choix (1, 2 ou 3): 

if "%choice%"=="1" goto LIGHT
if "%choice%"=="2" goto MEDIUM  
if "%choice%"=="3" goto FULL
goto END

:LIGHT
echo.
echo Creation de l'archive LEGERE...
powershell -Command "Compress-Archive -Force -Path 'notebooks', 'src', 'requirements_share.txt', 'GUIDE_INSTALLATION.md', 'INSTALLER.bat', 'install.sh', 'README.md', 'config.py', '.gitignore' -DestinationPath '%PROJECT_NAME%_Light.zip'"
echo.
echo Archive creee: %PROJECT_NAME%_Light.zip
echo Taille estimee: ~50 MB
echo.
echo NOTE: Ton camarade devra telecharger les donnees depuis Kaggle
goto END

:MEDIUM
echo.
echo Creation de l'archive MOYENNE...
powershell -Command "$items = @('notebooks', 'src', 'models', 'reports', 'data\processed', 'data\features', 'requirements_share.txt', 'GUIDE_INSTALLATION.md', 'INSTALLER.bat', 'install.sh', 'README.md', 'config.py', '.gitignore'); Compress-Archive -Force -Path $items -DestinationPath '%PROJECT_NAME%_Medium.zip'"
echo.
echo Archive creee: %PROJECT_NAME%_Medium.zip  
echo Taille estimee: ~200 MB
echo.
echo NOTE: Ton camarade devra telecharger les donnees BRUTES depuis Kaggle
echo       mais les donnees preprocessed sont incluses
goto END

:FULL
echo.
echo Creation de l'archive COMPLETE...
echo Cela peut prendre quelques minutes...
powershell -Command "$exclude = @('.venv', '__pycache__', 'catboost_info', '*.pyc'); Get-ChildItem -Exclude $exclude | Compress-Archive -Force -DestinationPath '%PROJECT_NAME%_Full.zip'"
echo.
echo Archive creee: %PROJECT_NAME%_Full.zip
echo Taille estimee: ~5 GB
echo.
echo TOUT est inclus!
goto END

:END
echo.
echo ============================================
echo  Archive prete a partager!
echo ============================================
echo.
echo Services recommandes pour partager:
echo - Google Drive (15 GB gratuit)
echo - WeTransfer (2 GB gratuit)
echo - Mega.nz (20 GB gratuit)
echo.
pause
