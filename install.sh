#!/bin/bash
echo "============================================"
echo " Installation du Projet Credit Risk ML"
echo "============================================"
echo ""

# Vérifier si Python est installé
if ! command -v python3 &> /dev/null; then
    echo "[ERREUR] Python3 n'est pas installé!"
    echo "Installez Python avec: sudo apt install python3 python3-venv python3-pip"
    exit 1
fi

echo "[1/4] Création de l'environnement virtuel..."
python3 -m venv .venv

echo "[2/4] Activation de l'environnement..."
source .venv/bin/activate

echo "[3/4] Mise à jour de pip..."
pip install --upgrade pip

echo "[4/4] Installation des dépendances..."
pip install -r requirements_share.txt

echo ""
echo "============================================"
echo " Installation terminée avec succès!"
echo "============================================"
echo ""
echo "Pour activer l'environnement:"
echo "  source .venv/bin/activate"
echo ""
echo "Pour lancer Jupyter:"
echo "  jupyter notebook"
echo ""
