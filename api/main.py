# Importer les bibliothèques nécessaires
from pathlib import Path

import joblib
from fastapi import FastAPI

# Chemin du fichier de modèle, calculé à partir de l'emplacement de ce fichier
CHEMIN_MODELE = Path(__file__).resolve().parent.parent / "models" / "churn_xgboost.joblib"

# Charger une seule fois, au démarrage : le pipeline, le seuil, les colonnes et les seuils de risque
artefacts = joblib.load(CHEMIN_MODELE)

# Créer l'application
app = FastAPI(title="Churn Prediction API", version="0.1.0")


@app.get("/health")
def health():
    # Endpoint de contrôle : confirme que l'API tourne et que le modèle est chargé
    return {
        "statut": "ok",
        "colonnes_attendues": artefacts["colonnes"],
        "seuil_risque_moyen": artefacts["seuil_moyen"],
        "seuil_risque_eleve": artefacts["seuil_eleve"],
    }