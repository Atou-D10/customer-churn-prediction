# Importer les bibliothèques nécessaires
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, model_validator

# Charger une seule fois, au démarrage : le pipeline, le seuil, les colonnes et les seuils de risque
CHEMIN_MODELE = Path(__file__).resolve().parent.parent / "models" / "churn_xgboost.joblib"
artefacts = joblib.load(CHEMIN_MODELE)
pipeline = artefacts["pipeline"]

# Correspondance entre les champs de l'API (snake_case) et les colonnes attendues par le modèle
NOMS_COLONNES = {
    "senior_citizen": "Senior Citizen", "partner": "Partner", "dependents": "Dependents",
    "tenure_months": "Tenure Months", "phone_service": "Phone Service", "multiple_lines": "Multiple Lines",
    "internet_service": "Internet Service", "online_security": "Online Security",
    "online_backup": "Online Backup", "device_protection": "Device Protection",
    "tech_support": "Tech Support", "streaming_tv": "Streaming TV", "streaming_movies": "Streaming Movies",
    "contract": "Contract", "paperless_billing": "Paperless Billing", "payment_method": "Payment Method",
    "monthly_charges": "Monthly Charges", "total_charges": "Total Charges",
}

OuiNon = Literal["Yes", "No"]


class Client(BaseModel):
    # Description d'un client : types et valeurs autorisées
    senior_citizen: OuiNon
    partner: OuiNon
    dependents: OuiNon
    tenure_months: int = Field(ge=0, le=120, description="Ancienneté en mois")
    phone_service: OuiNon
    multiple_lines: OuiNon
    internet_service: Literal["DSL", "Fiber optic", "No"]
    online_security: OuiNon
    online_backup: OuiNon
    device_protection: OuiNon
    tech_support: OuiNon
    streaming_tv: OuiNon
    streaming_movies: OuiNon
    contract: Literal["Month-to-month", "One year", "Two year"]
    paperless_billing: OuiNon
    payment_method: Literal[
        "Electronic check", "Mailed check", "Credit card (automatic)", "Bank transfer (automatic)"
    ]
    monthly_charges: float = Field(ge=0)
    total_charges: float = Field(ge=0)

    @model_validator(mode="after")
    def verifier_coherence(self):
        # Un client sans internet ne peut pas avoir d'options internet
        options = [self.online_security, self.online_backup, self.device_protection,
                   self.tech_support, self.streaming_tv, self.streaming_movies]
        if self.internet_service == "No" and any(o != "No" for o in options):
            raise ValueError("Sans service internet, toutes les options internet doivent valoir 'No'")
        # Un client sans téléphone ne peut pas avoir plusieurs lignes
        if self.phone_service == "No" and self.multiple_lines != "No":
            raise ValueError("Sans service téléphonique, multiple_lines doit valoir 'No'")
        return self


# Créer l'application
app = FastAPI(title="Churn Prediction API", version="0.2.0")


@app.get("/health")
def health():
    # Endpoint de contrôle : confirme que l'API tourne et que le modèle est chargé
    return {
        "statut": "ok",
        "colonnes_attendues": artefacts["colonnes"],
        "seuil_risque_moyen": artefacts["seuil_moyen"],
        "seuil_risque_eleve": artefacts["seuil_eleve"],
    }


@app.post("/predict")
def predict(client: Client):
    # Transformer le client reçu en une ligne de tableau avec les colonnes dans l'ordre attendu par le modèle
    ligne = pd.DataFrame([client.model_dump()]).rename(columns=NOMS_COLONNES)[artefacts["colonnes"]]
    proba = float(pipeline.predict_proba(ligne)[:, 1][0])

    # Niveau de risque, avec les seuils fixés sur l'entraînement
    if proba >= artefacts["seuil_eleve"]:
        niveau = "Élevé"
    elif proba >= artefacts["seuil_moyen"]:
        niveau = "Moyen"
    else:
        niveau = "Faible"

    return {
        "probabilite_churn": round(proba, 4),
        "niveau_risque": niveau,
        "signale": proba >= artefacts["seuil"],
    }