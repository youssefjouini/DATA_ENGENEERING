from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
import joblib

app = Flask(__name__)
CORS(app) # Indispensable pour autoriser les requêtes JavaScript

# --------------------------------------------------
# Charger les modèles
# --------------------------------------------------
model_clv = joblib.load("ml/models/model_clv.pkl")
model_segmentation = joblib.load("ml/models/model_segmentation.pkl")
scaler_segmentation = joblib.load("ml/models/scaler_segmentation.pkl") 
clv_features = joblib.load("ml/models/clv_features.pkl")
num_means = joblib.load("ml/models/clv_num_means.pkl")
cat_modes = joblib.load("ml/models/clv_cat_modes.pkl")

def get_recommendation(cluster):
    recommendations = {
        0: {"segment": "Fondateurs (Ultra-Premium Ancien)", "action": "Programme de fidélité exclusif, accès VIP.", "objectif": "Retenir les clients les plus précieux"},
        1: {"segment": "Accros aux Points", "action": "Conversion points → avantages réels.", "objectif": "Maximiser l'engagement et la rétention"},
        2: {"segment": "Nouveaux Premiums", "action": "Offres de bienvenue premium.", "objectif": "Accélérer l'adoption des services premium"},
        3: {"segment": "Économes Stables", "action": "Promotions ciblées.", "objectif": "Augmenter la valeur à vie"},
        4: {"segment": "Vaches à Lait", "action": "Upselling & services personnalisés.", "objectif": "Optimiser les revenus par client"}
    }
    return recommendations.get(cluster, {"segment": "Inconnu", "action": "Analyse manuelle", "objectif": "Évaluation personnalisée"})

@app.route("/")
def home():
    return "Backend is running 🚀"

# --------------------------------------------------
# SEGMENTATION (MODE API)
# --------------------------------------------------
@app.route("/predict_segment", methods=["POST"])
def predict_segment():
    try:
        data_json = request.json
        input_data = [
            float(data_json["salary"]),
            float(data_json["clv"]),
            float(data_json["pointsnetchange"]),
            float(data_json["pointsaccumulated"]),
            float(data_json["pointsredeemed"]),
            float(data_json["loyaltytenureyears"]),
            int(data_json["isfirstclass"]),
            float(data_json["rating"])
        ]

        X_scaled = scaler_segmentation.transform([input_data])
        cluster = int(model_segmentation.predict(X_scaled)[0])
        reco = get_recommendation(cluster)

        return jsonify({
            "status": "success",
            "cluster": cluster,
            "segment": reco["segment"],
            "action": reco["action"]
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# --------------------------------------------------
# CLV (MODE API)
# --------------------------------------------------
@app.route("/predict_clv", methods=["POST"])
def predict_clv():
    try:
        data_json = request.json
        # Initialisation avec les moyennes
        data = {col: (num_means[col] if col in num_means else cat_modes.get(col, "Unknown")) for col in clv_features}
        
        # Mapping des entrées utilisateur
        data.update({
            "salary": float(data_json["salary"]),
            "pointsredeemed": float(data_json["pointsredeemed"]),
            "pointsnetchange": float(data_json["pointsnetchange"]),
            "loyaltytenureyears": float(data_json["loyaltytenureyears"]),
            "rating": float(data_json["rating"])
        })

        X = pd.DataFrame([data])
        clv_pred = model_clv.predict(X)[0]

        return jsonify({
            "status": "success",
            "clv": round(float(clv_pred), 2)
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=8080)