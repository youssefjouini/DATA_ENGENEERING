# app.py

import joblib
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS # Nécessaire pour les tests locaux (si le frontend est sur un autre port)

# --- Configuration ---
app = Flask(__name__)
CORS(app) # Autoriser les requêtes cross-origin pour le développement
JOB_LIB_FILENAME = 'doctorat/reco_system_model.joblib'

# --- Chargement Global du Modèle et des Outils ---
try:
    # 1. Charger le modèle, l'encodeur, et les règles
    data = joblib.load(JOB_LIB_FILENAME)
    MODEL = data['model']
    EXPERT_RULES = data['expert_rules']
    FEATURE_NAMES = data['feature_names']
    # SCALER = data['scaler'] # ⚠️ IMPORTANT : Si vous avez exporté votre StandardScaler, il doit être chargé ici.
    # Pour cet exemple, nous supposons que l'entrée est déjà SCALÉE pour simplifier l'API.
    
    print(f"✅ Modèle {MODEL.__class__.__name__} et règles chargés avec succès.")

except FileNotFoundError:
    print(f"❌ Erreur : Fichier modèle {JOB_LIB_FILENAME} non trouvé. Assurez-vous d'exécuter le Bloc 6.0.")
    MODEL = None

# --- Définition de l'Endpoint d'API ---

@app.route('/api/recommandation', methods=['POST'])
def generate_recommendation_api():
    """
    Accepte les données du client (les 6 features) et renvoie la recommandation.
    """
    if MODEL is None:
        return jsonify({"status": "error", "message": "Modèle non chargé."}), 500

    try:
        # Récupération des données JSON envoyées par le frontend
        data = request.get_json()
        
        # ⚠️ Point CRUCIAL : Les valeurs doivent être dans l'ordre de FEATURE_NAMES
        input_features = [
            data['total_delay_min'],
            data['avg_perc_score'],
            data['avg_tech_score'],
            data['total_points_change'],
            data['redemption_ratio'],
            data['loyalty_tenure_years']
        ]
        
        # 1. Mise à l'échelle (à décommenter si vous avez exporté le scaler)
        # features_scaled = SCALER.transform(np.array(input_features).reshape(1, -1))
        
        # Pour l'exemple, nous utilisons les inputs bruts (qui sont supposés déjà SCALÉS)
        features_scaled = np.array(input_features).reshape(1, -1) 

        # 2. Prédiction
        cluster_pred = MODEL.predict(features_scaled)[0]
        
        # 3. Application des Règles
        reco_data = EXPERT_RULES.get(cluster_pred, 
                                     {"action": "Action par Défaut", "future_sat": 3.0})
        
        # 4. Retour de la réponse JSON
        response = {
            "status": "success",
            "cluster_id": int(cluster_pred),
            "cluster_description": f"Client du Cluster {cluster_pred}",
            "action_recommandee": reco_data['action'],
            "satisfaction_future": reco_data['future_sat'],
            "features_used": FEATURE_NAMES
        }
        return jsonify(response)

    except KeyError as e:
        return jsonify({"status": "error", "message": f"Clé manquante dans les données: {e}"}), 400
    except Exception as e:
        return jsonify({"status": "error", "message": f"Erreur interne de prédiction: {str(e)}"}), 500

# --- Lancement de l'Application ---
if __name__ == '__main__':
    # Lancez l'application en mode debug pour le développement
    app.run(debug=True, port=8000)