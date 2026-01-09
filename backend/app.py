import pickle
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS

# =======================
# APP CONFIG
# =======================
app = Flask(__name__)
CORS(app)

# =======================
# LOAD DATA
# =======================
CUSTOMER_PATH = "backend/data/customers.csv"
customers = pd.read_csv(CUSTOMER_PATH)

# =======================
# LOAD MODELS
# =======================

# ---- CHURN MODEL ----
with open("backend/models/xgb_model.pkl", "rb") as f:
    churn_model = pickle.load(f)

with open("backend/models/xgb_scaler.pkl", "rb") as f:
    churn_scaler = pickle.load(f)

with open("backend/models/xgb_train_columns.pkl", "rb") as f:
    churn_columns = pickle.load(f)

# ---- CLUSTERING ----
with open("backend/models/scaler.pkl", "rb") as f:
    cluster_scaler = pickle.load(f)

with open("backend/models/dbscan_model.pkl", "rb") as f:
    dbscan_model = pickle.load(f)

with open("backend/models/features.pkl", "rb") as f:
    cluster_features = pickle.load(f)

# ---- DIMENSION REDUCTION ----
try:
    with open("backend/models/dim_reducer.pkl", "rb") as f:
        dim_reducer = pickle.load(f)
    HAS_REDUCER = True
except:
    from sklearn.decomposition import PCA
    dim_reducer = PCA(n_components=2)
    HAS_REDUCER = False


# =======================
# CLUSTERING PREPARATION
# =======================
X = customers[cluster_features]
X_scaled = cluster_scaler.transform(X)

# If DBSCAN model wasn't fitted, fit it now safely
try:
    labels = dbscan_model.labels_
except:
    dbscan_model.fit(X_scaled)
    labels = dbscan_model.labels_

customers["cluster"] = labels

# Embedding 2D
try:
    embedding = dim_reducer.transform(X_scaled)
except:
    embedding = dim_reducer.fit_transform(X_scaled)

customers["x"] = embedding[:, 0]
customers["y"] = embedding[:, 1]


# =======================
# CLUSTER DESCRIPTIONS
# =======================
CLUSTER_INFO = {
    -1: {
        "name": "Clients atypiques",
        "churn_mean": 0.25,
        "description": "Clients rares avec comportements irréguliers, souvent à risque élevé."
    },
    0: {
        "name": "Clients standards fidèles",
        "churn_mean": 0.12,
        "description": "Clients réguliers, peu de retards, satisfaction correcte."
    },
    1: {
        "name": "Clients engagés premium",
        "churn_mean": 0.07,
        "description": "Clients fidèles, bons scores service, forte valeur."
    },
    2: {
        "name": "Clients très rares",
        "churn_mean": 0.00,
        "description": "Groupe extrêmement réduit, churn quasi nul."
    }
}

# =======================
# UTILS
# =======================
def align_columns(data_dict, columns):
    df = pd.DataFrame([data_dict])
    for col in columns:
        if col not in df.columns:
            df[col] = 0
    return df[columns]

def rule_based_adjustment(data, proba):
    risk_score = 0

    if data["TotalDelayMinutes"] > 120:
        risk_score += 0.15
    if data.get("satisfaction", 3) <= 2:
        risk_score += 0.20
    if data.get("PointsNetChange", 0) < -500:
        risk_score += 0.15
    if data.get("CLV_Index", 3) < 3:
        risk_score += 0.10
    if data.get("LoyaltyTenureYears", 5) < 2:
        risk_score += 0.05

    return min(proba + risk_score, 1.0)

def get_advice(data):
    advice = []
    if data.get("satisfaction", 5) <= 2:
        advice.append("Améliorer la satisfaction du client : enquêtes et suivi personnalisé.")
    if data.get("TotalDelayMinutes", 0) > 60:
        advice.append("Réduire les retards ou compenser le client pour améliorer son expérience.")
    if data.get("PointsNetChange", 0) < 0:
        advice.append("Encourager la fidélisation : offrir des points bonus ou promotions.")
    if data.get("CLV_Index", 5) < 3:
        advice.append("Proposer des offres premium pour augmenter la valeur client.")
    if data.get("CheckInService", 5) <= 3:
        advice.append("Améliorer le service Check-in : rapidité et assistance.")
    return advice

# =======================
# ROUTES
# =======================

@app.route("/")
def home():
    return "Backend is running 🚀"


# --------------------------------------------------
#  CHURN PREDICTION
# --------------------------------------------------
@app.route("/predict_churn", methods=["POST"])
def predict_churn():
    try:
        data = request.json
        df = align_columns(data, churn_columns)
        df_scaled = churn_scaler.transform(df)

        # Probabilité ML
        ml_proba = churn_model.predict_proba(df_scaled)[0, 1]

        # Probabilité finale ajustée
        final_proba = rule_based_adjustment(data, ml_proba)

        # Prédiction
        threshold = 0.2
        prediction = 1 if final_proba >= threshold else 0

        # Conseils personnalisés
        advice_list = get_advice(data)

        return jsonify({
            "prediction": int(prediction),
            "probability": round(float(final_proba), 4),
            "decision": "Churn" if prediction == 1 else "Non-Churn",
            "advice": advice_list
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# --------------------------------------------------
# 🧩 NEW — API FOR INTERACTIVE CLUSTER VISUALIZATION
# --------------------------------------------------
@app.route("/clusters_data", methods=["GET"])
def clusters_data():
    try:
        result = customers[["x", "y", "cluster"]].copy()

        # Optional metadata
        if "CLV" in customers.columns:
            result["CLV"] = customers["CLV"]

        return jsonify(result.to_dict(orient="records"))

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# --------------------------------------------------
# 🧩 OPTIONAL — GET CLUSTER INFO
# --------------------------------------------------
@app.route("/cluster_info/<int:c>", methods=["GET"])
def cluster_info(c):
    info = CLUSTER_INFO.get(c, {
        "name": "Inconnu",
        "churn_mean": None,
        "description": "Cluster non documenté"
    })
    return jsonify(info)


# =======================
# RUN
# =======================
if __name__ == "__main__":
    app.run(debug=True, port=3000)
