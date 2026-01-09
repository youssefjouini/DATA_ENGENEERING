from flask import Flask, render_template, request, jsonify, send_from_directory
import joblib
import pandas as pd
import numpy as np
import random
import os

# Change to the script's directory to ensure model files are found
#os.chdir(os.path.dirname(os.path.abspath(__file__)))

app = Flask(__name__, static_folder='../assets', static_url_path='/assets')

@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response

# Load models and necessary files
script_dir = os.path.dirname(os.path.abspath(__file__))
print(f"Script directory: {script_dir}")
print(f"Files in script directory: {os.listdir(script_dir)}")
try:
    model_pred = joblib.load(os.path.join(script_dir, 'model_prediction_loyalty.pkl'))
    features_pred = joblib.load(os.path.join(script_dir, 'features_prediction.pkl'))
    model_seg = joblib.load(os.path.join(script_dir, 'model_segmentation.pkl'))
    scaler_seg = joblib.load(os.path.join(script_dir, 'scaler_segmentation.pkl'))
    models_loaded = True
    print("Models loaded successfully")
    # Fix for missing multi_class_ attribute in LogisticRegression
    if hasattr(model_pred, 'named_steps') and 'model' in model_pred.named_steps:
        lr = model_pred.named_steps['model']
        if not hasattr(lr, 'multi_class_'):
            lr.multi_class_ = 'ovr'
    elif hasattr(model_pred, 'multi_class_') is False:
        model_pred.multi_class_ = 'ovr'
    # Also set multi_class if it's missing (for compatibility)
    if hasattr(model_pred, 'named_steps') and 'model' in model_pred.named_steps:
        lr = model_pred.named_steps['model']
        if not hasattr(lr, 'multi_class'):
            lr.multi_class = 'ovr'
    elif hasattr(model_pred, 'multi_class') is False:
        model_pred.multi_class = 'ovr'
except Exception as e:
    print(f"Error loading models: {e}")
    models_loaded = False

# Define cluster names from the notebook
cluster_names = {
    0: "Premium (Sans Friction)",
    1: "À Risque (Expériences Brisées)",
    2: "Base Majoritaire (Tolérante)",
    3: "VIPs à Forte Valeur (Élite)"
}

# Define loyalty probabilities by cluster from the notebook analysis
cluster_loyalty = {
    0: {"proportion_loyal": 0.2848, "description": "Premium customers with high loyalty probability"},
    1: {"proportion_loyal": 0.2775, "description": "At-risk customers with moderate loyalty probability"},
    2: {"proportion_loyal": 0.3063, "description": "Majority customers with good loyalty probability"},
    3: {"proportion_loyal": 0.1314, "description": "VIP customers with lower loyalty probability"}
}

@app.route('/')
def home():
    return render_template('customer_segmentationANDprediction.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if not models_loaded:
            return jsonify({'error': 'ML models not loaded. Please ensure model files are present.'})

        # Get form data
        data = request.form.to_dict()
        # Map 'clv' to 'clv_customer' to match model features
        if 'clv' in data:
            data['clv_customer'] = data.pop('clv')
        # Convert to appropriate types
        for key in data:
            if key in ['total_points_accumulated', 'loyaltytenureyears', 'clv_index', 'clv_customer', 'totaldelayminutes', 'distance', 'salary', 'cancellationyear', 'perceivedservicescore', 'techservicescore', 'cancellationmonth']:
                data[key] = float(data[key])
            elif key in ['gender', 'maritalstatus_Married', 'loyaltycard_Star', 'loyaltycard_Nova', 'maritalstatus_Single', 'enrollmenttype_Standard']:
                data[key] = int(data[key])

        # Create DataFrame with all features in order
        df = pd.DataFrame([data])
        for col in features_pred:
            if col not in df.columns:
                df[col] = 0
        df = df[features_pred]

        # Predict
        prediction = model_pred.predict(df)[0]
        probability = model_pred.predict_proba(df)[0][1]

        result = {
            'prediction': 'Loyal' if prediction == 1 else 'Not Loyal',
            'probability': round(probability, 4)
        }
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/segment', methods=['POST'])
def segment():
    try:
        # Get form data (aggregated features for segmentation)
        data = request.form.to_dict()
        # Convert types
        for key in data:
            data[key] = float(data[key]) if key not in ['gender', 'maritalstatus_Married', 'loyaltycard_Star', 'loyaltycard_Nova', 'maritalstatus_Single', 'enrollmenttype_Standard'] else int(data[key])

        # Features for segmentation (aggregated client-level) - exact features as scaler was fit on
        features_seg = ['clv_index_mean', 'totaldelayminutes_mean', 'pointsnetchange_sum', 'service_score_avg_mean', 'delay_rate', 'salary', 'loyaltytenureyears', 'clv', 'n_transactions', 'province_freq', 'city_freq']
        df = pd.DataFrame([data])
        for col in features_seg:
            if col not in df.columns:
                df[col] = 0  # Default for missing features
        df = df[features_seg]
        # Scale
        X_scaled = scaler_seg.transform(df)
        # Select first 10 features to match model input
        X_scaled = X_scaled[:, :10]
        # Predict cluster
        cluster = model_seg.predict(X_scaled)[0]
        cluster_name = cluster_names.get(cluster, f'Cluster {cluster}')

        result = {
            'cluster': int(cluster),
            'cluster_name': cluster_name
        }
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/predict_loyalty/<int:cluster>', methods=['GET'])
def predict_loyalty(cluster):
    try:
        if cluster in cluster_loyalty:
            loyalty_info = cluster_loyalty[cluster]
            result = {
                'cluster': cluster,
                'cluster_name': cluster_names.get(cluster, f'Cluster {cluster}'),
                'loyalty_probability': loyalty_info['proportion_loyal'],
                'description': loyalty_info['description']
            }
            return jsonify(result)
        else:
            return jsonify({'error': 'Invalid cluster ID'})
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/customer-engagement')
def customer_engagement():
    return send_from_directory('../html', 'customer-engagement.html')

@app.route('/html/customer-segmentation')
def customer_segmentation():
    return send_from_directory('../html', 'customer-segmentation.html')

@app.route('/html/customer-segmentation.html')
def customer_segmentation_html():
    return send_from_directory('../html', 'customer-segmentation.html')

@app.route('/index')
def index():
    return send_from_directory('..', 'index.html')

@app.route('/customer-segmentation')
def customer_segmentation_page():
    return send_from_directory('../html', 'customer-segmentation.html')

if __name__ == '__main__':
    app.run(host='localhost', port=5000, debug=True)
