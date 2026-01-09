import pickle
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

# =======================
# APP CONFIG
# =======================
app = Flask(__name__)
CORS(app)

# --------------------------------------------------
# Partie de Rayen - Modèle de prédiction des retards
# --------------------------------------------------

model = pickle.load(open('rayen/delay_model.pkl', 'rb'))
scaler = pickle.load(open('rayen/delay_scaler.pkl', 'rb'))
model_features = pickle.load(open('rayen/delay_feature.pkl', 'rb'))
mappings = pickle.load(open('rayen/freq_mappings.pkl', 'rb'))

def transform_cyclical(value, max_val):
    """Helper to create sin/cos features."""
    sin_val = np.sin(2 * np.pi * value / max_val)
    cos_val = np.cos(2 * np.pi * value / max_val)
    return sin_val, cos_val

@app.route('/delay-prediction', methods=['GET', 'POST'])
def predict_delay():
    if request.method == 'GET':
        return render_template('../html/delay-prediction.html')

    data = request.form
    try:
        # Encode Airline, Origin City, Destination City
        airline_val = mappings['AIRLINE'].get(data.get('airline'), 0.0)
        origin_val = mappings['ORIGIN_CITY'].get(data.get('origin_city'), 0.0)
        dest_val = mappings['DEST_CITY'].get(data.get('dest_city'), 0.0)

        # Calculate weekday and month from date
        import datetime
        date_str = data.get('date')
        if date_str:
            date_obj = datetime.datetime.strptime(date_str, '%Y-%m-%d')
            weekday = date_obj.weekday()
            month = date_obj.month
        else:
            weekday = 0
            month = 1

        wd_sin, wd_cos = transform_cyclical(weekday, 7)
        mo_sin, mo_cos = transform_cyclical(month, 12)

        def process_time(time_str):
            if not time_str: return 0, 0
            h, m = map(int, time_str.split(':'))
            total_minutes = h * 60 + m
            return transform_cyclical(total_minutes, 1440)

        dep_sin, dep_cos = process_time(data.get('dep_time'))
        arr_sin, arr_cos = process_time(data.get('arr_time'))

        # Create input dictionary
        processed_data = {
            'DISTANCE': float(data.get('distance', 0)),
            'weekday_sin': wd_sin,
            'weekday_cos': wd_cos,
            'month_sin': mo_sin,
            'month_cos': mo_cos,
            'CRS_DEP_TIME_sin': dep_sin,
            'CRS_DEP_TIME_cos': dep_cos,
            'CRS_ARR_TIME_sin': arr_sin,
            'CRS_ARR_TIME_cos': arr_cos,
            'AIRLINE_enc': airline_val,
            'ORIGIN_CITY_enc': origin_val,
            'DEST_CITY_enc': dest_val,
            'origin_prcp': float(data.get('o_prcp', 0)),
            'origin_snow': float(data.get('o_snow', 0)),
            'origin_snwd': float(data.get('o_snwd', 0)),
            'origin_tmax': float(data.get('o_tmax', 0)),
            'origin_tmin': float(data.get('o_tmin', 0)),
            'dest_prcp': float(data.get('d_prcp', 0)),
            'dest_snow': float(data.get('d_snow', 0)),
            'dest_snwd': float(data.get('d_snwd', 0)),
            'dest_tmax': float(data.get('d_tmax', 0)),
            'dest_tmin': float(data.get('d_tmin', 0))
        }

        # Ensure data matches model features
        fixed_data = {feat: processed_data.get(feat, 0) for feat in model_features}
        input_df = pd.DataFrame([fixed_data])

        # Apply scaling only to raw features
        raw_features = ['DISTANCE', 'origin_prcp', 'origin_snow', 'origin_snwd', 'origin_tmax', 'origin_tmin', 'dest_prcp', 'dest_snow', 'dest_snwd', 'dest_tmax', 'dest_tmin']
        raw_df = input_df[raw_features]
        scaled_raw_features = scaler.transform(raw_df)

        # Combine scaled raw features with engineered features
        final_input = pd.DataFrame(scaled_raw_features, columns=raw_features)
        engineered_features = [f for f in model_features if f not in raw_features]
        final_input[engineered_features] = input_df[engineered_features]
        final_input = final_input[model_features]

        # Get prediction probability
        probs = model.predict_proba(final_input)[0]
        delay_prob = round(probs[1] * 100, 1)
        no_delay_prob = round(probs[0] * 100, 1)

        if delay_prob > 50:
            result = f"There will be a delay with a probability of {delay_prob}%"
        else:
            result = f"There won't be a delay with a probability of {no_delay_prob}%"

    except Exception as e:
        result = f"Error in calculation: {str(e)}"

    return render_template('delay-prediction.html', prediction_text=result)


# =======================
# RUN
# =======================
if __name__ == "__main__":
    app.run(debug=False, port=4000)
