from flask import Flask, request, render_template, jsonify
from flask_cors import CORS
from analysis import analyze_comment  # ton code Python pour l'analyse de sentiment

app = Flask(__name__)
CORS(app)  # Autorise toutes les origines (http://127.0.0.1:5500 inclus)

# Page principale avec le formulaire
@app.route('/')
def index():
    return render_template('absa.html')

# Endpoint pour analyser le commentaire
@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.get_json()
    comment = data.get('comment', '') if data else ''
    if not comment:
        return jsonify({'error': 'Veuillez entrer un commentaire'}), 400

    try:
        summary_scores = analyze_comment(comment)
        return jsonify(summary_scores)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == "__main__":
    # Lancer Flask sur un port libre
    app.run(debug=True, port=5503)
