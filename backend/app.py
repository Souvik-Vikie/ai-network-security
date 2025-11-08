from flask import Flask, jsonify
from flask_cors import CORS
import pickle
import json
import pandas as pd

app = Flask(__name__)
CORS(app)

# Load models
with open('ai/asset_classifier.pkl', 'rb') as f:
    asset_classifier = pickle.load(f)

with open('ai/vuln_prioritizer.pkl', 'rb') as f:
    vuln_prioritizer = pickle.load(f)

# Load data
with open('data/assets.json', 'r') as f:
    assets = json.load(f)

with open('data/vulnerabilities.json', 'r') as f:
    vulnerabilities = json.load(f)

@app.route('/api/assets', methods=['GET'])
def get_assets():
    assets_df = pd.DataFrame(assets)
    features = assets_df[['exposure', 'patch_age', 'exploit_available']].astype(float)
    assets_df['risk_tier'] = asset_classifier.predict(features)
    return jsonify(assets_df.to_dict(orient='records'))

@app.route('/api/vulnerabilities', methods=['GET'])
def get_vulnerabilities():
    vulns_df = pd.DataFrame(vulnerabilities)
    X = vulns_df[['exploitability', 'impact']]
    vulns_df['predicted_severity'] = vuln_prioritizer.predict(X)
    return jsonify(vulns_df.to_dict(orient='records'))

@app.route('/api/dashboard', methods=['GET'])
def get_dashboard():
    assets_df = pd.DataFrame(assets)
    features = assets_df[['exposure', 'patch_age', 'exploit_available']].astype(float)
    assets_df['risk_tier'] = asset_classifier.predict(features)

    vulns_df = pd.DataFrame(vulnerabilities)
    X = vulns_df[['exploitability', 'impact']]
    vulns_df['predicted_severity'] = vuln_prioritizer.predict(X)

    risk_distribution = assets_df['risk_tier'].value_counts().to_dict()
    severity_distribution = vulns_df['predicted_severity'].apply(lambda x: 'High' if x > 7 else 'Medium' if x > 4 else 'Low').value_counts().to_dict()

    return jsonify({
        'risk_distribution': risk_distribution,
        'severity_distribution': severity_distribution,
        'total_assets': len(assets),
        'total_vulnerabilities': len(vulnerabilities)
    })

if __name__ == '__main__':
    app.run(debug=True)
