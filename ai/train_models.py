import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
import pickle
import json

# Load data
with open('data/assets.json', 'r') as f:
    assets = json.load(f)

with open('data/vulnerabilities.json', 'r') as f:
    vulnerabilities = json.load(f)

# Prepare data for asset classification (K-Means)
assets_df = pd.DataFrame(assets)
features = assets_df[['exposure', 'patch_age', 'exploit_available']].astype(float)
kmeans = KMeans(n_clusters=3, random_state=42)
assets_df['risk_tier'] = kmeans.fit_predict(features)

# Save classification model
with open('asset_classifier.pkl', 'wb') as f:
    pickle.dump(kmeans, f)

# Prepare data for vulnerability prioritization (Regression)
vulns_df = pd.DataFrame(vulnerabilities)
X = vulns_df[['exploitability', 'impact']]
y = vulns_df['severity']
regressor = LinearRegression()
regressor.fit(X, y)

# Save prioritization model
with open('vuln_prioritizer.pkl', 'wb') as f:
    pickle.dump(regressor, f)

print("Models trained and saved.")
