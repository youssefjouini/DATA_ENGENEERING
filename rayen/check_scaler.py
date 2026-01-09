import pickle

# Load the scaler
scaler = pickle.load(open('delay_scaler.pkl', 'rb'))

print('Scaler type:', type(scaler))
print('Has feature_names_in_:', hasattr(scaler, 'feature_names_in_'))

if hasattr(scaler, 'feature_names_in_'):
    print('Feature names:', scaler.feature_names_in_)
    print('n_features_in_:', scaler.n_features_in_)
else:
    print('No feature_names_in_ attribute')

print('n_features_in_:', scaler.n_features_in_)
