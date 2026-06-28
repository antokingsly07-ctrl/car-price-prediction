import pandas as pd
import numpy as np

def load_and_preprocess_data(filepath):
    print("📦 Loading dataset...")
    df = pd.read_csv(filepath)
    
    df['Car_Age'] = 2026 - df['Year']
    
    df['Is_Diesel'] = df['Fuel_Type'].apply(lambda x: 1 if x == 'Diesel' else 0)
    df['Is_Manual'] = df['Transmission'].apply(lambda x: 1 if x == 'Manual' else 0)
    
    features = ['Present_Price', 'Driven_kms', 'Car_Age', 'Owner', 'Is_Diesel', 'Is_Manual']
    X = df[features].copy()
    y = df['Selling_Price'].copy()
    
    X['Intercept'] = 1.0
    
    return X, y, features + ['Intercept']

def train_linear_regression(X, y):
    print("🏋️ Training Pure-Python Linear Regression Model via Matrix OLS Engine...")
    X_mat = X.values
    y_mat = y.values
    
    X_T = X_mat.T
    beta = np.linalg.inv(X_T.dot(X_mat)).dot(X_T).dot(y_mat)
    return beta

def evaluate_model(X, y, beta, feature_names):
    predictions = X.values.dot(beta)
    errors = y.values - predictions
    
    mae = np.mean(np.abs(errors))
    mse = np.mean(errors ** 2)
    
    y_mean = np.mean(y.values)
    total_variance = np.sum((y.values - y_mean) ** 2)
    residual_variance = np.sum(errors ** 2)
    r2 = 1 - (residual_variance / total_variance)
    
    print("\n📊 Model Performance Summary:")
    print(f" - Mean Absolute Error (MAE): {mae:.2f} Lakhs")
    print(f" - Mean Squared Error (MSE): {mse:.2f}")
    print(f" - R² Score (Model Accuracy): {r2*100:.2f}%")
    
    print("\n🔥 Derived Feature Valuation Weights (Coefficients):")
    for name, weight in zip(feature_names, beta):
        if name != 'Intercept':
            print(f" - {name.ljust(15)}: {weight:+.4f} (Pricing Impact Factor)")

if __name__ == "__main__":
    try:
        X, y, feature_names = load_and_preprocess_data("car data.csv")
        beta = train_linear_regression(X, y)
        evaluate_model(X, y, beta, feature_names)
    except FileNotFoundError:
        print("❌ Error: 'car data.csv' missing from current directory workspace.")

