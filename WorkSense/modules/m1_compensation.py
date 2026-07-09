import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import joblib

def main():
    # Define relative paths
    data_path = os.path.join('data', 'ibm_hr.csv')
    model_dir = 'models'
    
    # Check if data file exists
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")
        
    print(f"Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)
    
    # Step 1: Data preprocessing
    # Drop useless columns
    columns_to_drop = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
    columns_to_drop = [col for col in columns_to_drop if col in df.columns]
    df = df.drop(columns=columns_to_drop)
    
    # Encode categorical columns
    categorical_columns = [
        'BusinessTravel', 'Department', 'EducationField', 
        'Gender', 'JobRole', 'MaritalStatus', 'OverTime'
    ]
    
    label_encoders = {}
    for col in categorical_columns:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le
            
    # Target and features
    target_column = 'MonthlyIncome'
    # Features: every column except MonthlyIncome and Attrition
    feature_columns = [col for col in df.columns if col not in [target_column, 'Attrition']]
    
    X = df[feature_columns]
    y = df[target_column]
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Step 2: Model training
    print("Training XGBoost Regressor...")
    model = xgb.XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    # Evaluation
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print("\nEvaluation Metrics:")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"R2 Score: {r2:.4f}")
    
    # Step 3: Save Model Artifacts
    os.makedirs(model_dir, exist_ok=True)
    
    model_path = os.path.join(model_dir, 'm1_salary_model.joblib')
    encoders_path = os.path.join(model_dir, 'label_encoders.joblib')
    features_path = os.path.join(model_dir, 'feature_columns.joblib')
    train_income_path = os.path.join(model_dir, 'train_monthly_income.joblib')
    
    print(f"Saving model to {model_path}...")
    joblib.dump(model, model_path)
    
    print(f"Saving label encoders to {encoders_path}...")
    joblib.dump(label_encoders, encoders_path)
    
    print(f"Saving feature columns to {features_path}...")
    joblib.dump(feature_columns, features_path)
    
    print(f"Saving training MonthlyIncome values to {train_income_path}...")
    joblib.dump(y_train.values, train_income_path)
    
    print("Pre-processing, training, and artifact saving completed successfully!")

if __name__ == '__main__':
    main()
