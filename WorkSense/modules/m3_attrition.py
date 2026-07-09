import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import shap

def main():
    data_path = os.path.join('data', 'ibm_hr.csv')
    model_dir = 'models'
    
    # Check if dataset exists
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")
        
    print(f"Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)
    
    # Drop useless columns
    columns_to_drop = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
    columns_to_drop = [col for col in columns_to_drop if col in df.columns]
    df = df.drop(columns=columns_to_drop)
    
    # Load categorical encoders from Module 1
    encoders_path = os.path.join(model_dir, 'label_encoders.joblib')
    if not os.path.exists(encoders_path):
        raise FileNotFoundError(f"Label encoders not found at {encoders_path}. Please train Module 1 first.")
    
    print(f"Loading label encoders from {encoders_path}...")
    label_encoders = joblib.load(encoders_path)
    
    # Encode categorical columns
    for col, encoder in label_encoders.items():
        if col in df.columns:
            df[col] = encoder.transform(df[col].astype(str))
            
    # Encode Attrition column (Yes=1, No=0)
    if 'Attrition' in df.columns:
        df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})
        
    # Target and features
    target_column = 'Attrition'
    # Features: all columns except Attrition and MonthlyIncome
    feature_columns = [col for col in df.columns if col not in [target_column, 'MonthlyIncome']]
    
    X = df[feature_columns]
    y = df[target_column]
    
    # Train-test split (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Apply SMOTE on training data only
    print("Applying SMOTE on training data...")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    
    # Train XGBoost Classifier
    print("Training XGBoost Classifier...")
    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=42
    )
    model.fit(X_train_res, y_train_res)
    
    # Evaluate
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    print("\nEvaluation Metrics:")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Create SHAP TreeExplainer
    print("Creating SHAP TreeExplainer...")
    explainer = shap.TreeExplainer(model)
    
    # Save artifacts
    model_path = os.path.join(model_dir, 'm3_attrition_model.joblib')
    explainer_path = os.path.join(model_dir, 'm3_shap_explainer.joblib')
    features_path = os.path.join(model_dir, 'm3_feature_columns.joblib')
    
    print(f"Saving attrition model to {model_path}...")
    joblib.dump(model, model_path)
    
    print(f"Saving SHAP explainer to {explainer_path}...")
    joblib.dump(explainer, explainer_path)
    
    print(f"Saving attrition feature columns to {features_path}...")
    joblib.dump(feature_columns, features_path)
    
    print("Module 3 training completed successfully!")

if __name__ == '__main__':
    main()
