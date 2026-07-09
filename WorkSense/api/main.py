import os
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from scipy.stats import percentileofscore

app = FastAPI(
    title="WorkSense M1 API",
    description="Workforce Intelligence and Compensation Optimization Platform"
)

# Resolve paths relative to this file's directory (parent directory of 'api')
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'm1_salary_model.joblib')
ENCODERS_PATH = os.path.join(BASE_DIR, 'models', 'label_encoders.joblib')
FEATURES_PATH = os.path.join(BASE_DIR, 'models', 'feature_columns.joblib')
INCOME_PATH = os.path.join(BASE_DIR, 'models', 'train_monthly_income.joblib')

# Load M1 model artifacts on startup
try:
    model = joblib.load(MODEL_PATH)
    label_encoders = joblib.load(ENCODERS_PATH)
    feature_columns = joblib.load(FEATURES_PATH)
    train_monthly_income = joblib.load(INCOME_PATH)
except Exception as e:
    raise RuntimeError(f"Failed to load model artifacts: {e}")

class SalaryPredictionInput(BaseModel):
    Age: int
    BusinessTravel: str
    Department: str
    DistanceFromHome: int
    Education: int
    EducationField: str
    EnvironmentSatisfaction: int
    Gender: str
    JobInvolvement: int
    JobLevel: int
    JobRole: str
    JobSatisfaction: int
    MaritalStatus: str
    NumCompaniesWorked: int
    OverTime: str
    PercentSalaryHike: int
    PerformanceRating: int
    RelationshipSatisfaction: int
    StockOptionLevel: int
    TotalWorkingYears: int
    TrainingTimesLastYear: int
    WorkLifeBalance: int
    YearsAtCompany: int
    YearsInCurrentRole: int
    YearsSinceLastPromotion: int
    YearsWithCurrManager: int

class SalaryPredictionOutput(BaseModel):
    min_salary: int
    recommended_salary: int
    max_salary: int
    market_percentile: int
    confidence: int

@app.post("/predict-salary", response_model=SalaryPredictionOutput)
def predict_salary(payload: SalaryPredictionInput):
    try:
        # Convert input payload to dictionary
        input_dict = payload.dict()
        
        # Encode categorical variables using loaded encoders
        for col, encoder in label_encoders.items():
            if col in input_dict:
                val = input_dict[col]
                # Graceful handling of unseen categories
                if val not in encoder.classes_:
                    input_dict[col] = encoder.transform([encoder.classes_[0]])[0]
                else:
                    input_dict[col] = encoder.transform([val])[0]
        
        # Build pandas DataFrame for input features
        df = pd.DataFrame([input_dict])
        
        # Handle columns present in the model training but missing in the input payload
        # (e.g. DailyRate, HourlyRate, MonthlyRate)
        for col in feature_columns:
            if col not in df.columns:
                df[col] = 0
                
        # Reorder to match model feature columns
        df = df[feature_columns]
        
        # Predict monthly income
        predicted = float(model.predict(df)[0])
        
        # Post-prediction calculations as specified
        min_salary = int(round(predicted * 0.85))
        recommended_salary = int(round(predicted))
        max_salary = int(round(predicted * 1.15))
        market_percentile = int(round(percentileofscore(train_monthly_income, predicted)))
        confidence = 88
        
        return SalaryPredictionOutput(
            min_salary=min_salary,
            recommended_salary=recommended_salary,
            max_salary=max_salary,
            market_percentile=market_percentile,
            confidence=confidence
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
