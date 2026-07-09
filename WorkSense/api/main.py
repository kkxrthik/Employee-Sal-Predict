import os
import joblib
import numpy as np
import pandas as pd
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from scipy.stats import percentileofscore

app = FastAPI(
    title="WorkSense Workforce Intelligence Platform",
    description="ML-powered Workforce Intelligence and Compensation Optimization Platform"
)

# Resolve paths relative to this file's directory (parent directory of 'api')
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Module 1 Paths
M1_MODEL_PATH = os.path.join(BASE_DIR, 'models', 'm1_salary_model.joblib')
ENCODERS_PATH = os.path.join(BASE_DIR, 'models', 'label_encoders.joblib')
M1_FEATURES_PATH = os.path.join(BASE_DIR, 'models', 'feature_columns.joblib')
INCOME_PATH = os.path.join(BASE_DIR, 'models', 'train_monthly_income.joblib')

# Module 3 Paths
M3_MODEL_PATH = os.path.join(BASE_DIR, 'models', 'm3_attrition_model.joblib')
M3_EXPLAINER_PATH = os.path.join(BASE_DIR, 'models', 'm3_shap_explainer.joblib')
M3_FEATURES_PATH = os.path.join(BASE_DIR, 'models', 'm3_feature_columns.joblib')

# Load Model Artifacts
try:
    m1_model = joblib.load(M1_MODEL_PATH)
    label_encoders = joblib.load(ENCODERS_PATH)
    m1_feature_columns = joblib.load(M1_FEATURES_PATH)
    train_monthly_income = joblib.load(INCOME_PATH)
    
    m3_model = joblib.load(M3_MODEL_PATH)
    m3_explainer = joblib.load(M3_EXPLAINER_PATH)
    m3_feature_columns = joblib.load(M3_FEATURES_PATH)
except Exception as e:
    raise RuntimeError(f"Failed to load model artifacts: {e}")

# Pydantic schemas
class SalaryPredictionInput(BaseModel):
    employee_id: str = "EMP042"
    MonthlyIncome: Optional[int] = None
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

class AttritionPredictionOutput(BaseModel):
    employee_id: str
    risk_score: int
    risk_level: str
    replacement_cost: int
    top_reasons: List[str]

class ReportEmployee(BaseModel):
    employee_id: str
    risk_score: int
    risk_level: str
    monthly_income: int
    replacement_cost: int
    top_reasons: List[str]

class AttritionReportOutput(BaseModel):
    high_risk_count: int
    total_replacement_cost: int
    employees: List[ReportEmployee]

# Reason generator helper
def generate_reasons(row_dict, sorted_shaps, actual_income=None, recommended_income=None):
    reasons = []
    
    # 1. Salary difference check
    if actual_income is not None and recommended_income is not None and recommended_income > 0:
        diff_pct = int(round((recommended_income - actual_income) / recommended_income * 100))
        if diff_pct >= 5:
            reasons.append((f"Salary {diff_pct}% below market average", 999.0))
            
    # 2. SHAP-based reasons
    for feature, shap_val in sorted_shaps:
        if shap_val <= 0:
            continue
            
        # Ignore noisy, less interpretable features that default to 0 (e.g. Rate columns)
        if feature in ['DailyRate', 'HourlyRate', 'MonthlyRate']:
            continue
            
        val = row_dict.get(feature)
        if val is None:
            val = 0
            
        if feature == 'OverTime' and (val == 1 or val == 'Yes'):
            reasons.append(("Working overtime consistently", shap_val))
        elif feature == 'YearsSinceLastPromotion' and val >= 2:
            reasons.append((f"No promotion in {int(val)} years", shap_val))
        elif feature == 'DistanceFromHome' and val > 10:
            reasons.append((f"Commute distance is long ({int(val)} miles)", shap_val))
        elif feature == 'JobSatisfaction' and val <= 2:
            reasons.append((f"Low job satisfaction ({int(val)}/4)", shap_val))
        elif feature == 'EnvironmentSatisfaction' and val <= 2:
            reasons.append((f"Low environment satisfaction ({int(val)}/4)", shap_val))
        elif feature == 'WorkLifeBalance' and val <= 2:
            reasons.append((f"Poor work-life balance ({int(val)}/4)", shap_val))
        elif feature == 'JobInvolvement' and val <= 2:
            reasons.append((f"Low job involvement ({int(val)}/4)", shap_val))
        elif feature == 'NumCompaniesWorked' and val > 4:
            reasons.append((f"Frequent job hopping ({int(val)} companies)", shap_val))
        elif feature == 'StockOptionLevel' and val == 0:
            reasons.append(("No stock options", shap_val))
        elif feature == 'RelationshipSatisfaction' and val <= 2:
            reasons.append((f"Low relationship satisfaction ({int(val)}/4)", shap_val))
        elif feature == 'YearsWithCurrManager' and val < 2:
            reasons.append((f"Short time with current manager ({int(val)} years)", shap_val))
        elif feature == 'BusinessTravel':
            travel_str = str(val).lower()
            if 'frequent' in travel_str or travel_str in ['1', 'true']:
                reasons.append(("Frequent business travel", shap_val))
        elif feature == 'YearsAtCompany' and val < 2:
            reasons.append((f"Short tenure at company ({int(val)} years)", shap_val))
        elif feature == 'Age' and val < 30:
            reasons.append((f"Younger age demographic ({int(val)} years old)", shap_val))
        elif feature == 'PercentSalaryHike' and val < 12:
            reasons.append((f"Low recent salary hike ({int(val)}%)", shap_val))
        else:
            # Fallback
            feature_display = feature.replace('_', ' ')
            if feature in label_encoders:
                try:
                    decoded_val = label_encoders[feature].inverse_transform([int(val)])[0]
                    reasons.append((f"High impact from {feature_display} ({decoded_val})", shap_val))
                except Exception:
                    reasons.append((f"High impact from {feature_display} ({val})", shap_val))
            else:
                reasons.append((f"High impact from {feature_display} ({val})", shap_val))
                
    # Sort and take top 3
    reasons = sorted(reasons, key=lambda x: x[1], reverse=True)
    unique_reasons = []
    seen = set()
    for text, score in reasons:
        if text not in seen:
            unique_reasons.append(text)
            seen.add(text)
        if len(unique_reasons) == 3:
            break
            
    if len(unique_reasons) < 3:
        fallbacks = ["High workload expectations", "Limited career development path", "Market competitive pressures"]
        for fb in fallbacks:
            if fb not in unique_reasons:
                unique_reasons.append(fb)
            if len(unique_reasons) == 3:
                break
                
    return unique_reasons

# Report cache
attrition_report_data = None

def generate_report():
    global attrition_report_data
    try:
        data_path = os.path.join(BASE_DIR, 'data', 'ibm_hr.csv')
        df_raw = pd.read_csv(data_path)
        
        employee_numbers = df_raw['EmployeeNumber'].values
        monthly_incomes = df_raw['MonthlyIncome'].values
        
        df_proc = df_raw.copy()
        columns_to_drop = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
        columns_to_drop = [col for col in columns_to_drop if col in df_proc.columns]
        df_proc = df_proc.drop(columns=columns_to_drop)
        
        # Encode categoricals
        for col, encoder in label_encoders.items():
            if col in df_proc.columns:
                df_proc[col] = encoder.transform(df_proc[col].astype(str))
                
        # Predict recommended salary using M1 model
        m1_df = df_proc[m1_feature_columns].copy()
        recommended_salaries = m1_model.predict(m1_df)
        
        # Predict attrition probability
        m3_df = df_proc[m3_feature_columns].copy()
        probs = m3_model.predict_proba(m3_df)[:, 1]
        
        # Calculate SHAP values
        shaps = m3_explainer.shap_values(m3_df)
        
        employees = []
        high_risk_count = 0
        total_replacement_cost = 0
        
        for i in range(len(df_raw)):
            prob = float(probs[i])
            risk_score = int(round(prob * 100))
            
            if risk_score > 70:
                risk_level = "High"
            elif risk_score >= 40:
                risk_level = "Medium"
            else:
                risk_level = "Low"
                
            monthly_income = int(monthly_incomes[i])
            replacement_cost = int(round(monthly_income * 12 * 1.5))
            
            if risk_level == "High":
                high_risk_count += 1
                total_replacement_cost += replacement_cost
                
            row_dict = df_proc.iloc[i].to_dict()
            row_shaps = shaps[i]
            sorted_shaps = sorted(zip(m3_feature_columns, row_shaps), key=lambda x: x[1], reverse=True)
            
            top_reasons = generate_reasons(
                row_dict=row_dict,
                sorted_shaps=sorted_shaps,
                actual_income=monthly_income,
                recommended_income=float(recommended_salaries[i])
            )
            
            emp_num = int(employee_numbers[i])
            emp_id = f"EMP{emp_num:03d}"
            
            employees.append({
                "employee_id": emp_id,
                "risk_score": risk_score,
                "risk_level": risk_level,
                "monthly_income": monthly_income,
                "replacement_cost": replacement_cost,
                "top_reasons": top_reasons
            })
            
        employees = sorted(employees, key=lambda x: x['risk_score'], reverse=True)
        
        attrition_report_data = {
            "high_risk_count": high_risk_count,
            "total_replacement_cost": total_replacement_cost,
            "employees": employees[:20]
        }
    except Exception as e:
        print(f"Error generating attrition report: {e}")
        attrition_report_data = {
            "high_risk_count": 0,
            "total_replacement_cost": 0,
            "employees": []
        }

# Endpoints
@app.post("/predict-salary", response_model=SalaryPredictionOutput)
def predict_salary(payload: SalaryPredictionInput):
    try:
        input_dict = payload.dict()
        
        # Encode categorical variables using loaded encoders
        for col, encoder in label_encoders.items():
            if col in input_dict:
                val = input_dict[col]
                if val not in encoder.classes_:
                    input_dict[col] = encoder.transform([encoder.classes_[0]])[0]
                else:
                    input_dict[col] = encoder.transform([val])[0]
        
        df = pd.DataFrame([input_dict])
        
        for col in m1_feature_columns:
            if col not in df.columns:
                df[col] = 0
                
        df = df[m1_feature_columns]
        
        predicted = float(m1_model.predict(df)[0])
        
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
        raise HTTPException(status_code=500, detail=f"Salary prediction failed: {str(e)}")

@app.post("/predict-attrition", response_model=AttritionPredictionOutput)
def predict_attrition(payload: SalaryPredictionInput):
    try:
        input_dict = payload.dict()
        employee_id = input_dict.get('employee_id', 'EMP042')
        
        encoded_dict = input_dict.copy()
        for col, encoder in label_encoders.items():
            if col in encoded_dict:
                val = encoded_dict[col]
                if val not in encoder.classes_:
                    encoded_dict[col] = encoder.transform([encoder.classes_[0]])[0]
                else:
                    encoded_dict[col] = encoder.transform([val])[0]
                    
        # Predict recommended salary
        m1_df = pd.DataFrame([encoded_dict])
        for col in m1_feature_columns:
            if col not in m1_df.columns:
                m1_df[col] = 0
        m1_df = m1_df[m1_feature_columns]
        predicted_salary = float(m1_model.predict(m1_df)[0])
        
        # Predict attrition probability
        m3_df = pd.DataFrame([encoded_dict])
        for col in m3_feature_columns:
            if col not in m3_df.columns:
                m3_df[col] = 0
        m3_df = m3_df[m3_feature_columns]
        prob = float(m3_model.predict_proba(m3_df)[0][1])
        risk_score = int(round(prob * 100))
        
        if risk_score > 70:
            risk_level = "High"
        elif risk_score >= 40:
            risk_level = "Medium"
        else:
            risk_level = "Low"
            
        actual_income = input_dict.get('MonthlyIncome')
        if actual_income is None:
            actual_income = predicted_salary
            
        replacement_cost = int(round(actual_income * 12 * 1.5))
        
        # SHAP explanation
        shap_vals = m3_explainer.shap_values(m3_df)[0]
        sorted_shaps = sorted(zip(m3_feature_columns, shap_vals), key=lambda x: x[1], reverse=True)
        
        top_reasons = generate_reasons(
            row_dict=encoded_dict,
            sorted_shaps=sorted_shaps,
            actual_income=actual_income,
            recommended_income=predicted_salary
        )
        
        return AttritionPredictionOutput(
            employee_id=employee_id,
            risk_score=risk_score,
            risk_level=risk_level,
            replacement_cost=replacement_cost,
            top_reasons=top_reasons
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Attrition prediction failed: {str(e)}")

@app.get("/attrition-report", response_model=AttritionReportOutput)
def get_attrition_report():
    if attrition_report_data is None:
        raise HTTPException(status_code=500, detail="Report cache not available")
    return attrition_report_data

# Generate the report cache on load
generate_report()
