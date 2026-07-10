import os
import json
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

# Module 7 Paths
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')
PIPELINE_STATUS_PATH = os.path.join(REPORTS_DIR, 'pipeline_status.json')
DRIFT_LOG_PATH = os.path.join(REPORTS_DIR, 'drift_log.json')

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

class SimulationInput(BaseModel):
    salary_hike_pct: float
    salary_hike_department: Optional[str] = None
    promotions: int = 0
    new_hires: int = 0

class SimulationOutput(BaseModel):
    original_headcount: int
    new_headcount: int
    original_annual_payroll: int
    new_annual_payroll: int
    budget_delta: int
    original_attrition_risk_pct: float
    new_attrition_risk_pct: float
    attrition_change: float
    still_at_risk: int
    simulation_summary: str

class PipelineStatusOutput(BaseModel):
    current_model_version: str
    current_rmse: float
    last_retrain_date: Optional[str]
    drift_detected: bool
    psi_score: float
    pipeline_stage: str
    total_runs: int
    model_registry_name: str

class DriftBatchEntry(BaseModel):
    batch: int
    psi_score: float
    drift_detected: bool
    action: str

class DriftReportOutput(BaseModel):
    batches: List[DriftBatchEntry]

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

# Simulation helper function (reuses loaded model objects in-memory)
def run_simulation(
    salary_hike_pct: float,
    salary_hike_department: str = None,
    promotions: int = 0,
    new_hires: int = 0
):
    # Load dataset
    data_path = os.path.join(BASE_DIR, 'data', 'ibm_hr.csv')
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")
    df_raw = pd.read_csv(data_path)
    
    # Preprocess
    df_encoded = df_raw.copy()
    columns_to_drop = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
    columns_to_drop = [col for col in columns_to_drop if col in df_encoded.columns]
    df_encoded = df_encoded.drop(columns=columns_to_drop)
    
    for col, encoder in label_encoders.items():
        if col in df_encoded.columns:
            df_encoded[col] = encoder.transform(df_encoded[col].astype(str))
            
    df_encoded['MonthlyIncome'] = df_encoded['MonthlyIncome'].astype(float)
    
    # Original metrics
    original_headcount = len(df_encoded)
    original_annual_payroll = int(df_encoded['MonthlyIncome'].sum() * 12)
    
    m3_df_orig = df_encoded[m3_feature_columns].copy()
    probs_orig = m3_model.predict_proba(m3_df_orig)[:, 1]
    original_high_risk_count = int(np.sum((probs_orig * 100) > 70))
    original_attrition_risk_pct = float(round((original_high_risk_count / original_headcount) * 100, 1))
    
    # Clone for simulation
    df_sim = df_encoded.copy()
    if 'Attrition' in df_sim.columns:
        df_sim = df_sim.drop(columns=['Attrition'])
        
    # Apply Salary Hike
    if salary_hike_pct > 0:
        if salary_hike_department and salary_hike_department.lower() != 'all':
            dept_str = "Research & Development" if salary_hike_department == "Engineering" else salary_hike_department
            try:
                dept_code = label_encoders['Department'].transform([dept_str])[0]
                mask = df_sim['Department'] == dept_code
                df_sim.loc[mask, 'MonthlyIncome'] = df_sim.loc[mask, 'MonthlyIncome'] * (1 + salary_hike_pct / 100)
            except Exception:
                pass
        else:
            df_sim['MonthlyIncome'] = df_sim['MonthlyIncome'] * (1 + salary_hike_pct / 100)
            
    # Apply Promotions
    if promotions > 0:
        eligible_mask = df_sim['YearsSinceLastPromotion'] > 2
        eligible_indices = df_sim[eligible_mask].sort_values(
            by=['PerformanceRating', 'YearsSinceLastPromotion'], 
            ascending=[False, False]
        ).index[:promotions]
        
        if len(eligible_indices) > 0:
            df_sim.loc[eligible_indices, 'JobLevel'] = np.minimum(df_sim.loc[eligible_indices, 'JobLevel'] + 1, 5)
            df_sim.loc[eligible_indices, 'MonthlyIncome'] = df_sim.loc[eligible_indices, 'MonthlyIncome'] * 1.2
            df_sim.loc[eligible_indices, 'YearsSinceLastPromotion'] = 0
            
    # Apply New Hires
    if new_hires > 0:
        medians = df_sim.median()
        new_rows = pd.DataFrame([medians] * new_hires)
        
        m1_df_new = new_rows[m1_feature_columns].copy()
        for col in m1_feature_columns:
            if col not in m1_df_new.columns:
                m1_df_new[col] = 0
        m1_df_new = m1_df_new[m1_feature_columns]
        
        predicted_salaries = m1_model.predict(m1_df_new)
        new_rows['MonthlyIncome'] = predicted_salaries
        
        df_sim = pd.concat([df_sim, new_rows], ignore_index=True)
        
    # Calculate simulated metrics
    new_headcount = len(df_sim)
    new_annual_payroll = int(df_sim['MonthlyIncome'].sum() * 12)
    budget_delta = new_annual_payroll - original_annual_payroll
    
    m3_df_sim = df_sim[m3_feature_columns].copy()
    for col in m3_feature_columns:
        if col not in m3_df_sim.columns:
            m3_df_sim[col] = 0
    m3_df_sim = m3_df_sim[m3_feature_columns]
    
    probs_sim = m3_model.predict_proba(m3_df_sim)[:, 1]
    new_high_risk_count = int(np.sum((probs_sim * 100) > 70))
    new_attrition_risk_pct = float(round((new_high_risk_count / new_headcount) * 100, 1))
    attrition_change = float(round(new_attrition_risk_pct - original_attrition_risk_pct, 1))
    
    still_at_risk = new_high_risk_count
    
    dept_display = salary_hike_department if salary_hike_department else "all departments"
    
    if attrition_change < 0:
        attr_desc = f"reduces attrition by {abs(attrition_change):.1f}%"
    elif attrition_change > 0:
        attr_desc = f"increases attrition by {attrition_change:.1f}%"
    else:
        attr_desc = "has no impact on attrition"
        
    abs_delta = abs(budget_delta)
    if abs_delta >= 10000000:
        value_str = f"₹{abs_delta/10000000:.1f}Cr"
    elif abs_delta >= 100000:
        value_str = f"₹{abs_delta/100000:.1f}L"
    else:
        value_str = f"₹{abs_delta}"
        
    cost_desc = f"a cost of {value_str}" if budget_delta >= 0 else f"a savings of {value_str}"
    
    summary = f"{salary_hike_pct}% hike to {dept_display} {attr_desc} at {cost_desc} annually"
    
    return {
        "original_headcount": original_headcount,
        "new_headcount": new_headcount,
        "original_annual_payroll": original_annual_payroll,
        "new_annual_payroll": new_annual_payroll,
        "budget_delta": budget_delta,
        "original_attrition_risk_pct": original_attrition_risk_pct,
        "new_attrition_risk_pct": new_attrition_risk_pct,
        "attrition_change": attrition_change,
        "still_at_risk": still_at_risk,
        "simulation_summary": summary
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

@app.post("/simulate-workforce", response_model=SimulationOutput)
def post_simulate_workforce(payload: SimulationInput):
    try:
        results = run_simulation(
            salary_hike_pct=payload.salary_hike_pct,
            salary_hike_department=payload.salary_hike_department,
            promotions=payload.promotions,
            new_hires=payload.new_hires
        )
        return SimulationOutput(**results)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Simulation failed: {str(e)}")

@app.get("/pipeline-status", response_model=PipelineStatusOutput)
def get_pipeline_status():
    if not os.path.exists(PIPELINE_STATUS_PATH):
        raise HTTPException(
            status_code=404,
            detail="Pipeline status not available. Run modules/m7_pipeline.py first."
        )
    try:
        with open(PIPELINE_STATUS_PATH, 'r', encoding='utf-8') as f:
            status = json.load(f)
        return PipelineStatusOutput(**status)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read pipeline status: {str(e)}")

@app.get("/drift-report", response_model=DriftReportOutput)
def get_drift_report():
    if not os.path.exists(DRIFT_LOG_PATH):
        raise HTTPException(
            status_code=404,
            detail="Drift report not available. Run modules/m7_pipeline.py first."
        )
    try:
        with open(DRIFT_LOG_PATH, 'r', encoding='utf-8') as f:
            drift_log = json.load(f)
        batches = [DriftBatchEntry(**entry) for entry in drift_log]
        return DriftReportOutput(batches=batches)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read drift report: {str(e)}")

# Generate the report cache on load
generate_report()
