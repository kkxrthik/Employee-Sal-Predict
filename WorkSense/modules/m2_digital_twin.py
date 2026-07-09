import os
import pandas as pd
import numpy as np
import joblib

def simulate_workforce(
    salary_hike_pct: float,
    salary_hike_department: str = None,
    promotions: int = 0,
    new_hires: int = 0
):
    # Define relative paths
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(BASE_DIR, 'data', 'ibm_hr.csv')
    model_dir = os.path.join(BASE_DIR, 'models')
    
    # Load model artifacts
    m1_model = joblib.load(os.path.join(model_dir, 'm1_salary_model.joblib'))
    label_encoders = joblib.load(os.path.join(model_dir, 'label_encoders.joblib'))
    m1_feature_columns = joblib.load(os.path.join(model_dir, 'feature_columns.joblib'))
    
    m3_model = joblib.load(os.path.join(model_dir, 'm3_attrition_model.joblib'))
    m3_feature_columns = joblib.load(os.path.join(model_dir, 'm3_feature_columns.joblib'))
    
    # Load raw dataset
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")
    df_raw = pd.read_csv(data_path)
    
    # Apply label encoding
    df_encoded = df_raw.copy()
    columns_to_drop = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
    columns_to_drop = [col for col in columns_to_drop if col in df_encoded.columns]
    df_encoded = df_encoded.drop(columns=columns_to_drop)
    
    for col, encoder in label_encoders.items():
        if col in df_encoded.columns:
            df_encoded[col] = encoder.transform(df_encoded[col].astype(str))
            
    # Cast MonthlyIncome to float to prevent pandas dtype insertion warnings
    df_encoded['MonthlyIncome'] = df_encoded['MonthlyIncome'].astype(float)
    
    # Calculate original metrics
    original_headcount = len(df_encoded)
    original_annual_payroll = int(df_encoded['MonthlyIncome'].sum() * 12)
    
    # Run M3 attrition model on original workforce to get base risk count
    m3_df_orig = df_encoded[m3_feature_columns].copy()
    probs_orig = m3_model.predict_proba(m3_df_orig)[:, 1]
    original_high_risk_count = int(np.sum((probs_orig * 100) > 70))
    original_attrition_risk_pct = float(round((original_high_risk_count / original_headcount) * 100, 1))
    
    # Create mutable copy for simulation and drop Attrition column to avoid non-numeric median calculations
    df_sim = df_encoded.copy()
    if 'Attrition' in df_sim.columns:
        df_sim = df_sim.drop(columns=['Attrition'])
    
    # Parameter 1: Salary Hike
    if salary_hike_pct > 0:
        if salary_hike_department and salary_hike_department.lower() != 'all':
            # Map Engineering to Research & Development
            dept_str = "Research & Development" if salary_hike_department == "Engineering" else salary_hike_department
            try:
                dept_code = label_encoders['Department'].transform([dept_str])[0]
                mask = df_sim['Department'] == dept_code
                df_sim.loc[mask, 'MonthlyIncome'] = df_sim.loc[mask, 'MonthlyIncome'] * (1 + salary_hike_pct / 100)
            except Exception as e:
                print(f"Warning: Department '{salary_hike_department}' not recognized. No salary hikes applied.")
        else:
            df_sim['MonthlyIncome'] = df_sim['MonthlyIncome'] * (1 + salary_hike_pct / 100)
            
    # Parameter 2: Promotions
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
            
    # Parameter 3: New Hires
    if new_hires > 0:
        medians = df_sim.median()
        new_rows = pd.DataFrame([medians] * new_hires)
        
        # Predict MonthlyIncome for new hires using M1 model
        m1_df_new = new_rows[m1_feature_columns].copy()
        for col in m1_feature_columns:
            if col not in m1_df_new.columns:
                m1_df_new[col] = 0
        m1_df_new = m1_df_new[m1_feature_columns]
        
        predicted_salaries = m1_model.predict(m1_df_new)
        new_rows['MonthlyIncome'] = predicted_salaries
        
        df_sim = pd.concat([df_sim, new_rows], ignore_index=True)
        
    # Calculate modified metrics
    new_headcount = len(df_sim)
    new_annual_payroll = int(df_sim['MonthlyIncome'].sum() * 12)
    budget_delta = new_annual_payroll - original_annual_payroll
    
    # Run M3 attrition model on modified workforce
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
    
    # Generate simulation summary
    dept_display = salary_hike_department if salary_hike_department else "all departments"
    
    # Attrition change description
    if attrition_change < 0:
        attr_desc = f"reduces attrition by {abs(attrition_change):.1f}%"
    elif attrition_change > 0:
        attr_desc = f"increases attrition by {attrition_change:.1f}%"
    else:
        attr_desc = "has no impact on attrition"
        
    # Budget delta description in Crores (1 Cr = 10,000,000) or Lakhs (1 L = 100,000)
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

if __name__ == '__main__':
    # Run a test simulation matching user parameters
    print("Running test simulation...")
    results = simulate_workforce(
        salary_hike_pct=15.0,
        salary_hike_department="Engineering",
        promotions=30,
        new_hires=50
    )
    import json
    print(json.dumps(results, indent=2))
