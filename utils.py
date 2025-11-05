# src/utils.py
def add_derived_features(df):
    if 'requested_amount' in df.columns and 'monthly_salary' in df.columns:
        df['affordability_ratio'] = df['monthly_salary'] / (df['requested_amount'].replace(0,1))
    if 'current_emi_amount' in df.columns and 'other_monthly_expenses' in df.columns and 'monthly_salary' in df.columns:
        df['debt_to_income'] = (df['current_emi_amount'] + df['other_monthly_expenses']) / (df['monthly_salary'].replace(0,1))
    return df
