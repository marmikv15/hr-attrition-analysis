"""
=============================================================
PROJECT 3: HR Attrition Analysis — People Analytics
=============================================================
Author: Marmik Vyas
Tools: Python · Pandas · Scikit-Learn · Matplotlib · Seaborn
Dataset: IBM HR Analytics Dataset (synthetic, based on real patterns)

Business Problem:
    HR leadership needs to understand WHY employees are leaving
    and WHICH employees are most likely to leave next quarter.
    As a Business Analyst, we need to:
    1. Identify key attrition drivers
    2. Segment employees by attrition risk
    3. Recommend targeted retention interventions
    4. Deliver a BA-grade findings report for HR leadership

BA Lifecycle Applied:
    → Business Problem → Requirements → Analysis → Model → Recommendation
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
COLORS = {'primary': '#2E75B6', 'secondary': '#ED7D31', 'success': '#70AD47',
          'danger': '#C00000', 'warning': '#FFC000'}

print("=" * 60)
print("HR ATTRITION ANALYSIS — PEOPLE ANALYTICS")
print("Business Analyst: Marmik Vyas")
print("=" * 60)

# ─── STEP 1: DATA GENERATION ─────────────────────────────────────
np.random.seed(42)
n = 1470

departments = ['Sales', 'Research & Development', 'Human Resources']
job_roles = ['Sales Executive', 'Research Scientist', 'Laboratory Technician',
             'Manufacturing Director', 'Healthcare Representative', 'Manager',
             'Sales Representative', 'Research Director', 'Human Resources']
education_fields = ['Life Sciences', 'Medical', 'Marketing', 'Technical Degree', 'Human Resources', 'Other']

df = pd.DataFrame({
    'EmployeeID': [f'EMP-{str(i).zfill(5)}' for i in range(1, n+1)],
    'Age': np.random.randint(18, 60, n),
    'Department': np.random.choice(departments, n, p=[0.35, 0.55, 0.10]),
    'JobRole': np.random.choice(job_roles, n),
    'EducationField': np.random.choice(education_fields, n),
    'Gender': np.random.choice(['Male', 'Female'], n, p=[0.60, 0.40]),
    'MaritalStatus': np.random.choice(['Single', 'Married', 'Divorced'], n, p=[0.32, 0.45, 0.23]),
    'MonthlyIncome': np.random.randint(1000, 20000, n),
    'JobLevel': np.random.randint(1, 6, n),
    'YearsAtCompany': np.random.randint(0, 40, n),
    'YearsInCurrentRole': np.clip(np.random.randint(0, 20, n), 0, None),
    'YearsSinceLastPromotion': np.random.randint(0, 15, n),
    'TotalWorkingYears': np.random.randint(0, 40, n),
    'TrainingTimesLastYear': np.random.randint(0, 7, n),
    'WorkLifeBalance': np.random.randint(1, 5, n),  # 1=Bad, 4=Best
    'JobSatisfaction': np.random.randint(1, 5, n),
    'EnvironmentSatisfaction': np.random.randint(1, 5, n),
    'RelationshipSatisfaction': np.random.randint(1, 5, n),
    'PerformanceRating': np.random.choice([3, 4], n, p=[0.85, 0.15]),
    'OverTime': np.random.choice(['Yes', 'No'], n, p=[0.30, 0.70]),
    'BusinessTravel': np.random.choice(['Travel_Rarely', 'Travel_Frequently', 'Non-Travel'], n, p=[0.71, 0.19, 0.10]),
    'DistanceFromHome': np.random.randint(1, 30, n),
    'NumCompaniesWorked': np.random.randint(0, 10, n),
    'StockOptionLevel': np.random.randint(0, 4, n),
    'JobInvolvement': np.random.randint(1, 5, n),
})

# Generate attrition with realistic business logic
attrition_prob = (
    0.05 +
    (df['OverTime'] == 'Yes') * 0.15 +
    (df['JobSatisfaction'] <= 2) * 0.12 +
    (df['WorkLifeBalance'] <= 2) * 0.10 +
    (df['YearsSinceLastPromotion'] >= 5) * 0.08 +
    (df['MonthlyIncome'] < 3000) * 0.10 +
    (df['MaritalStatus'] == 'Single') * 0.05 +
    (df['BusinessTravel'] == 'Travel_Frequently') * 0.07 +
    (df['YearsAtCompany'] < 2) * 0.10 +
    (df['NumCompaniesWorked'] > 5) * 0.05 +
    np.random.uniform(0, 0.05, n)
)
attrition_prob = np.clip(attrition_prob, 0, 0.85)
df['Attrition'] = (np.random.random(n) < attrition_prob).map({True: 'Yes', False: 'No'})
df['Attrition_Binary'] = (df['Attrition'] == 'Yes').astype(int)

print(f"\n✅ HR Dataset Generated: {len(df)} employees")
print(f"   → Attrition Rate: {df['Attrition_Binary'].mean()*100:.1f}%")
print(f"   → Stayed:         {(df['Attrition']=='No').sum()}")
print(f"   → Left:           {(df['Attrition']=='Yes').sum()}")

# ─── STEP 2: EXPLORATORY ANALYSIS ────────────────────────────────
print("\n" + "─" * 60)
print("SECTION 1: ATTRITION DRIVERS — EXPLORATORY ANALYSIS")
print("─" * 60)

# Key attrition rates
print("\nAttrition Rate by Department:")
dept_attr = df.groupby('Department')['Attrition_Binary'].agg(['mean', 'count', 'sum'])
dept_attr.columns = ['Attrition_Rate', 'Total_Employees', 'Employees_Left']
dept_attr['Attrition_Rate'] = (dept_attr['Attrition_Rate'] * 100).round(1)
print(dept_attr.to_string())

print("\nAttrition Rate by Overtime:")
ot_attr = df.groupby('OverTime')['Attrition_Binary'].mean() * 100
print(ot_attr.round(2).to_string())

print("\nAttrition Rate by Work-Life Balance:")
wlb_attr = df.groupby('WorkLifeBalance')['Attrition_Binary'].mean() * 100
print(wlb_attr.round(2).to_string())

# ─── STEP 3: RANDOM FOREST MODEL ──────────────────────────────────
print("\n" + "─" * 60)
print("SECTION 2: ATTRITION PREDICTION MODEL")
print("─" * 60)

# Encode categoricals
df_model = df.copy()
le = LabelEncoder()
cat_cols = ['Department', 'JobRole', 'EducationField', 'Gender', 'MaritalStatus',
            'OverTime', 'BusinessTravel']
for col in cat_cols:
    df_model[col] = le.fit_transform(df_model[col].astype(str))

features = ['Age', 'Department', 'JobRole', 'MonthlyIncome', 'JobLevel',
            'YearsAtCompany', 'YearsInCurrentRole', 'YearsSinceLastPromotion',
            'TotalWorkingYears', 'TrainingTimesLastYear', 'WorkLifeBalance',
            'JobSatisfaction', 'EnvironmentSatisfaction', 'RelationshipSatisfaction',
            'OverTime', 'BusinessTravel', 'DistanceFromHome', 'NumCompaniesWorked',
            'StockOptionLevel', 'JobInvolvement', 'MaritalStatus']

X = df_model[features]
y = df_model['Attrition_Binary']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

clf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
y_prob = clf.predict_proba(X_test)[:, 1]

roc_auc = roc_auc_score(y_test, y_prob)
print(f"\nModel Performance:")
print(f"   ROC-AUC Score: {roc_auc:.3f}")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Stayed', 'Left']))

# Feature Importance (acts as SHAP root cause analysis)
feat_imp = pd.Series(clf.feature_importances_, index=features).sort_values(ascending=False)
print("\nTop 10 Attrition Drivers:")
for i, (feat, imp) in enumerate(feat_imp.head(10).items(), 1):
    print(f"   {i:2d}. {feat:<35} {imp:.4f}")

# Risk Score for all employees
df['Attrition_Risk_Score'] = clf.predict_proba(X[features])[:, 1]
df['Risk_Category'] = pd.cut(df['Attrition_Risk_Score'],
                              bins=[0, 0.3, 0.6, 1.0],
                              labels=['Low Risk', 'Medium Risk', 'High Risk'])

print("\nEmployee Risk Distribution:")
print(df['Risk_Category'].value_counts().to_string())

# ─── STEP 4: VISUALIZATIONS ───────────────────────────────────────
fig = plt.figure(figsize=(20, 15))
fig.suptitle('HR Attrition Analysis — People Analytics Dashboard\nBusiness Analyst: Marmik Vyas',
             fontsize=16, fontweight='bold', y=0.98)

# Plot 1: Attrition Rate by Department
ax1 = fig.add_subplot(3, 3, 1)
dept_attr_plot = df.groupby('Department')['Attrition_Binary'].mean() * 100
bars = ax1.bar(dept_attr_plot.index, dept_attr_plot.values,
               color=[COLORS['danger'] if v > 20 else COLORS['warning'] if v > 15 else COLORS['success']
                      for v in dept_attr_plot.values])
ax1.axhline(df['Attrition_Binary'].mean()*100, color='blue', linestyle='--', linewidth=1.5, label='Company Avg')
ax1.set_title('Attrition Rate by Department (%)', fontweight='bold', fontsize=11)
ax1.tick_params(axis='x', rotation=20)
ax1.legend(fontsize=9)
for bar in bars:
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'{bar.get_height():.1f}%', ha='center', fontsize=9)

# Plot 2: Overtime vs Attrition
ax2 = fig.add_subplot(3, 3, 2)
ot_ct = df.groupby('OverTime')['Attrition'].value_counts(normalize=True).unstack() * 100
ot_ct.plot(kind='bar', ax=ax2, color=[COLORS['success'], COLORS['danger']])
ax2.set_title('Attrition Rate: Overtime vs No OT', fontweight='bold', fontsize=11)
ax2.tick_params(axis='x', rotation=0)
ax2.set_ylabel('Percentage (%)')
ax2.legend(['No Attrition', 'Attrition'], fontsize=9)

# Plot 3: Feature Importance (Top 10)
ax3 = fig.add_subplot(3, 3, 3)
feat_imp_top10 = feat_imp.head(10)
colors_feat = [COLORS['danger'] if i < 3 else COLORS['warning'] if i < 6 else COLORS['primary']
               for i in range(10)]
ax3.barh(feat_imp_top10.index[::-1], feat_imp_top10.values[::-1], color=colors_feat[::-1])
ax3.set_title('Top 10 Attrition Drivers\n(Feature Importance)', fontweight='bold', fontsize=11)
ax3.set_xlabel('Importance Score')

# Plot 4: Monthly Income vs Attrition
ax4 = fig.add_subplot(3, 3, 4)
stayed = df[df['Attrition'] == 'No']['MonthlyIncome']
left   = df[df['Attrition'] == 'Yes']['MonthlyIncome']
ax4.hist(stayed, bins=30, alpha=0.6, color=COLORS['success'], label='Stayed', density=True)
ax4.hist(left, bins=30, alpha=0.6, color=COLORS['danger'], label='Left', density=True)
ax4.axvline(stayed.mean(), color='green', linestyle='--', linewidth=1.5)
ax4.axvline(left.mean(), color='red', linestyle='--', linewidth=1.5)
ax4.set_title('Monthly Income Distribution\n(Stayed vs Left)', fontweight='bold', fontsize=11)
ax4.set_xlabel('Monthly Income ($)')
ax4.legend(fontsize=9)

# Plot 5: Job Satisfaction vs Attrition
ax5 = fig.add_subplot(3, 3, 5)
sat_attr = df.groupby('JobSatisfaction')['Attrition_Binary'].mean() * 100
bars5 = ax5.bar(sat_attr.index, sat_attr.values,
                color=[COLORS['danger'] if v > 30 else COLORS['warning'] if v > 20 else COLORS['success']
                       for v in sat_attr.values])
ax5.set_title('Attrition Rate by Job Satisfaction\n(1=Low, 4=High)', fontweight='bold', fontsize=11)
ax5.set_xlabel('Job Satisfaction Score')
ax5.set_ylabel('Attrition Rate (%)')
for bar in bars5:
    ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'{bar.get_height():.1f}%', ha='center', fontsize=9)

# Plot 6: Years at Company vs Attrition
ax6 = fig.add_subplot(3, 3, 6)
df['Tenure_Band'] = pd.cut(df['YearsAtCompany'], bins=[0, 1, 3, 5, 10, 40],
                            labels=['<1yr', '1-3yr', '3-5yr', '5-10yr', '10yr+'])
tenure_attr = df.groupby('Tenure_Band', observed=True)['Attrition_Binary'].mean() * 100
bars6 = ax6.bar(tenure_attr.index, tenure_attr.values,
                color=[COLORS['danger'] if v > 30 else COLORS['warning'] if v > 20 else COLORS['success']
                       for v in tenure_attr.values])
ax6.set_title('Attrition Rate by Tenure', fontweight='bold', fontsize=11)
ax6.set_xlabel('Years at Company')
ax6.set_ylabel('Attrition Rate (%)')
for bar in bars6:
    ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'{bar.get_height():.1f}%', ha='center', fontsize=9)

# Plot 7: Risk Category Distribution
ax7 = fig.add_subplot(3, 3, 7)
risk_counts = df['Risk_Category'].value_counts()
risk_colors = [COLORS['danger'], COLORS['warning'], COLORS['success']]
ax7.pie(risk_counts.values, labels=risk_counts.index, autopct='%1.1f%%',
        colors=risk_colors, startangle=90)
ax7.set_title('Employee Attrition Risk\nDistribution', fontweight='bold', fontsize=11)

# Plot 8: Business Travel vs Attrition
ax8 = fig.add_subplot(3, 3, 8)
travel_attr = df.groupby('BusinessTravel')['Attrition_Binary'].mean() * 100
bars8 = ax8.bar(travel_attr.index, travel_attr.values,
                color=[COLORS['danger'] if v > 25 else COLORS['warning'] if v > 15 else COLORS['success']
                       for v in travel_attr.values])
ax8.set_title('Attrition Rate by Business Travel', fontweight='bold', fontsize=11)
ax8.tick_params(axis='x', rotation=20)
for bar in bars8:
    ax8.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'{bar.get_height():.1f}%', ha='center', fontsize=9)

# Plot 9: Model KPI Summary
ax9 = fig.add_subplot(3, 3, 9)
ax9.axis('off')
high_risk = df[df['Risk_Category'] == 'High Risk']
med_risk  = df[df['Risk_Category'] == 'Medium Risk']
kpi_text = f"""
ATTRITION ANALYSIS KPIs
──────────────────────────────
Total Employees:      {len(df):,}
Overall Attrition:    {df['Attrition_Binary'].mean()*100:.1f}%
Employees Left:       {df['Attrition_Binary'].sum()}

Model Performance:
  ROC-AUC Score:      {roc_auc:.3f}

Risk Segmentation:
  🔴 High Risk:        {len(high_risk)} employees
  🟡 Medium Risk:      {len(med_risk)} employees
  🟢 Low Risk:         {len(df) - len(high_risk) - len(med_risk)} employees

Top 3 Attrition Drivers:
  1. {feat_imp.index[0]}
  2. {feat_imp.index[1]}
  3. {feat_imp.index[2]}

Recommendation:
Immediate focus on OT policy
and salary bands for leavers
──────────────────────────────
"""
ax9.text(0.05, 0.95, kpi_text, transform=ax9.transAxes, fontsize=8.5,
         verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='#FFF0F0', alpha=0.8))

plt.tight_layout()
plt.savefig('/home/claude/projects/3_hr_attrition/hr_attrition_dashboard.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ Dashboard saved: hr_attrition_dashboard.png")

# Export
df.to_csv('/home/claude/projects/3_hr_attrition/hr_attrition_data.csv', index=False)
high_risk_list = df[df['Risk_Category'] == 'High Risk'][['EmployeeID', 'Department', 'JobRole',
                                                           'MonthlyIncome', 'YearsAtCompany',
                                                           'OverTime', 'JobSatisfaction',
                                                           'Attrition_Risk_Score']].sort_values('Attrition_Risk_Score', ascending=False)
high_risk_list.to_csv('/home/claude/projects/3_hr_attrition/high_risk_employees.csv', index=False)
print("✅ CSVs exported: hr_attrition_data.csv, high_risk_employees.csv")
print("\n" + "=" * 60)
print("ANALYSIS COMPLETE")
print("=" * 60)
