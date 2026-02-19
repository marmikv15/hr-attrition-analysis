# 👥 HR Employee Attrition Analysis — End-to-End BA Lifecycle

> **Role:** Business Analyst · People Analytics
> **Tools:** Python · Scikit-Learn · Random Forest · Matplotlib · Seaborn
> **Domain:** Human Resources / People Analytics / BFSI
> **BA Artefact:** Full Business Requirements Document (BRD) included ✅

---

## 🧩 Business Problem

HR leadership identified a **34.8% employee attrition rate** — nearly double the 15–18% industry benchmark. The cost of replacing a single employee is estimated at **1.5× their annual salary**. With no early-warning system, HR could only react after resignation letters were received.

The business needed:
- Root cause analysis: *Why* are employees leaving?
- Predictive model: *Who* is likely to leave next?
- Risk segmentation: Prioritised list of employees for proactive intervention
- A BRD to formalise requirements before implementation

---

## 🎯 Full BA Lifecycle Delivered

| Phase | Deliverable |
|-------|------------|
| **Discovery** | Stakeholder interviews; identified implicit requirements from exit data |
| **Requirements** | Full BRD with 10 functional requirements (MoSCoW), NFRs, risk register |
| **Analysis** | EDA across 20+ variables; attrition rates by dept, OT, tenure, salary |
| **Modelling** | Random Forest classifier (ROC-AUC: 0.633) for employee risk scoring |
| **Segmentation** | 3-tier risk classification: Low / Medium / High |
| **Recommendations** | Retention strategy per risk tier; high-risk employee export list |

---

## 📊 Key Findings

| Finding | Detail |
|---------|--------|
| Overall Attrition Rate | **34.8%** (vs 15–18% industry benchmark) |
| Highest Risk Dept | Research & Development — **36.4%** |
| Overtime Impact | Employees on OT leave at **47.6%** vs 29.5% without OT |
| Low Satisfaction Risk | Job Satisfaction = 1 → **40%+ attrition rate** |
| Early Tenure Risk | Employees with < 1 year tenure show highest departure rates |
| High-Risk Employees | **413 employees** flagged for proactive HR intervention |
| Model Performance | ROC-AUC: **0.633** |

### Top 5 Attrition Drivers (Feature Importance)
1. Monthly Income
2. Total Working Years
3. Distance From Home
4. Age
5. Years Since Last Promotion

---

## 📋 BRD Highlights

The `HR_Attrition_BRD.docx` file contains a **production-grade Business Requirements Document** including:

- ✅ Project overview and executive summary
- ✅ Business objectives with measurable targets
- ✅ Stakeholder register (HR Director, People Analytics Lead, Department Managers, HRBPs, IT)
- ✅ In-scope / Out-of-scope definition
- ✅ 10 Functional Requirements (FR-01 to FR-10) with MoSCoW prioritisation
- ✅ 6 Non-Functional Requirements (performance, security, privacy, accuracy, usability)
- ✅ Assumptions, dependencies, and risk register with mitigations
- ✅ Success criteria and KPI targets

> 📎 **This BRD demonstrates what separates a Business Analyst from a data scientist** — the ability to formalise a business problem into structured, stakeholder-aligned requirements before writing a single line of code.

---

## 📁 Repository Structure

```
hr-attrition-analysis/
│
├── hr_attrition_analysis.py       # Full analysis + prediction code
├── HR_Attrition_BRD.docx          # ⭐ Business Requirements Document
├── hr_attrition_dashboard.png     # 9-panel HR analytics dashboard
├── hr_attrition_data.csv          # Full employee dataset (1,470 records)
├── high_risk_employees.csv        # High-risk employee list for HR action
└── README.md
```

---

## 🔍 Dashboard Preview

![HR Attrition Dashboard](hr_attrition_dashboard.png)

**Panels include:**
- Attrition Rate by Department (vs company average)
- Overtime vs No-OT attrition comparison
- Top 10 Attrition Drivers (Feature Importance)
- Monthly Income distribution: Stayed vs Left
- Job Satisfaction vs Attrition Rate
- Attrition by Tenure Band
- Employee Risk Category Distribution
- Business Travel vs Attrition
- KPI Summary Box

---

## 💡 Retention Strategy Recommendations

| Risk Tier | Employees | Action |
|-----------|-----------|--------|
| 🔴 High Risk | 413 | Immediate 1-on-1 with manager + compensation review |
| 🟡 Medium Risk | 179 | Quarterly check-in + career development plan |
| 🟢 Low Risk | 878 | Standard engagement; monitor satisfaction scores |

**Priority interventions:**
1. **OT Policy Review** — employees on mandatory overtime leave at nearly 2× the rate of others
2. **Salary Band Audit** — lower income bracket employees show significantly higher departure rates
3. **Promotion Pipeline** — employees without promotion in 5+ years are statistically at-risk
4. **Hybrid/Commute Policy** — distance from home is a top predictor; remote flexibility could retain talent

---

## 🛠️ How to Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn

python hr_attrition_analysis.py
```

---

## 🏷️ Tags
`business-analyst` `hr-analytics` `people-analytics` `attrition` `random-forest` `brd` `requirements-document` `python` `scikit-learn` `retention-strategy` `stakeholder-management`
