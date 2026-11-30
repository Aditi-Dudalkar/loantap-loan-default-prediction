# LoanTap – Loan Default Prediction

## Project Overview

This project focuses on predicting whether a borrower is likely to fully repay a personal loan or default on it using historical loan data.

LoanTap, a financial lending platform, can use predictive analytics to improve its underwriting process, identify potentially risky borrowers, and make more informed lending decisions.

The project follows an end-to-end Machine Learning workflow, covering exploratory data analysis, data preprocessing, feature engineering, Logistic Regression, model evaluation, threshold optimization, and business recommendations.

## Business Problem

The objective is to build a classification model that predicts loan repayment outcomes:

- **Fully Paid:** The borrower has successfully repaid the loan.
- **Charged Off:** The borrower has defaulted on the loan.

The primary focus is identifying potential defaulters while balancing the risk of incorrectly flagging borrowers who would successfully repay their loans.

## Dataset Overview

- **Dataset:** `logistic_regression.csv`
- **Original records:** 396,030
- **Original features:** 27
- **Target variable:** `loan_status`
- **Problem type:** Binary Classification

The dataset contains borrower demographics, employment details, credit history, loan characteristics, and repayment information.

## Tools and Technologies

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Statsmodels
- Google Colab
- Logistic Regression

## Project Workflow

### 1. Exploratory Data Analysis

- Analyzed dataset dimensions, data types, missing values, and duplicates.
- Studied the target variable distribution and identified class imbalance.
- Performed univariate and bivariate analysis.
- Examined loan characteristics such as loan amount, interest rate, term, grade, and purpose.
- Analyzed correlations between numerical features.
- Investigated relationships between borrower characteristics and loan defaults.

**Key findings:**
- Approximately 19.61% of borrowers had charged-off loans.
- Default rates increased across loan grades, from 6.29% for Grade A to 47.84% for Grade G.
- 60-month loans had a higher observed default rate (31.94%) than 36-month loans (15.77%).
- Small-business loans showed a relatively high default rate of 29.45%.

### 2. Data Preprocessing and Feature Engineering

- Handled missing numerical values using median imputation.
- Handled missing categorical values using an `Unknown` category.
- Verified and removed duplicate records.
- Performed stratified train-test splitting (80:20).
- Extracted `issue_year` and `credit_history_months` from date features.
- Removed redundant and high-cardinality features.
- Applied percentile-based capping to selected numerical features.
- Applied logarithmic transformation to annual income.
- Encoded categorical variables using ordinal, binary, and one-hot encoding.
- Applied StandardScaler to numerical features.

The final dataset contained 39 features.

### 3. Model Building and Evaluation

A Logistic Regression classifier was trained as the baseline model.

The positive class was defined as **Charged Off**, since identifying potential defaulters is the primary business objective.

Baseline test performance at a classification threshold of 0.5:

| Metric | Score |
|---|---:|
| Accuracy | 80.58% |
| Precision | 53.05% |
| Sensitivity (Recall) | 8.68% |
| Specificity | 98.13% |
| F1-score | 14.91% |

Although the model achieved approximately 80.58% accuracy, its sensitivity was low, indicating that it failed to identify most actual defaulters.

### 4. Model Optimization and Evaluation

Evaluated different probability classification thresholds to understand the trade-off between identifying defaulters and incorrectly flagging fully paid borrowers.

The threshold of 0.3 performed better than the baseline threshold of 0.5 in terms of default detection.

**Optimized test performance at a threshold of 0.3:**

| Metric | Score |
|---|---:|
| Accuracy | 76.92% |
| Precision | 40.23% |
| Sensitivity (Recall) | 36.40% |
| Specificity | 86.81% |
| F1-score | 38.22% |
| ROC-AUC | 0.7123 |
| Average Precision | 0.3735 |

The lower threshold improved sensitivity from 8.68% to 36.40% and F1-score from 14.91% to 38.22%.

However, this improvement came at the cost of lower precision, specificity, and accuracy.

The ROC-AUC score of 0.7123 indicates moderate ability to distinguish between defaulters and fully paid borrowers.

### 5. Feature Importance and Business Recommendations

Analyzed Logistic Regression coefficients to understand how different features were associated with predicted default risk.

Some influential features included:

- Application type
- Home ownership
- Loan sub-grade
- Loan purpose
- Interest rate
- Annual income

The analysis highlighted the importance of credit risk grades, loan characteristics, and borrower financial information in underwriting decisions.

**Business recommendations:**

- Implement risk-based underwriting using multiple borrower and loan characteristics.
- Apply additional affordability checks for longer-term loans.
- Monitor higher-risk loan categories, including small-business loans.
- Evaluate alternative classification models to improve default detection.
- Establish continuous monitoring of repayment behaviour and model performance.

## Key Learnings

- Understanding class imbalance and why accuracy alone can be misleading.
- Performing exploratory data analysis on a large financial dataset.
- Handling missing values, outliers, skewness, and categorical variables.
- Preventing data leakage during preprocessing and feature scaling.
- Building and evaluating a Logistic Regression classification model.
- Understanding the trade-off between precision and recall.
- Using ROC-AUC and Precision-Recall analysis for imbalanced classification.
- Translating analytical findings into actionable business recommendations.

## Conclusion

The Logistic Regression model demonstrated moderate discriminatory ability, with a ROC-AUC of 0.7123.

Lowering the classification threshold improved the model's ability to identify potential defaulters, but the model still missed a substantial proportion of actual defaults.

Therefore, the model should be treated as a decision-support tool rather than a standalone loan approval or rejection system.

Further improvements through alternative models, additional validation, threshold selection based on business costs, and continuous monitoring would be necessary before production deployment.

## Project Structure

```text
loantap-loan-default-prediction/
│
├── loantap_loan_default_prediction.ipynb
├── logistic_regression.csv
└── README.md
```

*Note: Update the notebook and dataset filenames in this structure to match the files you actually upload. Include the dataset only if its source and sharing permissions allow redistribution.*
