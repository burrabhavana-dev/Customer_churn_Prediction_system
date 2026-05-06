
# Telco Customer Churn Prediction

## Tech Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook / Google Colab

## Project Overview
This project focuses on building and evaluating machine learning models to predict customer churn in a telecommunications company. By accurately identifying customers likely to churn, the company can proactively implement retention strategies, thereby reducing customer attrition and improving long-term profitability. The analysis involves exploratory data analysis (EDA), extensive data preprocessing, feature engineering, and the training of various classification models.

## Business Problem
Customer churn is a significant challenge for telecommunication companies, leading to substantial revenue loss. The objective is to develop a predictive model that can identify customers at high risk of churning. This enables the business to:
- **Proactively engage** with at-risk customers through targeted offers or support.
- **Optimize marketing spend** by focusing retention efforts on those most likely to respond.
- **Improve customer satisfaction** by addressing potential issues before they lead to churn.
- **Gain insights** into the key drivers of churn to inform product development and service improvements.

## Business Impact
This system helps telecom companies:
- Identify high-risk customers early
- Reduce customer attrition
- Improve retention strategies
- Optimize marketing and customer support costs
- Understand key churn-driving factors

## Dataset Explanation
The dataset used is the IBM Telco Customer Churn dataset, which contains information about a fictional telecommunications company's customers. Each row represents a customer, and columns contain customer attributes and whether they churned. Key columns include:
- `customerID`: Unique identifier for each customer.
- `gender`: Customer's gender.
- `SeniorCitizen`: Whether the customer is a senior citizen (1) or not (0).
- `Partner`: Whether the customer has a partner.
- `Dependents`: Whether the customer has dependents.
- `tenure`: Number of months the customer has stayed with the company.
- `PhoneService`: Whether the customer has phone service.
- `MultipleLines`: Whether the customer has multiple lines.
- `InternetService`: Customer's internet service provider (DSL, Fiber optic, No).
- `OnlineSecurity`: Whether the customer has online security service.
- `OnlineBackup`: Whether the customer has online backup service.
- `DeviceProtection`: Whether the customer has device protection service.
- `TechSupport`: Whether the customer has tech support service.
- `StreamingTV`: Whether the customer has streaming TV service.
- `StreamingMovies`: Whether the customer has streaming movies service.
- `Contract`: The contract term of the customer (Month-to-month, One year, Two year).
- `PaperlessBilling`: Whether the customer has paperless billing.
- `PaymentMethod`: The customer's payment method.
- `MonthlyCharges`: The amount charged to the customer monthly.
- `TotalCharges`: The total amount charged to the customer.
- `Churn`: Whether the customer churned or not (Yes or No) - **This is our target variable**

## ML Workflow
The project follows a robust machine learning workflow designed to ensure effective model development and reliable evaluation:
1.  **Data Loading:** The IBM Telco Customer Churn dataset was loaded, providing foundational data for analysis.
2.  **Exploratory Data Analysis (EDA):** Initial analysis was performed to understand data distributions, relationships between variables, and to identify initial churn patterns, including the overall churn distribution.
3.  **Data Preprocessing:** This critical step involved:
    -   **Handling Missing Values:** Specifically, `TotalCharges` was converted to numeric, and a small number of rows with missing values were dropped.
    -   **Categorical Encoding:** Nominal categorical features were transformed using One-Hot Encoding (`drop_first=True` to avoid multicollinearity), and the binary target variable `Churn` was mapped to 0s and 1s.
4.  **Feature Engineering:** Five new features were created to enhance the model's predictive power by capturing more nuanced aspects of customer behavior: `Tenure_Buckets`, `Total_Services`, `Monthly_Charge_Per_Tenure`, `Has_Fiber_Optic_Internet`, and `PaymentMethod_Electronic_Check`.
5.  **Feature Scaling:** Numerical features (`tenure`, `MonthlyCharges`, `TotalCharges`, `Total_Services`, `Monthly_Charge_Per_Tenure`) were scaled using `StandardScaler` to normalize their ranges, which is essential for algorithms sensitive to feature magnitudes.
6.  **Data Splitting:** The dataset was strategically divided into Training (60%), Validation (20%), and Test (20%) sets, ensuring stratification by the `Churn` variable to maintain consistent class distributions across subsets.
7.  **Model Training & Evaluation:** Multiple classification models were trained on the training data and assessed using a comprehensive set of metrics on the test data.
8.  **Comparative Analysis:** The performance of all trained models was compared to identify the most suitable model for churn prediction, considering both predictive power and interpretability.

## Models Used
Four distinct classification models were trained and rigorously evaluated to capture various aspects of customer churn behavior:
1.  **Logistic Regression:** A fundamental linear model, chosen as a robust baseline. It provides easily interpretable coefficients, indicating the linear relationship between features and the log-odds of churn, and showed strong Recall in this analysis.
2.  **Decision Tree Classifier:** A non-linear, highly interpretable model that makes decisions based on hierarchical rules derived from feature values. While prone to overfitting, it offers clear insights into decision paths.
3.  **Random Forest Classifier:** An ensemble learning method that constructs multiple decision trees during training and outputs the mode of the classes. It significantly reduces overfitting compared to single decision trees and generally provides strong predictive performance and feature importances.
4.  **Gradient Boosting Classifier:** A powerful ensemble technique that builds trees sequentially, where each new tree aims to correct the errors of the preceding ones. This iterative approach often leads to very high predictive accuracy, particularly on tabular datasets.

## Evaluation Metrics
Given the **imbalanced nature** of churn datasets (typically, fewer churners than non-churners), traditional accuracy alone can be highly misleading. For instance, a model predicting no churn for all customers could achieve high accuracy if churners are a small minority, but would be useless for identifying actual churn risks. Therefore, a comprehensive set of evaluation metrics, with a particular focus on the minority class (churners), was used:
-   **Accuracy:** Measures the overall correctness of the model's predictions. While useful for balanced datasets, it's less informative for imbalanced ones.
-   **Precision:** The proportion of positive identifications (predicted churners) that were actually correct. High precision minimizes false positives.
-   **Recall (Sensitivity):** The proportion of actual positive cases (actual churners) that were correctly identified by the model. **For churn prediction, a high recall is often prioritized** as it means the model is effective at catching a large percentage of at-risk customers. Missing a churner (False Negative) can be more costly (lost revenue) than incorrectly flagging a non-churner (False Positive, which can be managed with targeted retention efforts).
-   **F1-score:** The harmonic mean of Precision and Recall. It provides a balanced measure, especially valuable when there's an uneven class distribution, indicating a good balance between identifying positive cases and having correct positive predictions.
-   **ROC-AUC (Receiver Operating Characteristic - Area Under the Curve):** Measures the model's ability to distinguish between classes across various classification thresholds. A higher AUC indicates better discrimination between churners and non-churners. This metric is also robust to class imbalance.

## Results
This project successfully developed and evaluated multiple machine learning models to predict customer churn, providing actionable insights for retention strategies.

### Best Performing Model:
Based on the comprehensive evaluation, **Logistic Regression** emerged as the most effective model for this churn prediction task, particularly when prioritizing the identification of actual churners (high recall).

### Performance Highlights (Logistic Regression):
-   **Accuracy:** 72.14%
-   **Precision:** 48.50%
-   **Recall:** 77.81% (Highest among all models, indicating excellent ability to identify actual churners)
-   **F1-score:** 59.75% (Highest among all models, reflecting a good balance between precision and recall)
-   **ROC-AUC:** 0.8338 (Strong discriminative power)

### Key Findings & Business Insights:
-   **Contract Type is Crucial:** Customers on **month-to-month contracts** are significantly more prone to churning compared to those with longer-term commitments (one-year or two-year).
-   **Internet Service Matters:** Customers subscribed to **Fiber Optic internet service** exhibit a higher churn rate, suggesting potential issues with service satisfaction or increased competitiveness in this segment.
-   **High Monthly Charges:** There is a clear correlation between **higher monthly charges** and an increased probability of customer churn, possibly indicating price sensitivity.
-   **Tenure as a Loyalty Indicator:** **Shorter tenure** (new customers) is strongly associated with a higher likelihood of churning, while customers with **longer tenures** demonstrate greater loyalty.
-   **Service Bundling Enhances Retention:** Customers who subscribe to a **greater number of additional services** (e.g., online security, streaming) show a stronger tendency to remain with the company, highlighting the value of bundled offerings.
-   **Payment Method Behavior:** Customers utilizing **Electronic Check** payment methods are more likely to churn, possibly due to a lower perceived commitment or 'stickiness'.


## Business Insights
Through extensive Exploratory Data Analysis (EDA) and model-derived feature importances, several key factors influencing customer churn were identified across the models:

-   **Tenure:** Both very short-term (new) customers and customers approaching the end of longer contracts showed distinct churn patterns. Shorter tenure customers (especially within the first year) are highly susceptible to churn, emphasizing the need for robust onboarding and early engagement strategies. Conversely, customers with long tenures (e.g., 'Contract_Two year') generally exhibit higher loyalty.
-   **Internet Service Type (Fiber Optic):** Customers with Fiber optic internet service exhibited a notably higher churn propensity. This could indicate higher expectations from these customers, intensified competition in the high-speed internet market, or specific service quality issues related to fiber optics.
-   **Contract Type (Month-to-Month):** Customers on month-to-month contracts are significantly more likely to churn compared to those with one-year or two-year commitments. This clearly demonstrates that contract duration is a strong indicator of customer commitment and loyalty.
-   **Payment Method (Electronic Check):** Usage of electronic check as a payment method was consistently associated with a higher churn rate. This suggests a potentially lower financial 'stickiness' or commitment compared to automated payment methods.
-   **Total Charges & Monthly Charges:** While both were important, the `Monthly_Charge_Per_Tenure` engineered feature proved insightful, indicating the average historical spending and potential sensitivity to recent price changes. Higher `MonthlyCharges` (especially without corresponding service value) often correlate with higher churn.
-   **Total Services:** Customers subscribing to fewer additional services generally showed a higher likelihood of churning. This highlights that bundling services can increase customer 'stickiness' and perceived value.
-   **Senior Citizens & Dependents:** Senior citizens and customers without dependents sometimes exhibit different churn behaviors, which could be linked to different needs and financial considerations.

## Future Improvements
- Deploy using Streamlit or Flask
- Build real-time churn prediction dashboard
- Integrate explainable AI (SHAP/LIME)
- Automate retraining pipeline
- Add customer segmentation module

## Project Structure
Customer-Churn-Project/
│
├── data/
├── notebooks/
├── images/
├── README.md
└── .gitignore

## How to Run
1. Clone the repository
2. Install dependencies
3. Open notebook
4. Run all cells sequentially

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

