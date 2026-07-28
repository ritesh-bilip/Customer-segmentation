# 🛍️ E-Commerce VIP Customer Predictor

An end-to-end Machine Learning pipeline and Streamlit web application designed to predict whether an e-commerce customer will become a **High-Value VIP** based on their behavioral purchasing footprint. 

By prioritizing **Precision** and probabilistic classification, this framework prevents false-positive VIP classification, ensuring enterprise marketing budgets are spent efficiently.

---

## 📌 Project Overview
In e-commerce, treat every customer like a VIP dilutes loyalty program benefits and wastes marketing spend. Conversely, missing real high-value shoppers leads to customer churn. 

This project cleans over **540,000 raw transaction logs** from the `OnlineRetail` dataset, builds customer-level aggregated features, evaluates multiple machine learning classifiers, and deploys an interactive **Streamlit Dashboard** that maps real-time model predictions to automated business strategies.

---

## ⚙️ How It Works

### 1. Data Preprocessing & Outlier Handling
* **Data Cleaning:** Filtered out 135,000+ missing `CustomerID` records and non-positive transactional anomalies (returns/cancellations where `Quantity <= 0` or `UnitPrice <= 0`).
* **Winsorization (Capping Outliers):** Extreme outliers stretching feature scales were capped using IQR boundaries:
  * `Quantity`: Upper capped at **27 items**.
  * `UnitPrice`: Upper capped at **$7.50**.
* **Scaling:** `StandardScaler` applied to prevent distance and likelihood calculation bias.

### 2. Feature Engineering
Raw transaction-level records were aggregated per unique `CustomerID` into behavioral profiles:
* **Recency:** Days elapsed between the customer's last purchase and the database max date context.
* **Total Quantity:** Cumulative product volume purchased.
* **Average Quantity:** Average line-item volume per order.
* **Average Price:** Average unit price of products selected.

### 3. Model Architecture & Comparison
We evaluated 7 classification algorithms on an 80/20 train-test split. While tree-based ensembles suffered from low Precision (~61-64%), **Gaussian Naive Bayes** achieved the optimal balance for business deployment.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Naive Bayes** 🏆 | **88.17%** | **89.62%** | 86.33% | **87.95%** | 0.939 |
| **Support Vector Machine (SVC)** | 85.17% | 78.44% | 97.00% | 86.74% | 0.971 |
| **Logistic Regression** | 83.17% | 75.06% | 99.33% | 85.51% | **0.975** |
| **K-Nearest Neighbors (KNN)** | 83.17% | 75.06% | 99.33% | 85.51% | 0.975 |
| **Decision Tree** | 72.00% | 64.10% | 100.00% | 78.13% | 0.847 |
| **XGBoost Classifier** | 69.33% | 62.03% | 99.67% | 76.47% | 0.941 |
| **Random Forest** | 69.17% | 61.90% | 99.67% | 76.37% | 0.960 |

### 4. Interactive Streamlit App
The Streamlit app allows marketing teams to input customer metrics manually and receive real-time probabilistic classification ($P(\text{VIP}|X)$) with automated campaign recommendations:
* **$P(\text{VIP}) > 85\%$ (High-Value VIP):** Triggers early access sales & white-glove account tier management.
* **$50\% < P(\text{VIP}) \le 85\%$ (Core Growth):** Recommends dynamic up-sell and cross-sell bundles.
* **$P(\text{VIP}) \le 50\%$ (Standard Customer):** Triggers automated discount win-back sequences.

---

## 🚀 How to Run the App

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/ecommerce-vip-predictor.git](https://github.com/your-username/ecommerce-vip-predictor.git)
   cd ecommerce-vip-predictor
