---
title: "Capstone Assignment	Problem Statement"
author: "Amandeep Singh Gujral"
output: pdf_document
---

# Introduction

The exponential growth of the Unified Payments Interface (UPI) has revolutionized digital payments, facilitating seamless peer-to-peer (P2P) and peer-to-merchant (P2M) transactions. However, this ubiquity has also led to a corresponding rise in sophisticated, high-velocity financial fraud, resulting in significant monetary losses and eroding consumer trust. Based on the stats published by [CyberPeace Foundation](/cyberpeace.org), there more then **13 lakh UPI fraud incidents reported** in **FY 2022-23 alone** which amount for **INR 1087Cr in financial loss for users.**

Traditional rule-based fraud detection mechanisms are often too rigid to keep pace with evolving deceptive tactics and generate high false-positive rates that disrupt legitimate user experiences.

# Core Question

The core analytical objective of this capstone is to answer the following question: How can we leverage historical transaction metadata, behavioral patterns, and geospatial indicators to accurately predict the probability of a UPI transaction being fraudulent?

# Data To Be Used

For the project, the data is sourced from Kaggle: [Link](https://www.kaggle.com/datasets/santwanpathak/upi-unified-payment-interface-transaction). The data has 17 independent variables and 1 target variable. Among 18 columns, **is_fraud** is the target variable and remaining are independent variables. **is_fraud** has a data type int64 but it is a binomial random variable with two values {0,1}

| #   | Column            | Non-Null Count  | Data Type      | Unique |
| --- | ----------------- | --------------- | -------------- | ------ |
| 0   | transaction_id    | 151668 non-null | object         | 151668 |
| 1   | timestamp         | 151668 non-null | datetime64[ns] | n/a    |
| 2   | payer_upi_id      | 151668 non-null | object         | 1000   |
| 3   | payee_upi_id      | 151668 non-null | object         | 11528  |
| 4   | amount            | 151668 non-null | float64        | n/a    |
| 5   | transaction_type  | 151668 non-null | object         | 4      |
| 6   | status            | 151668 non-null | object         | 2      |
| 7   | payer_bank        | 151668 non-null | object         | 24     |
| 8   | payee_bank        | 151668 non-null | object         | 24     |
| 9   | device_type       | 151668 non-null | object         | 2      |
| 10  | ip_address        | 151668 non-null | object         | 97682  |
| 11  | isp               | 151668 non-null | object         | 24     |
| 12  | city              | 151668 non-null | object         | 35     |
| 13  | latitude          | 151668 non-null | float64        | n/a    |
| 14  | longitude         | 151668 non-null | float64        | n/a    |
| 15  | merchant_id       | 30208 non-null  | object         | 30208  |
| 16  | merchant_category | 30208 non-null  | object         | 9      |
| 17  | is_fraud          | 151668 non-null | int64          | n/a    |

# Techniques To Be Used

This is an interesting data set and mimics the real world transaction, as stated by the publisher. We will start with exploratory analysis where we will use

1. **Data Analysis and Visualizations**: Descriptive stats for analysing categorical and continuous random variables. Employ timeseries methods for time series decomposition and outlier detection.
2. **Feature Engineering**: Creating new features from the existing ones for example "rate of change of balance"
3. **Feature Selection**: Selecting the most important features for the model example PCA or LASSO
4. **Model Building**: Using various machine learning algorithms to predict the probability of a UPI transaction being fraudulent example Naive Bayes, Logistic Regression, etc.
5. **Model Evaluation**: Evaluating the performance of the models using various metrics, for example: RMSE, MAP, F1-Score, etc.
