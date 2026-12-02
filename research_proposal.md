---
title: "Capestone: Probabilistic Fraud Detection in Unified Payments Interface Transactions Using Behavioral, Temporal, and Geospatial Analytics"
author: "Amandeep Singh Gujral"
date: "2 December 2026"
output: pdf_document
---

<div align="center">

### Abstract

<div align = "justify">
India’s Unified Payments Interface (UPI) processed 24,161.69 crore transactions worth ₹314 lakh crore in FY 2025–26, yet faces persistent fraud driven largely by social engineering and money-mule networks—with losses reaching ₹1,087 crore in FY 2023–24 and ₹805 crore in the first eight months of FY 2025–26. Static rule-based engines struggle against evolving tactics and generate disruptive false positives.
This capstone proposes a calibrated, interpretable machine learning framework to estimate UPI fraud probabilities using a 151,668-transaction Kaggle dataset. Under strict chronological validation to prevent data leakage, causal feature engineering will derive behavioral, temporal, and geospatial signals from historical transaction metadata. Advanced classification techniques will then be evaluated to assign fraud probabilities and establish decision boundaries, with model performance assessed across various metrics to select the best model.
</div>
</div>

## Introduction

India's Unified Payments Interface (UPI) has expanded from a 21-bank interoperability layer at its April 2016 launch into the world's largest real-time retail payment rail. According to National Payments Corporation of India (NPCI) and Press Information Bureau (PIB) statistics released in April 2026, UPI processed 24,161.69 crore (241.62 billion) transactions valued at ₹314 lakh crore in FY 2025–26, reflecting 30.0% year-on-year volume growth, 20.59% value growth, and an 85% share of India's digital payment volume, while accounting for 49% of global real-time payment volume in 2025.

By October 2026, network participation reached 758 live banks processing a record 25.47 billion monthly transactions worth ₹31.53 lakh crore. Structurally, NPCI's H1 2025 statistics highlight UPI's dual role:

1. Person-to-Merchant (P2M) payments drive 63% of transaction volume (with 86% below ₹500), whereas
2. Person-to-Person (P2P) transfers account for 71% of total value (with 41% exceeding ₹500).

This rapid growth and settlement irrevocability have simultaneously attracted organized cyber-fraud networks. Data tabled in the Lok Sabha by the Union Ministry of Finance on December 15, 2025 documents that reported domestic UPI fraud incidents surged from 4.07 lakh cases (₹242 crore) in FY 2021–22 to 7.25 lakh cases (₹573 crore) in FY 2022–23 and peaked at 13.42 lakh cases (₹1,087 crore) in FY 2023–24.

Although tighter controls coincided with a modest decline in FY 2024–25 (12.64 lakh cases; ₹981 crore), the first eight months of FY 2025–26 (April–November 2025) alone recorded 10.64 lakh incidents worth ₹805 crore—already reaching 84.2% of the prior full year's incident count and 82.1% of its monetary loss.

<figure>

![upi transaction fraud stats](/Users/amandeep/Documents/my_projects/upi_fraud_detection/rp_intro.jpg)

<figcaption style="font-size: 10 px">*8-month YTD (Apr–Nov 2025); already 82.1% of FY 2024–25 full-year loss and 84.2% of incidents.</figcaption>
<figcaption style="font-size: 10 px">Data sources: Press Information Bureau (PIB) / NPCI UPI Statistics (Apr 2026); Lok Sabha Unstarred Question No. 2481, Ministry of Finance (Dec 2025).</figcaption>
</figure>

## Research Question

How can historical transaction metadata, longitudinal behavioral patterns, and geospatial indicators be integrated into a calibrated, interpretable machine learning framework to accurately predict the probability of a UPI transaction being fraudulent while minimizing false-positive friction?

## Literature Review

Early payment fraud detection systems relied predominantly on expert-authored deterministic rules, such as flagging payments above fixed monetary or frequency thresholds. Comprehensive surveys by Abdallah, Maarof, and Zainal (2016) and Hilal, Gadsden, and Yawney (2022) document the growing intricacy of financial fraud and note that traditional rule-based mechanisms and standalone classical models struggle with high-dimensional, nonlinear relationships and adaptive attack strategies.

Subsequent empirical research shifted toward supervised ensemble learning—including Random Forests and modern Gradient-Boosted Decision Trees (GBDTs) such as XGBoost, LightGBM, and CatBoost. GBDT frameworks have emerged as strong tabular performers because they natively capture higher-order interactions, handle unbalanced data and missing values, and scales efficiently.

A core consensus in payment fraud research is that raw single-transaction attributes (amount, timestamp, merchant category) carry limited discriminative power in isolation. Whitrow et al. (2009) established transaction aggregation—computing rolling transaction counts and cumulative spend per account across lookback horizons (e.g., 24 to 168 hours) as a benchmark behavioral profiling strategy.

To capture sequential dynamics beyond fixed aggregation windows, Lucas et al. (2019, 2020) modeled transaction histories from multiple perspectives (cardholder vs. terminal; spent amount vs. elapsed inter-transaction time) using Hidden Markov Models (HMMs), reporting up to a 15% increase in PR-AUC.

Operational digital payment streams combine severe class imbalance with non-stationary concept drift and verification latency. Studying more than 75 million real-world card transactions over three years, Dal Pozzolo et al. (2018) demonstrated that random train-test splits introduce temporal leakage and overestimate operational accuracy

Furthermore, Saito and Rehmsmeier showed that Precision-Recall curves (PR-AUC) are substantially more informative than ROC curves on severely imbalanced datasets, because ROC-AUC can remain optimistically high even when false positives overwhelm fraud analysts. When resampling techniques (such as SMOTE or undersampling) are applied to address class imbalance, model posterior probabilities become systematically biased

While credit card fraud literature provides mature statistical foundations, open UPI-focused applied studies rarely unify chronological leakage-free validation, multi-perspective behavioral/geospatial/network feature engineering, probabilistic model and risk based decision boundaries in a single reproducible framework tailored to UPI's dual P2P/P2M schema. This capstone make an attempt to addresses that gap.

## Research Design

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

### Stage & Techniques

his is an interesting data set and mimics the real world transaction, as stated by the publisher. We will navigate each of the following stages by applying respective techniques and evaluating them.

1. Exploratory Data Analysis: Descriptive statistics, time-series decomposition, Profile distributions, identify temporal trends, etc.
2. Feature Engineering: Rolling payer aggregations, cyclical time encoding, payee fan-in metrics,Extract behavioral, temporal, geospatial, and network signals.
3. Splitting & Feature Selection: Chronological train/validation/test split, LASSO, PCA, retain high-signal, interpretable predictors.
4. Modeling & Imbalance Handling: Naive Bayes, Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost, Isolation Forest, class weighting, undersampling.
5. Calibration & Thresholding: Regression, Bayes Minimum Risk thresholding.
6. Evaluation & Explainability: PR-AUC, ROC, confusion matrix, F1-score, expected monetary savings.

## Why This Question Is Important and What Benefits It Brings

Answering this research question carries immediate economic, operational, and regulatory relevance across India's digital payments infrastructure. With reported domestic UPI fraud losses running between ₹805 crore (eight-month FY 2025–26 YTD) and ₹1,087 crore annually across more than a million reported incidents per year, even incremental improvements in pre-transaction recall on high-value P2P transfers can prevent hundreds of crores in household and small-merchant losses—especially among vulnerable user segments targeted by social-engineering and APP scams.

## References

- Abdallah, A., Maarof, M.A. and Zainal, A. (2016) Fraud Detection System: A Survey. Journal of Network and Computer Applications, 68, 90-113. https://doi.org/10.1016/j.jnca.2016.04.007
- Whitrow, C., Hand, D. J., Juszczak, P., Weston, D., & Adams, N. M. (2009). Transaction aggregation as a strategy for credit card fraud detection73.
- Yvan Lucas | alphaXiv, https://www.alphaxiv.org/@yvan-lucas
- Dal Pozzolo, A., Boracchi, G., Caelen, O., Alippi, C., & Bontempi, G. (2018). Credit card fraud detection: A realistic modeling and a novel learning strategy. IEEE Transactions on Neural Networks and Learning Systems, 29(8), 3784–3797. https://doi.org/10.1109/TNNLS.2017.2736643
- Saito, T., & Rehmsmeier, M. The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. Figshare. https://figshare.com/articles/dataset/The_Precision_Recall_plot_is_more_informative_than_the_ROC_plot_when_evaluating_binary_classifiers_on_imbalanced_datasets/1245061
