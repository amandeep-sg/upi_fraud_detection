# UPI Fraud Detection

The project is part of my PGP in Artificial Intelligence and Machine Learning from UC Berkeley. The project aim is to build machine learning model to detect UPI fraud transactions.

For the project, the data is sourced from Kaggle: [Link](https://www.kaggle.com/datasets/santwanpathak/upi-unified-payment-interface-transaction). The data has 17 independent variables and 1 target variable.

# Exploratory Data Analysis

## Descriptive Analysis

The data set contains 18 columns as follow. Total number of rows in the table are 1,51,668. The table contains both

Among 18 columns, **is_fraud** is the target variable and remaining are independent variables. **is_fraud** has a data type int64 but it is a binomial random variable with two values {0,1}

**Observations**

1. From the above table it can be seen that merchant_id and merchant_category have 30,208 non-null records. This indcated the remaining transactions might be peer_to_peer transactions. Further analysis will help us uncover this.
2. There are total 1000 unique payers and 11,528 unique payees.
3. There are total 30208 non-null entries and 30208 unique entier in mmerchant_id column. This indicates that each merchant has only one transaction. This is quite unsusal.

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

## Merchant Category

There all total 30208 peer-to-merchant transactions across following categories. The volume of transactions are fairly uniformly distributed across these nine categories

> Note: The probability column is conditional probability of a transaction belonging to a particular merchant_category given transaction is a peer-to-merchant transaction

| sno | merchant_category | count | probability |
| --- | ----------------- | ----- | ----------- |
| 0   | Entertainment     | 3506  | 0.116062    |
| 1   | Education         | 3441  | 0.11391     |
| 2   | Utilities         | 3384  | 0.112023    |
| 3   | Grocery           | 3359  | 0.111196    |
| 4   | Food              | 3325  | 0.11007     |
| 5   | Shopping          | 3306  | 0.109441    |
| 6   | Transport         | 3303  | 0.109342    |
| 7   | Healthcare        | 3299  | 0.109209    |
| 8   | Fuel              | 3285  | 0.108746    |

![bar chart of probability of a transaction belonging to a merchant category given it is a peer-to-merchant transaction](plots/image-3.png)

### Merchant Category vs Amount## Payer vs Payee Bank

We have tried to compare the fraud transaction ratio between a bank acting as a payer bank vs as a payee bank. The following box plot show that the median is same but the spread is higher when banks acts as a payer vs payee.

Payer banks originates the transactions. The higher spread suggests that the controls vary widely across banks. Also, payer banks are much more succeptiable to tail risk events.

![payer bank vs payee bank comparison](plots/image-9.png)

### Payer<>Payee Bank Pair Analysis

In payer<>payee pair (pp pair) analysis, we hav 24x24 total combinations totaling to 576. Out of these combinations, there are only 14 such combinations, which has recorded no fraudulent transaction. Hence, we can conclude that there is no pattern.

| is_fraud | count |
| :------- | ----: |
| False    |   562 |
| True     |    14 |

The following table gives us the transaction amount descriptive analysis by merchant category.

**Observations**

1. The mean spend amount across all categories lies in a very small range of INR [3850, 4250]
2. The max amount spend on fuel per transaction(INR 88126.9) is way beyond retail or small-medium entreprise consumption. This might be indicative of fraud
3. The max amount spend per transaction on grocey(INR 91684.5), food(INR 87993.9), entertainment(INR 94752.3), utilities(INR 89528.6), shopping(INR 99188.3), transport(INR 91774.7) are way beyond normal consumption. This might be skewed consumption events like house parties, ceremonial functions, etc or potential fraud
4. The min amount spend per transacion on fuel(10.19) and utilities(12.14) are way below than normal consumption. Also, most of the utilities have minimum billing. This again might represent fraud
5. The min amount spend per transaction on transport(10.21), education (10.34), shopping(10.20), entertainment(10.6) are way below than normal consumption. This might be a scenatio of heavy discounting or potential frauds

|     | merchant_category | count |    mean |     std |   min |     25% |     50% |     75% |     max |
| --: | :---------------- | ----: | ------: | ------: | ----: | ------: | ------: | ------: | ------: |
|   0 | Education         |  3441 | 3892.86 | 9391.45 | 10.34 |   891.1 | 1721.22 | 2626.02 | 98552.9 |
|   1 | Entertainment     |  3506 |  3908.5 | 9334.72 |  10.6 | 929.355 | 1782.37 | 2644.67 | 94752.3 |
|   2 | Food              |  3325 | 3993.45 | 9427.24 | 10.59 |  901.89 | 1774.08 | 2689.15 | 87993.9 |
|   3 | Fuel              |  3285 | 4155.59 | 9847.36 | 10.19 |  906.25 | 1772.03 | 2667.26 | 88126.9 |
|   4 | Grocery           |  3359 | 4089.98 | 9935.31 | 10.33 | 907.165 | 1765.81 | 2632.68 | 91684.5 |
|   5 | Healthcare        |  3299 | 4221.62 | 10292.6 | 10.16 |  854.19 | 1801.75 | 2689.66 | 95663.9 |
|   6 | Shopping          |  3306 | 4042.67 | 9722.02 |  10.2 | 888.842 | 1759.84 | 2650.49 | 99188.3 |
|   7 | Transport         |  3303 |  3906.4 | 8794.64 | 10.21 |  968.15 | 1829.01 | 2703.18 | 91774.7 |
|   8 | Utilities         |  3384 | 4061.85 | 9907.34 | 12.14 |  881.68 |  1754.2 | 2642.04 | 89528.6 |

## Transaction Type Analysis

The total transaction (1,51,668) are bucketed into 4 transaction types as shown in the following table

|     | transaction_type | count | probability |
| --: | :--------------- | ----: | ----------: |
|   0 | P2P              | 91557 |    0.603667 |
|   1 | P2M              | 30208 |    0.199172 |
|   2 | Bill Payment     | 14995 |   0.0988673 |
|   3 | Recharge         | 14908 |   0.0982936 |

![bar chart of probability of a transaction belonging to a transaction type](image.png)

### Transaction Type Vs Amount

The following table gives us the transaction amount descriptive analysis by transaction type

**Observations**

1. Recharge transaction amount per transaction(INR 97625.9) is way beyond any subscription payment. This is a case of potential fraud
2. The max amount of each transaction type is less than INR 1,00,000, which is as per the UPI enforced limit.

|     | transaction_type | count |    mean |     std |   min |     25% |     50% |     75% |     max |
| --: | :--------------- | ----: | ------: | ------: | ----: | ------: | ------: | ------: | ------: |
|   0 | Bill Payment     | 14995 | 3974.13 | 9660.95 | 10.33 | 892.055 | 1759.08 | 2660.76 | 99935.4 |
|   1 | P2M              | 30208 | 4028.95 | 9634.18 | 10.16 |  901.84 | 1769.89 | 2661.69 | 99188.3 |
|   2 | P2P              | 91557 | 4172.72 | 9953.94 |  1.67 |     884 | 1773.75 | 2682.16 | 99852.4 |
|   3 | Recharge         | 14908 | 4148.42 |   10213 | 10.14 | 879.553 | 1753.36 | 2654.18 | 97625.9 |

## Is Fraud

The following cross tabulation shows the distribution of fraud and non fraud transactions across transaction status. It shows that qround 2.06% of the total transaction are fraud. And 1.812% of the sussessful transactions are fraud.

| status  |       0 |        1 |     All |
| :------ | ------: | -------: | ------: |
| FAILED  |  1.9602 | 0.251866 | 2.21207 |
| SUCCESS | 95.9754 |  1.81251 | 97.7879 |
| All     | 97.9356 |  2.06438 |     100 |

## Payer & Payee Bank Analyis

### Payer Bank

There are in total 24 payer banks. The following total transaction and ratio of fradulent transaction shows that least number of payers are from AU bank but highest percentage of fradulent transactions

|                                                     |                                              |
| --------------------------------------------------- | -------------------------------------------- |
| ![payer bank total transactions](plots/image-5.png) | ![payer bank fraud ratio](plots/image-6.png) |

### Payee Bank

There are in total 24 payer banks. The total transactions among the 24 payee banks is approximately uniform. However, the raito of fraud to total transactions vary significantly as shown below

|                                                     |                                              |
| --------------------------------------------------- | -------------------------------------------- |
| ![payee bank total transactions](plots/image-7.png) | ![payee bank fraud ratio](plots/image-8.png) |

### Payer vs Payee Bank

We have tried to compare the fraud transaction ratio between a bank acting as a payer bank vs as a payee bank. The following box plot show that the median is same but the spread is higher when banks acts as a payer vs payee.

Payer banks originates the transactions. The higher spread suggests that the controls vary widely across banks. Also, payer banks are much more succeptiable to tail risk events.

![payer bank vs payee bank comparison](plots/image-9.png)

### Payer<>Payee Bank Pair Analysis

In payer<>payee pair (pp pair) analysis, we hav 24x24 total combinations totaling to 576. Out of these combinations, there are only 14 such combinations, which has recorded no fraudulent transaction. Hence, we can conclude that there is no pattern.

| is_fraud | count |
| :------- | ----: |
| False    |   562 |
| True     |    14 |

## City

The following bar chart shows the number of fraudulent transactions city wise. The metro cities of India are in the top-10 list. Another interesting thing to note that top-10 list also includes following foreign cities

1. New York (USA)
2. London (UK)

> Fraud Ratio: Total no of Fraud Transactions in a given category/ Total no of Transactions in the given category

The fraud ratio of the fraud transactions to total show that the tier-2 cities are more succeptable to UPI frauds. Cities like Rajkot, Dehradune, Patna, etc have higher percentage fraud transaction of more than 2.5%. However, this can be due to high fradulent reporting by the citizens from these cities.

All the transaction records associated with cities outside India are 100% fraud. Following are the list of cities outside India

1. London
2. Sydney
3. Singapore
4. Dubai
5. New York

> Note: The fraud raito of international cities is adjusted zero as the denominator is 0

> |                                                          |                                         |
> | -------------------------------------------------------- | --------------------------------------- |
> | ![city total fradulent transactions](plots/image-10.png) | ![city fraud ratio](plots/image-11.png) |

## Internet Service Providers

The two bar chart for ISP show the similar trend where national level ISP have highest number of fradulent transactions. However, as we do the bar chart for fraud ratio, we see 100% fradulent transactions from foreign ISPs

> Note: The fraud raito of international ISPs is adjusted zero as the denominator is 0
> | | |
> | -------------------------------------------------------- | --------------------------------------- |
> | ![city total fradulent transactions](plots/image-12.png) | ![city fraud ratio](plots/image-13.png) |

## Transaction Amount

The following tabel give the descriptve statistics for amount variable. The measure of skewness (5.07) and kurtosis (28.51) indicates that the distribution of amount variable is highly skewed and has heavy tails.
The mean (4122.06) and median (1769.87) also supports this observation and the histogram as well.

| Statistics |   Values |
| :--------- | -------: |
| count      |   151668 |
| mean       |  4122.06 |
| median     |  1769.87 |
| std        |   9888.5 |
| min        |     1.67 |
| 25%        |  887.938 |
| 50%        |  1769.87 |
| 75%        |  2672.47 |
| max        |  99935.4 |
| skewness   |  5.06774 |
| kurtosis   | 28.51056 |

**Observation**

1. The histogram shows steps. To observe the step more clearly, the log transformation is applied on y-axis. This reveals that there are 5 steps, means transactions can be segregated into 5 different groups based on transaction amount.

| Histogram                                      | Histogram with log=True                                     |
| ---------------------------------------------- | ----------------------------------------------------------- |
| ![amount variable historgram](plots/image.png) | ![amount variable historgram log scale](plots/image-15.png) |

To dig deeper, we will split the amount data into two sections, less than median(L) and gerater than media(G). This will split the data into two equal sections. The following tables shows

**Observations**

1. The skewness of set L is approximately zero and kurtosis is 3.52. This indicates that the distribution of amount variable in set L is approximately normal.

2. The skewness of set G is -1.20669 and kurtosis is 12.99721. This indicates that the distribution of amount variable in set G is skewed to the left and has heavy tails.

| stats    | less than median(L) | greater than median(G) |
| -------- | ------------------- | ---------------------- |
| count    | 75833               | 75835                  |
| mean     | 888.131             | 7355.9                 |
| std      | 510.916             | 13205.5                |
| min      | 1.67                | 1769.87                |
| 25%      | 445.92              | 2224.23                |
| 50%      | 887.93              | 2672.47                |
| 75%      | 1333                | 5122.82                |
| max      | 1769.86             | 99935.4                |
| median   | 887.93              | 2672.47                |
| skewness | -0.00280            | -1.20669               |
| kurtosis | 3.52210             | 12.99721               |

| less than median                                                  | greater than median                                                  |
| ----------------------------------------------------------------- | -------------------------------------------------------------------- |
| ![amount variable less than median historgram](plots/image-1.png) | ![amount variable greater than median historgram](plots/image-2.png) |

### Amount vs Timestamp

Following is the scatter created between timestamp (x axis) and amount (y axis). The dots are colored based on the transaction type as shown in the graph.

The scatter plot show the transactions of different transaction_type are fairly distributed across the timestamp

- P2P: skyblue (1)
- P2M: green (2)
- Bill Payment: orange (3)
- Recharge: magenta (4)

**Observations**

1. From the scatter plot we can see that the transactions of different amounts and transaction type are spread uniformly across time.
2. We can also see that the number of of dots reduces as the amount increases. In fact, we can clearly see 5 different density zone in the graph. The bottom most (least transaction amount) has the highest number of dots and the top most (highest transaction amount) have lead number of dots.

![scatter plot between timestamp vs amount](plots/image-4.png)
