# Telecom Customer Churn Prediction

Machine Learning Project 2 uses data from 5,986 telecom customers to predict who is likely to leave and identify customer groups for a retention pilot. The dataset contains 1,587 customers who churned and 4,399 who stayed, for an overall churn rate of **26.51%**.

## Run the notebook

1. Install the dependencies with `python -m pip install pandas matplotlib scikit-learn jupyter`.
2. Put the course CSV in the same folder as [churn_analysis.ipynb](churn_analysis.ipynb). Update the filename in the notebook's first cell to match your copy.
3. Open the notebook in VS Code or Jupyter and run all cells from top to bottom.

## Data preparation

Ten blank `TotalCharges` entries belonged to customers with zero months of tenure. These entries were set to zero under the assumption that the customers had accumulated no charges. After cleaning, the dataset had no missing values or repeated customer IDs.

The models used 19 features. `customerID` and the exported index `Unnamed: 0` were excluded. The target `Churn` was encoded as 1 for Yes and 0 for No. A stratified 80/20 split (random seed 42) produced 4,788 training customers and 1,198 test customers. Each model used a pipeline that learned numeric scaling and one-hot encoding from the training set.

## Exploratory findings

| Contract type | Customers | Churn rate |
| --- | ---: | ---: |
| Month-to-month | 3,269 | 42.77% |
| One year | 1,276 | 11.60% |
| Two year | 1,441 | 2.85% |

Within the month-to-month group, churn was **51.75%** for customers with 0–12 months of tenure, **36.48%** for 13–24 months, and **31.21%** for 25 months or more.

## Model results

Both models were evaluated on the same test split at their default classification threshold.

| Model | Churn precision | Churn recall |
| --- | ---: | ---: |
| Logistic regression | 62.7% | 50.3% |
| Random forest | 60.9% | 47.5% |

Logistic regression led on both metrics in this split. It flagged 255 customers, of whom 160 actually churned, and missed 158 of the 318 customers who left.

Permutation importance for logistic regression measured the average drop in test F1 after shuffling each feature. Tenure ranked first (0.1973), followed by contract type (0.1230). Online security and internet service each scored about 0.0292. These scores indicate how much the model relied on each feature in this evaluation. Whether changing a service or contract would reduce churn remains an open question.

## Business recommendation

Pilot a proactive check-in for month-to-month customers in their first year. Offer help with setup, billing, and technical issues. Randomly assign eligible customers to receive the check-in or usual service, then compare churn over the same follow-up period. If the company uses model scores to prioritize outreach, the default threshold misses about half of the customers who churned in the test set.
