
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("mlops/data/bank_customer_churn.csv")
print("Dataset loaded successfully.")

target = "Exited"

numeric_features = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary"
]

categorical_features = [
    "Geography"
]

X = df[numeric_features + categorical_features]

y = df[target]

Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y,
    test_size = 0.2,
    random_state = 42,
    stratify = y
)


Xtrain.to_csv("Xtrain.csv", index = False)
Xtest.to_csv("Xtest.csv", index = False)
ytrain.to_csv("ytrain.csv", index = False)
ytest.to_csv("ytest.csv", index = False)

print("Data prepared: train/test splits written")
