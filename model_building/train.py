
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline

import xgboost as xgb
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report

import joblib

# RAW_PATH = "/content/mlops/data/bank_customer_churn.csv"

Xtrain = pd.read_csv("Xtrain.csv")
Xtest = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv").squeeze()
ytest = pd.read_csv("ytest.csv").squeeze()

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

categorical_features = ["Geography"]

class_weight = ytrain.value_counts()[0] / ytrain.value_counts()[1]

preprocessor = make_column_transformer(
    (StandardScaler(), numeric_features),
    (OneHotEncoder(handle_unknown = "ignore"), categorical_features)
)

xgb_model = xgb.XGBClassifier(
    scale_pos_weight = class_weight,
    random_state = 42
)

param_grid = {
    'xgbclassifier__n_estimators': [50, 75, 100, 125, 150],
    "xgbclassifier__max_depth": [2, 3, 4],
    "xgbclassifier__colsample_bytree": [0.4, 0.5, 0.6],
    "xgbclassifier__colsample_bylevel": [0.4, 0.5, 0.6],
    "xgbclassifier__learning_rate": [0.01, 0.05, 0.1],
    "xgbclassifier__reg_lambda": [0.4, 0.5, 0.6]

}

model_pipeline = make_pipeline(preprocessor, xgb_model)

grid_search = GridSearchCV(
    model_pipeline,
    param_grid,
    cv = 5,
    n_jobs = -1
)

grid_search.fit(Xtrain, ytrain)

print("Best params:", grid_search.best_params_)

best_model = grid_search.best_estimator_


classification_threshold = 0.45

y_pred_train_prob = best_model.predict_proba(Xtrain)[:, 1]
y_pred_train = (y_pred_train_prob >= classification_threshold).astype(int)


y_pred_test_prob = best_model.predict_proba(Xtest)[:, 1]
y_pred_test = (y_pred_test_prob >= classification_threshold).astype(int)

print("Train performance:")
print(classification_report(ytrain, y_pred_train))

print("Test performance:")
print(classification_report(ytest, y_pred_test))

joblib.dump(best_model, "deployment/best_churn_model_v1.joblib")
print("Model saved to deployment/best_churn_model_v1.joblib")
