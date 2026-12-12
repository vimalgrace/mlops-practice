
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline

import xgboost as xgb
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report

import joblib
import mlflow

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("mlops-training-experiment")

Xtrain = pd.read_csv("Xtrain.csv")
Xtest = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv").squeeze()
ytest = pd.read_csv("ytest.csv").squeeze()

# List of numerical features in the dataset
numeric_features = [
    "CreditScore", "Age", "Tenure", "Balance",
    "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary",
]

# List of categorical features in the dataset
categorical_features = ["Geography"]

class_weight = ytrain.value_counts()[0] / ytrain.value_counts()[1]
print(f"Class weight: {class_weight}")

# Create a column transformer for preprocessing
preprocessor = make_column_transformer(
    (StandardScaler(), numeric_features),
    (OneHotEncoder(handle_unknown = "ignore"), categorical_features)
)

xgb_model = xgb.XGBClassifier(scale_pos_weight = class_weight, random_state = 42)

param_grid = {
    "xgbclassifier__n_estimators": [50, 100],
    "xgbclassifier__max_depth": [2, 3],
    "xgbclassifier__learning_rate": [0.05, 0.1]
}

model_pipeline = make_pipeline(preprocessor, xgb_model)

with mlflow.start_run():

  grid_search = GridSearchCV(model_pipeline, param_grid, cv = 5, scoring = "recall", n_jobs = -1)
  grid_search.fit(Xtrain, ytrain)

  # Log all parameter combinations and their mean test scores
  results = grid_search.cv_results_
  for i in range(len(results["params"])):
      param_set = results["params"][i]
      mean_score = results["mean_test_score"][i]
      std_score = results["std_test_score"][i]

      # Log each combination as a separate MLflow run
      with mlflow.start_run(nested=True):
          mlflow.log_params(param_set)
          mlflow.log_metric("mean_test_score", mean_score)
          mlflow.log_metric("std_test_score", std_score)

  # Log best parameters separately in main run
  mlflow.log_params(grid_search.best_params_)

  # Store and evaluate the best model
  best_model = grid_search.best_estimator_
  print("Best params:", grid_search.best_params_)

  classification_threshold = 0.45

  y_pred_train_proba = best_model.predict_proba(Xtrain)[:, 1]
  y_pred_train = (y_pred_train_proba >= classification_threshold).astype(int)

  y_pred_test_proba = best_model.predict_proba(Xtest)[:, 1]
  y_pred_test = (y_pred_test_proba >= classification_threshold).astype(int)

  train_report = classification_report(ytrain, y_pred_train, output_dict=True)
  test_report = classification_report(ytest, y_pred_test, output_dict=True)
  print(classification_report(ytest, y_pred_test))

  # Log the metrics for the best model
  mlflow.log_metrics({
      "train_accuracy": train_report["accuracy"],
      "train_precision": train_report["1"]["precision"],
      "train_recall": train_report["1"]["recall"],
      "train_f1-score": train_report["1"]["f1-score"],
      "test_accuracy": test_report["accuracy"],
      "test_precision": test_report["1"]["precision"],
      "test_recall": test_report["1"]["recall"],
      "test_f1-score": test_report["1"]["f1-score"]
  })

  model_path = "mlops/deployment/best_churn_model_v1.joblib"
  joblib.dump(best_model, model_path)
  mlflow.log_artifact(model_path, artifact_path = "model")
  print(f"Model saved to {model_path}")
