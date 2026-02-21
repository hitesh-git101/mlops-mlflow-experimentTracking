from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer
import pandas as pd
import mlflow

mlflow.set_tracking_uri("http://localhost:5000")

# loading data for breast cancer
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns = data.feature_names)
y = pd.Series(data.target, name = 'target')

# Splitting data into train test model 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Creating random forest classfier
rf = RandomForestClassifier(random_state=42)

# Defining parameter grid for gridsearchcv
param_grid = {
    'n_estimators':[10, 50, 100],
    'max_depth':[None, 10, 20, 30]
}

# Applying GridSearch CV
grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=5, n_jobs=-1, verbose=2)

# #Runnning without mlflow
# grid_search.fit(X_train,y_train)

# # Displaying the best params and best score
# best_params = grid_search.best_params_
# best_score = grid_search.best_score_

# print(best_params)
# print(best_score)

mlflow.set_experiment('breast-cancer-rf.py')

with mlflow.start_run() as parent: # this provides best performance combination at the end
    grid_search.fit(X_train, y_train)

    # logging all the runs before acheiving best possible combination using gridsearch cv

    for i in range(len(grid_search.cv_results_['params'])):
        with mlflow.start_run(nested=True) as child:
            mlflow.log_params(grid_search.cv_results_['params'][i])
            mlflow.log_metric("accuracy", grid_search.cv_results_['mean_test_score'][i])

    # Displaying the best parameters and the best score
    best_params = grid_search.best_params_
    best_score = grid_search.best_score_

    # Log Params
    mlflow.log_params(best_params)

    # Log Metrics
    mlflow.log_metric("accuracy", best_score)

    # Log Training Data
    train_df = X_train.copy()
    train_df['target'] = y_train

    train_df = mlflow.data.from_pandas(train_df)
    mlflow.log_input(train_df, "Training")

    # Log test data
    test_df = X_test.copy()
    test_df['target'] = y_test

    test_df = mlflow.data.from_pandas(test_df)
    mlflow.log_input(test_df, "Testing")

    # Logging source code
    mlflow.log_artifact(__file__)

    # Logging the best model
    mlflow.sklearn.log_model(grid_search.best_estimator_, "random forest")

    # Set tags
    mlflow.set_tag("Author", "Hitesh Sahoo")

    print(best_params)
    print(best_score)