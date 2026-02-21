import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

import dagshub
dagshub.init(repo_owner='hitesh-git101', repo_name='mlops-mlflow-experimentTracking', mlflow=True)

mlflow.set_tracking_uri("https://dagshub.com/hitesh-git101/mlops-mlflow-experimentTracking.mlflow")

# Loading wine dataset
wine = load_wine()
X = wine.data
y = wine.target

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.10, random_state=42)

# Defining the parametres
max_depth = 10
n_estimators = 5


# mentioning experiment below
mlflow.set_experiment('experimentRun1')

with mlflow.start_run():
    rf = RandomForestClassifier(max_depth=max_depth, n_estimators=n_estimators,random_state=42)
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)
    accuracy_result = accuracy_score(y_test, y_pred)

    mlflow.log_metric('accuracyScore', accuracy_result)
    mlflow.log_param('max_depth', max_depth)
    mlflow.log_param('n_estimators', n_estimators)

    # creating confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize = (6,6))
    sns.heatmap(cm, annot = True, fmt= 'd', cmap='Blues', xticklabels=wine.target_names, yticklabels=wine.target_names)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')

    #saving the plot
    plt.savefig("Confusion-matrix.png")

    #logging artifacts using mlflow
    mlflow.log_artifact("Confusion-matrix.png")
    mlflow.log_artifact(__file__)

    #tags
    mlflow.set_tags({'Author':'Hitesh', 'Project':'Wine Classification'})
    
    #logging the model
    mlflow.sklearn.log_model(rf, 'RandomForestModel')

    print(accuracy_result)