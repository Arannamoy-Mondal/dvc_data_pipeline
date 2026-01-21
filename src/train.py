import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle
import yaml
from sklearn.metrics import confusion_matrix,accuracy_score,classification_report
import mlflow
from mlflow.models import infer_signature
import os
from sklearn.model_selection import train_test_split,GridSearchCV
from urllib.parse import urlparse
from dotenv import load_dotenv
import os
load_dotenv()

os.environ['MLFLOW_TRACKING_URI']=os.getenv("MLFLOW_TRACKING_URI")
os.environ['MLFLOW_TRACKING_USERNAME']=os.getenv("MLFLOW_TRACKING_USERNAME")
os.environ['MLFLOW_TRACKING_PASSWORD']=os.getenv("MLFLOW_TRACKING_PASSWORD")


def hyperparameter_tuning(X_train,y_train,param_grid):
    model=RandomForestClassifier()
    grid_search=GridSearchCV(estimator=model,param_grid=param_grid,cv=3,n_jobs=-1,verbose=2)
    grid_search.fit(X_train,y_train)
    return grid_search

params=yaml.safe_load(open("params.yaml"))["train"]

def train(data_path,model_path,random_state,n_estimators,max_depth):
    data=pd.read_csv(data_path)
    X=data.drop(columns="Outcome")
    y=data["Outcome"]
    mlflow.set_tracking_uri(os.environ['MLFLOW_TRACKING_URI'])


    # start mlflow run
    with mlflow.start_run():
        X_train,X_test,y_train,y_test=train_test_split(X,y,random_state=42,test_size=0.25)
        signature=infer_signature(X_train,y_train)

    ## Define parameter grid
        param_grid={
        'n_estimators':[100,200],
        'max_depth':[5,10,None],
        'min_samples_split':[2,5],
        'min_samples_leaf':[1,2]
    }

        grid_search=hyperparameter_tuning(X_train,y_train,param_grid)


    ## get the best model

        best_model=grid_search.best_estimator_

        ## predict and evaluate the model

        y_pred=best_model.predict(X_test)
        accuracy=accuracy_score(y_test,y_pred)
        print(f"Accuracy {accuracy}")

        ## log metrics

        mlflow.log_metric("accuraccy",accuracy)
        mlflow.log_params(params=grid_search.best_params_)


        ## log the confusion metrics
        cm=confusion_matrix(y_test,y_pred)
        cr=classification_report(y_test,y_pred)
        mlflow.log_text(str(cm),"confusion metrics.txt")
        mlflow.log_text(str(cr),"classification report.txt")
        tracking_url_type_store=urlparse(mlflow.get_tracking_uri()).scheme

        if tracking_url_type_store!="file":
            mlflow.sklearn.log_model(best_model,"model",registered_model_name="best_model")
        else:
            mlflow.sklearn.log_model(best_model,"model",signature=signature)

        # create a directory to save the model

        os.makedirs(os.path.dirname(model_path),exist_ok=True)
        filename=model_path

        pickle.dump(best_model,open(filename,"wb"))

        print(f"Model saved to {model_path}")


if __name__=="__main__":
    train(params['data'],params['model'],params['random_state'],params['n_estimators'],params['max_depth'])