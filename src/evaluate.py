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

params=yaml.safe_load(open("params.yaml"))["train"]

def evaluate(data_path,model_path):
    data=pd.read_csv(data_path)
    y=data["Outcome"]
    X=data.drop(columns=["Outcome"])
    mlflow.set_tracking_uri(os.environ['MLFLOW_TRACKING_URI'])

    # load model
    model=pickle.load(open(model_path,"rb"))
    
    prediction=model.predict(X)

    accuracy=accuracy_score(y,prediction)


    # log metrics

    mlflow.log_metric("accuracy",accuracy)

    print("accuracy",accuracy)


if __name__=="__main__":
    evaluate(params["data"],params["model"])