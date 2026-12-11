import mlflow
import mlflow.lightgbm
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, precision_recall_curve, auc
from src.features import load_and_preprocess_data
import os

def train_model():
    # Use SQLite database backend for MLflow tracking locally
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("sentinel-stream-fraud-detection")
    
    # Load data
    data_path = "data/transactions.csv"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Place your transactions.csv file in {data_path}")
        
    df = load_and_preprocess_data(data_path, sample_frac=0.2)
    
    X = df.drop(columns=['isFraud', 'isFlaggedFraud'])
    y = df['isFraud']
    
    # Chronological split (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    with mlflow.start_run():
        # Handle severe class imbalance in fraud
        neg_pos_ratio = (len(y_train) - sum(y_train)) / sum(y_train)
        
        params = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'scale_pos_weight': neg_pos_ratio,
            'learning_rate': 0.05,
            'num_leaves': 31,
            'random_state': 42
        }
        
        mlflow.log_params(params)
        
        train_data = lgb.Dataset(X_train, label=y_train)
        valid_data = lgb.Dataset(X_test, label=y_test, reference=train_data)
        
        print("Training LightGBM model...")
        model = lgb.train(
            params,
            train_data,
            num_boost_round=500,
            valid_sets=[train_data, valid_data],
            callbacks=[lgb.early_stopping(50)]
        )
        
        # Evaluate
        preds = model.predict(X_test)
        precision, recall, _ = precision_recall_curve(y_test, preds)
        pr_auc = auc(recall, precision)
        
        print(f"Model PR-AUC Score: {pr_auc:.4f}")
        mlflow.log_metric("pr_auc", pr_auc)
        
        # Log model to MLflow registry
        mlflow.lightgbm.log_model(model, "model")
        print("Model trained and logged to MLflow successfully!")

if __name__ == "__main__":
    train_model()