import pandas as pd
import numpy as np

def load_and_preprocess_data(filepath: str, sample_frac: float = 0.2) -> pd.DataFrame:
    """
    Loads PaySim dataset and samples it chronologically to fit memory while keeping temporal order.
    """
    print("Loading dataset...")
    df = pd.read_csv(filepath)
    
    # PaySim is massive (~6.3M rows). We sample a chronological fraction to keep it fast.
    if sample_frac < 1.0:
        df = df.sample(frac=sample_frac, random_state=42).sort_values('step').reset_index(drop=True)
    
    # Feature engineering: Transaction type encoding and balance discrepancies (fixed spelling: newbalanceOrig)
    df['errorBalanceOrg'] = df['newbalanceOrig'] + df['amount'] - df['oldbalanceOrg']
    df['errorBalanceDest'] = df['oldbalanceDest'] + df['amount'] - df['newbalanceDest']
    
    # Drop non-predictive text columns
    df = df.drop(columns=['nameOrig', 'nameDest'])
    
    # One-hot encode the transaction type (CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER)
    df = pd.get_dummies(df, columns=['type'], drop_first=True)
    
    return df