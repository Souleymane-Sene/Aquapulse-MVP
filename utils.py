import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest

SAMPLE_CSV = '../data/aquapulse_synthetic_raw.csv'

def load_data_preview():
    """Return the bundled synthetic dataset."""
    return pd.read_csv(SAMPLE_CSV)

def detect_anomalies(df, contamination=0.05):
    """Run IsolationForest on monthly consumption per customer-month rows.
    Returns DataFrame with AnomalyFlag (-1 anomaly, 1 normal) and a zone NRW table."""
    df = df.copy()
    # Ensure numeric
    df['MonthlyConsumption'] = pd.to_numeric(df['MonthlyConsumption'], errors='coerce')
    df['BilledConsumption'] = pd.to_numeric(df['BilledConsumption'], errors='coerce')

    # Simple imputation for detection: fill NaN with 0 for algorithm; we still flag missing separately
    df['Consumption_for_model'] = df['MonthlyConsumption'].fillna(0.0)

    model = IsolationForest(contamination=contamination, random_state=42)
    df['AnomalyFlag'] = model.fit_predict(df[['Consumption_for_model']])

    # Missing flag
    df['MissingFlag'] = df['MonthlyConsumption'].isna()

    # Compute zone-level NRW approximation
    zone = df.groupby('Zone').agg({'MonthlyConsumption':'sum','BilledConsumption':'sum'}).reset_index()
    zone['NRW_pct'] = (zone['MonthlyConsumption'] - zone['BilledConsumption']) / zone['MonthlyConsumption']
    zone = zone.replace([np.inf, -np.inf], np.nan)
    return df.drop(columns=['Consumption_for_model']), zone[['Zone','NRW_pct']]

def compute_replacement_recommendations(df):
    """Score meters (customers) for replacement based on:
    - frequency of anomalies (IsolationForest -1)
    - missing readings
    - ratio billed/consumption deviation from zone mean
    Returns ranked DataFrame."""
    df = df.copy()
    df['IsAnomaly'] = (df['AnomalyFlag']==-1).astype(int)
    agg = df.groupby('CustomerID').agg(
        TotalAnomalies = ('IsAnomaly','sum'),
        MissingCount = ('MissingFlag','sum'),
        AvgConsumption = ('MonthlyConsumption','mean'),
        TotalBilled = ('BilledConsumption','sum')
    ).reset_index()

    # Deviation score (simple): high variance or low billed ratio increases score
    # avoid division by zero
    agg['BilledRatio'] = agg['TotalBilled'] / (agg['AvgConsumption'] * 12).replace(0, np.nan)
    agg['BilledRatio'] = agg['BilledRatio'].fillna(0)
    agg['ReplacementScore'] = agg['TotalAnomalies'] * 2 + agg['MissingCount'] + (1 - agg['BilledRatio'])*3
    agg = agg.sort_values('ReplacementScore', ascending=False)
    return agg[['CustomerID','TotalAnomalies','MissingCount','BilledRatio','ReplacementScore']]
