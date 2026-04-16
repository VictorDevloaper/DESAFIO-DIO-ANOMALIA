"""
feature_engineering.py
Feature engineering para o dataset de transações.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


CATEGORICAL_COLS = ["merchant_category"]
NUMERIC_COLS = [
    "amount", "hour", "day_of_week",
    "distance_from_home_km", "freq_last_24h",
    "is_international", "user_avg_amount",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica feature engineering no DataFrame de transações.

    Features criadas:
    - amount_ratio    : razão amount / user_avg_amount
    - is_night        : 1 se hora entre 0h e 5h
    - is_weekend      : 1 se dia_semana >= 5 (sáb/dom)
    - freq_risk       : freq_last_24h normalizado (> 5 considerado alto risco)
    - distance_risk   : distância acima de 100km

    Parâmetros
    ----------
    df : pd.DataFrame
        Dataset bruto com as colunas originais.

    Retorna
    -------
    pd.DataFrame
        Dataset com features adicionais.
    """
    df = df.copy()

    # Features derivadas
    df["amount_ratio"]    = df["amount"] / (df["user_avg_amount"] + 1e-6)
    df["is_night"]        = (df["hour"].between(0, 5)).astype(int)
    df["is_weekend"]      = (df["day_of_week"] >= 5).astype(int)
    df["freq_risk"]       = (df["freq_last_24h"] > 5).astype(int)
    df["distance_risk"]   = (df["distance_from_home_km"] > 100).astype(int)
    df["log_amount"]      = np.log1p(df["amount"])
    df["log_distance"]    = np.log1p(df["distance_from_home_km"])

    print("✅ Feature engineering concluído — features criadas: "
          "amount_ratio, is_night, is_weekend, freq_risk, distance_risk, log_amount, log_distance")
    return df


def encode_and_scale(
    df: pd.DataFrame,
    scaler: StandardScaler = None,
    encoder: LabelEncoder = None,
    fit: bool = True,
):
    """
    Faz encoding de colunas categóricas e escala as numéricas.

    Parâmetros
    ----------
    df : pd.DataFrame
    scaler : StandardScaler, opcional
        Se fornecido, usa para transformação (modo inferência).
    encoder : LabelEncoder, opcional
        Se fornecido, usa para transformação (modo inferência).
    fit : bool
        Se True, ajusta scaler e encoder nos dados.

    Retorna
    -------
    X : pd.DataFrame  — features prontas
    scaler : StandardScaler
    encoder : LabelEncoder
    """
    df = df.copy()

    # Encoding categórico
    if encoder is None:
        encoder = LabelEncoder()
    for col in CATEGORICAL_COLS:
        if fit:
            df[col] = encoder.fit_transform(df[col])
        else:
            df[col] = encoder.transform(df[col])

    feature_cols = NUMERIC_COLS + [
        "amount_ratio", "is_night", "is_weekend",
        "freq_risk", "distance_risk", "log_amount", "log_distance",
    ] + CATEGORICAL_COLS

    X = df[feature_cols].copy()

    # Escalonamento
    if scaler is None:
        scaler = StandardScaler()
    if fit:
        X[NUMERIC_COLS] = scaler.fit_transform(X[NUMERIC_COLS])
    else:
        X[NUMERIC_COLS] = scaler.transform(X[NUMERIC_COLS])

    return X, scaler, encoder
