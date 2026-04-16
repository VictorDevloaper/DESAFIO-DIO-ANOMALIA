"""
data_generator.py
Gera dataset sintético de transações financeiras com anomalias injetadas.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def generate_transactions(n_normal: int = 9700, n_fraud: int = 300, seed: int = 42) -> pd.DataFrame:
    """
    Gera um DataFrame com transações normais e fraudulentas.

    Parâmetros
    ----------
    n_normal : int
        Número de transações normais.
    n_fraud : int
        Número de transações fraudulentas (anomalias).
    seed : int
        Semente aleatória para reprodutibilidade.

    Retorna
    -------
    pd.DataFrame
        Dataset balanceado com label 0 (normal) e 1 (fraude).
    """
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ #
    # Transações NORMAIS                                                   #
    # ------------------------------------------------------------------ #
    categories = ["alimentação", "transporte", "saúde", "entretenimento", "varejo", "serviços"]

    normal = pd.DataFrame({
        # Valor da transação: distribuição log-normal centrada em ~R$150
        "amount": rng.lognormal(mean=5.0, sigma=0.8, size=n_normal).clip(5, 5_000),

        # Hora do dia (0-23) com pico entre 9h-21h
        "hour": rng.choice(
            np.arange(24),
            size=n_normal,
            p=_hour_probabilities()
        ),

        # Dia da semana (0=seg, 6=dom)
        "day_of_week": rng.integers(0, 7, size=n_normal),

        # Categoria do estabelecimento
        "merchant_category": rng.choice(categories, size=n_normal),

        # Distância da residência em km
        "distance_from_home_km": rng.exponential(scale=15, size=n_normal).clip(0, 500),

        # Número de transações nas últimas 24h (padrão: 1-5)
        "freq_last_24h": rng.integers(1, 6, size=n_normal),

        # Transação internacional
        "is_international": rng.choice([0, 1], size=n_normal, p=[0.92, 0.08]),

        # Valor médio histórico do usuário
        "user_avg_amount": rng.lognormal(mean=5.0, sigma=0.5, size=n_normal).clip(50, 3_000),

        "label": 0,
    })

    # ------------------------------------------------------------------ #
    # Transações FRAUDULENTAS — 3 padrões distintos                       #
    # ------------------------------------------------------------------ #
    n_f1 = n_fraud // 3          # Padrão 1: valor alto fora de horário
    n_f2 = n_fraud // 3          # Padrão 2: alta frequência em curto período
    n_f3 = n_fraud - n_f1 - n_f2 # Padrão 3: transação internacional incomum

    # Padrão 1: valores elevados (R$2k–R$15k) entre 0h-5h
    fraud_1 = pd.DataFrame({
        "amount": rng.uniform(2_000, 15_000, size=n_f1),
        "hour": rng.integers(0, 6, size=n_f1),
        "day_of_week": rng.integers(0, 7, size=n_f1),
        "merchant_category": rng.choice(["varejo", "entretenimento"], size=n_f1),
        "distance_from_home_km": rng.uniform(200, 800, size=n_f1),
        "freq_last_24h": rng.integers(1, 4, size=n_f1),
        "is_international": rng.choice([0, 1], size=n_f1, p=[0.5, 0.5]),
        "user_avg_amount": rng.lognormal(mean=5.0, sigma=0.5, size=n_f1).clip(50, 3_000),
        "label": 1,
    })

    # Padrão 2: muitas transações em curto período (freq 8-20)
    fraud_2 = pd.DataFrame({
        "amount": rng.lognormal(mean=5.5, sigma=0.6, size=n_f2).clip(100, 8_000),
        "hour": rng.choice(np.arange(24), size=n_f2),
        "day_of_week": rng.integers(0, 7, size=n_f2),
        "merchant_category": rng.choice(categories, size=n_f2),
        "distance_from_home_km": rng.exponential(scale=20, size=n_f2).clip(0, 300),
        "freq_last_24h": rng.integers(8, 21, size=n_f2),
        "is_international": rng.choice([0, 1], size=n_f2, p=[0.7, 0.3]),
        "user_avg_amount": rng.lognormal(mean=5.0, sigma=0.5, size=n_f2).clip(50, 3_000),
        "label": 1,
    })

    # Padrão 3: internacional + distância alta + valor elevado
    fraud_3 = pd.DataFrame({
        "amount": rng.uniform(1_000, 10_000, size=n_f3),
        "hour": rng.choice(np.arange(24), size=n_f3),
        "day_of_week": rng.integers(0, 7, size=n_f3),
        "merchant_category": rng.choice(["varejo", "saúde", "serviços"], size=n_f3),
        "distance_from_home_km": rng.uniform(500, 2_000, size=n_f3),
        "freq_last_24h": rng.integers(1, 5, size=n_f3),
        "is_international": np.ones(n_f3, dtype=int),
        "user_avg_amount": rng.lognormal(mean=5.0, sigma=0.5, size=n_f3).clip(50, 3_000),
        "label": 1,
    })

    # ------------------------------------------------------------------ #
    # Concatena e adiciona timestamps                                      #
    # ------------------------------------------------------------------ #
    df = pd.concat([normal, fraud_1, fraud_2, fraud_3], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    base_date = datetime(2024, 1, 1)
    df["timestamp"] = [
        base_date + timedelta(
            days=int(rng.integers(0, 365)),
            hours=int(row["hour"]),
            minutes=int(rng.integers(0, 60))
        )
        for _, row in df.iterrows()
    ]

    df["transaction_id"] = [f"TXN{str(i).zfill(6)}" for i in range(len(df))]

    print(f"✅ Dataset gerado: {len(df)} transações | "
          f"{df['label'].sum()} fraudes ({df['label'].mean()*100:.1f}%)")
    return df


def _hour_probabilities() -> np.ndarray:
    """Retorna a distribuição de probabilidade de hora do dia para transações normais."""
    weights = np.array([
        0.5, 0.3, 0.2, 0.2, 0.2, 0.3,   # 0h-5h: baixo volume
        0.8, 1.5, 2.5, 3.5, 4.0, 4.5,   # 6h-11h: crescimento matinal
        5.0, 5.0, 4.5, 4.5, 4.5, 5.0,   # 12h-17h: pico tarde
        5.0, 4.5, 4.0, 3.0, 2.0, 1.0    # 18h-23h: redução noturna
    ])
    return weights / weights.sum()
