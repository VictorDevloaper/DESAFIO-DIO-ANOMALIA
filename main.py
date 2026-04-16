"""
main.py
Pipeline principal — Detecção de Anomalias em Transações Financeiras.

Execução:
    python main.py

Outputs:
    outputs/eda/     → Gráficos da análise exploratória
    outputs/results/ → Gráficos de avaliação do modelo
"""

import os
import sys
import time
import io

# Garante saida UTF-8 no Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Garante que o script encontra o pacote mesmo rodando da raiz
sys.path.insert(0, os.path.dirname(__file__))

from anomaly_detection.data_generator    import generate_transactions
from anomaly_detection.eda               import run_eda
from anomaly_detection.feature_engineering import engineer_features, encode_and_scale
from anomaly_detection.model             import train_model
from anomaly_detection.visualizations    import plot_all

BANNER = """
+==============================================================+
|   Deteccao de Anomalias em Transacoes Financeiras           |
|   Modelo: XGBoost  |  Visualizacoes: Matplotlib/Seaborn    |
+==============================================================+
"""


def main():
    print(BANNER)
    t0 = time.time()

    # ── 1. Geração de dados ─────────────────────────────────────────── #
    print("=" * 60)
    print("ETAPA 1 — Geração de Dados Sintéticos")
    print("=" * 60)
    df = generate_transactions(n_normal=9_700, n_fraud=300, seed=42)
    print(f"   Shape: {df.shape}")
    print(df.head(3).to_string())

    # ── 2. EDA ──────────────────────────────────────────────────────── #
    print("\n" + "=" * 60)
    print("ETAPA 2 — Análise Exploratória (EDA)")
    print("=" * 60)
    run_eda(df)

    # ── 3. Feature Engineering ──────────────────────────────────────── #
    print("\n" + "=" * 60)
    print("ETAPA 3 — Feature Engineering")
    print("=" * 60)
    df_fe = engineer_features(df)
    X, scaler, encoder = encode_and_scale(df_fe, fit=True)
    y = df_fe["label"]
    print(f"   Features finais: {X.shape[1]} colunas")
    print(f"   Colunas: {list(X.columns)}")

    # ── 4. Treinamento XGBoost ──────────────────────────────────────── #
    print("\n" + "=" * 60)
    print("ETAPA 4 — Treinamento do Modelo XGBoost")
    print("=" * 60)
    model, X_test, y_test, y_pred, y_proba, metrics = train_model(X, y)

    # ── 5. Visualizações de Resultados ──────────────────────────────── #
    print("\n" + "=" * 60)
    print("ETAPA 5 — Visualizações de Avaliação")
    print("=" * 60)
    plot_all(model, X_test, y_test, y_pred, y_proba, metrics, df)

    # ── Resumo Final ─────────────────────────────────────────────────── #
    elapsed = time.time() - t0
    print("\n" + "=" * 60)
    print("✅ PIPELINE CONCLUÍDO")
    print("=" * 60)
    print(f"   Tempo total    : {elapsed:.1f}s")
    print(f"   AUC-ROC        : {metrics['auc_roc']:.4f}")
    print(f"   F1-Score       : {metrics['f1']:.4f}")
    print(f"   Precision      : {metrics['precision']:.4f}")
    print(f"   Recall         : {metrics['recall']:.4f}")
    print(f"   Outputs EDA    : outputs/eda/")
    print(f"   Outputs Modelo : outputs/results/")
    print("=" * 60)


if __name__ == "__main__":
    main()
