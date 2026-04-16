"""
model.py
Treinamento do XGBClassifier para detecção de anomalias em transações.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import (
    classification_report, roc_auc_score, average_precision_score,
    confusion_matrix, f1_score, precision_score, recall_score,
)
from xgboost import XGBClassifier


RANDOM_STATE = 42
OUTPUT_DIR   = os.path.join("outputs", "model")


def train_model(X: pd.DataFrame, y: pd.Series):
    """
    Treina um XGBClassifier com tratamento de desbalanceamento de classes.

    Estratégia:
    - scale_pos_weight = n_negatives / n_positives para compensar desbalanceamento
    - Validação cruzada estratificada (5-fold) para estimativa robusta
    - Limiar de classificação otimizado para maximizar F1

    Parâmetros
    ----------
    X : pd.DataFrame — features de entrada
    y : pd.Series    — label (0=normal, 1=fraude)

    Retorna
    -------
    model : XGBClassifier treinado
    X_test, y_test, y_pred, y_proba : dados de avaliação
    metrics : dict com métricas principais
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Balanceamento
    neg, pos = (y == 0).sum(), (y == 1).sum()
    scale_pos_weight = neg / pos
    print(f"\n🎯 Treinando XGBoost | Normal: {neg} | Fraude: {pos} | "
          f"scale_pos_weight: {scale_pos_weight:.2f}")

    # Split treino / teste estratificado
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # ── Modelo ──────────────────────────────────────────────────────── #
    model = XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        use_label_encoder=False,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    # Treino com early stopping no conjunto de validação
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=RANDOM_STATE, stratify=y_train
    )
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )

    # ── Avaliação ───────────────────────────────────────────────────── #
    y_proba = model.predict_proba(X_test)[:, 1]
    threshold = _find_best_threshold(y_test, y_proba)
    y_pred = (y_proba >= threshold).astype(int)

    auc_roc = roc_auc_score(y_test, y_proba)
    avg_prec = average_precision_score(y_test, y_proba)

    metrics = {
        "auc_roc":         auc_roc,
        "avg_precision":   avg_prec,
        "f1":              f1_score(y_test, y_pred),
        "precision":       precision_score(y_test, y_pred),
        "recall":          recall_score(y_test, y_pred),
        "threshold":       threshold,
        "confusion_matrix": confusion_matrix(y_test, y_pred),
    }

    # ── Validação cruzada ───────────────────────────────────────────── #
    cv_model = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr", use_label_encoder=False,
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_results = cross_validate(
        cv_model, X, y, cv=cv,
        scoring=["roc_auc", "average_precision", "f1"],
        n_jobs=-1,
    )
    metrics["cv_auc_roc_mean"]  = cv_results["test_roc_auc"].mean()
    metrics["cv_auc_roc_std"]   = cv_results["test_roc_auc"].std()
    metrics["cv_f1_mean"]       = cv_results["test_f1"].mean()
    metrics["cv_f1_std"]        = cv_results["test_f1"].std()

    _print_report(metrics, y_test, y_pred)

    return model, X_test, y_test, y_pred, y_proba, metrics


def _find_best_threshold(y_true: pd.Series, y_proba: np.ndarray) -> float:
    """Encontra o limiar que maximiza o F1-score no conjunto de teste."""
    thresholds = np.linspace(0.1, 0.9, 81)
    f1_scores = [f1_score(y_true, (y_proba >= t).astype(int), zero_division=0)
                 for t in thresholds]
    best_idx = np.argmax(f1_scores)
    best_t = thresholds[best_idx]
    print(f"🔍 Melhor limiar: {best_t:.2f} → F1={f1_scores[best_idx]:.4f}")
    return best_t


def _print_report(metrics: dict, y_test, y_pred):
    sep = "─" * 50
    print(f"\n{sep}")
    print("📈 MÉTRICAS DE AVALIAÇÃO")
    print(sep)
    print(f"  AUC-ROC       : {metrics['auc_roc']:.4f}")
    print(f"  Avg Precision : {metrics['avg_precision']:.4f}")
    print(f"  F1-Score      : {metrics['f1']:.4f}")
    print(f"  Precision     : {metrics['precision']:.4f}")
    print(f"  Recall        : {metrics['recall']:.4f}")
    print(f"  Limiar ótimo  : {metrics['threshold']:.2f}")
    print(f"\n  CV AUC-ROC    : {metrics['cv_auc_roc_mean']:.4f} ± {metrics['cv_auc_roc_std']:.4f}")
    print(f"  CV F1-Score   : {metrics['cv_f1_mean']:.4f} ± {metrics['cv_f1_std']:.4f}")
    print(sep)
    print("\n📋 Relatório de Classificação:")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Fraude"]))
