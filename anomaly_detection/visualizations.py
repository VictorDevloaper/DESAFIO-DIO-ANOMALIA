"""
visualizations.py
Visualizações de avaliação do modelo de detecção de anomalias.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (
    roc_curve, precision_recall_curve, confusion_matrix,
)

PALETTE = {
    "normal":  "#4ECDC4",
    "fraud":   "#FF6B6B",
    "accent":  "#A78BFA",
    "gold":    "#FFD93D",
    "bg":      "#1A1A2E",
    "surface": "#16213E",
    "surface2":"#0F3460",
    "text":    "#E8E8E8",
    "grid":    "#2A2A4A",
}

OUTPUT_DIR = os.path.join("outputs", "results")


def _style_axis(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(PALETTE["surface"])
    ax.set_title(title, color=PALETTE["text"], fontsize=12, fontweight="bold", pad=8)
    ax.set_xlabel(xlabel, color=PALETTE["text"], fontsize=10)
    ax.set_ylabel(ylabel, color=PALETTE["text"], fontsize=10)
    ax.tick_params(colors=PALETTE["text"])
    ax.grid(True, color=PALETTE["grid"], linewidth=0.5, alpha=0.7)
    ax.spines["bottom"].set_color(PALETTE["grid"])
    ax.spines["left"].set_color(PALETTE["grid"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_color(PALETTE["text"])


def _save(fig, filename: str):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, bbox_inches="tight", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  💾 Salvo: {filename}")


def plot_all(model, X_test: pd.DataFrame, y_test: pd.Series,
             y_pred: np.ndarray, y_proba: np.ndarray,
             metrics: dict, df_raw: pd.DataFrame):
    """
    Gera todos os gráficos de avaliação do modelo.

    Gráficos:
    1. ROC Curve
    2. Precision-Recall Curve
    3. Confusion Matrix
    4. Feature Importance
    5. Distribuição de probabilidades preditas
    6. Dashboard final (painel 2x3)
    7. Detecção temporal de anomalias
    """
    print("\n📊 Gerando gráficos de avaliação do modelo...")

    plot_roc_curve(y_test, y_proba, metrics)
    plot_pr_curve(y_test, y_proba, metrics)
    plot_confusion_matrix(y_test, y_pred)
    plot_feature_importance(model, X_test)
    plot_score_distribution(y_test, y_proba, metrics)
    plot_temporal_anomalies(df_raw, y_proba, y_pred)
    plot_dashboard(model, X_test, y_test, y_pred, y_proba, metrics)

    print(f"✅ Gráficos salvos em: {os.path.abspath(OUTPUT_DIR)}")


# ── 1. ROC Curve ─────────────────────────────────────────────────────── #
def plot_roc_curve(y_test, y_proba, metrics):
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(8, 6), facecolor=PALETTE["bg"])
    ax.plot(fpr, tpr, color=PALETTE["accent"], linewidth=2.5,
            label=f'AUC-ROC = {metrics["auc_roc"]:.4f}')
    ax.fill_between(fpr, tpr, alpha=0.1, color=PALETTE["accent"])
    ax.plot([0, 1], [0, 1], "--", color=PALETTE["grid"], linewidth=1.5, label="Random")
    _style_axis(ax, "Curva ROC — XGBoost", "Taxa de Falso Positivo", "Taxa de Verdadeiro Positivo")
    ax.legend(facecolor=PALETTE["surface"], labelcolor=PALETTE["text"], fontsize=11)
    _save(fig, "01_roc_curve.png")


# ── 2. Precision-Recall ─────────────────────────────────────────────── #
def plot_pr_curve(y_test, y_proba, metrics):
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(8, 6), facecolor=PALETTE["bg"])
    ax.plot(recall, precision, color=PALETTE["gold"], linewidth=2.5,
            label=f'Avg Precision = {metrics["avg_precision"]:.4f}')
    ax.fill_between(recall, precision, alpha=0.1, color=PALETTE["gold"])
    ax.axhline(y_test.mean(), color=PALETTE["fraud"], linestyle="--",
               linewidth=1.5, label=f'Baseline = {y_test.mean():.3f}')
    _style_axis(ax, "Curva Precision-Recall — XGBoost", "Recall", "Precision")
    ax.legend(facecolor=PALETTE["surface"], labelcolor=PALETTE["text"], fontsize=11)
    _save(fig, "02_precision_recall_curve.png")


# ── 3. Confusion Matrix ──────────────────────────────────────────────── #
def plot_confusion_matrix(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["surface"])
    sns.heatmap(
        cm, annot=True, fmt="d", ax=ax,
        cmap=sns.color_palette("rocket_r", as_cmap=True),
        linewidths=2, linecolor=PALETTE["bg"],
        xticklabels=["Normal", "Fraude"],
        yticklabels=["Normal", "Fraude"],
        annot_kws={"size": 18, "weight": "bold", "color": "white"},
        cbar=False,
    )
    ax.set_title("Matriz de Confusão", color=PALETTE["text"], fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Predito", color=PALETTE["text"], fontsize=11)
    ax.set_ylabel("Real", color=PALETTE["text"], fontsize=11)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_color(PALETTE["text"])
    ax.tick_params(colors=PALETTE["text"])

    # Rótulos de acurácia por célula
    labels = [["Verdadeiro\nNegativo", "Falso\nPositivo"],
               ["Falso\nNegativo", "Verdadeiro\nPositivo"]]
    for i in range(2):
        for j in range(2):
            ax.text(j + 0.5, i + 0.75, labels[i][j],
                    ha="center", va="center", fontsize=9, color="white", alpha=0.7)
    _save(fig, "03_confusion_matrix.png")


# ── 4. Feature Importance ─────────────────────────────────────────────── #
def plot_feature_importance(model, X_test: pd.DataFrame):
    importance = pd.Series(model.feature_importances_, index=X_test.columns)
    importance = importance.sort_values(ascending=True).tail(15)  # Top 15

    fig, ax = plt.subplots(figsize=(10, 7), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["surface"])

    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(importance)))
    bars = ax.barh(importance.index, importance.values, color=colors, height=0.7)

    for bar, val in zip(bars, importance.values):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", ha="left", color=PALETTE["text"], fontsize=9)

    _style_axis(ax, "Feature Importance — XGBoost (Top 15)", "Importância (gain)", "Feature")
    ax.set_xlim(0, importance.max() * 1.15)
    _save(fig, "04_feature_importance.png")


# ── 5. Distribuição de scores ──────────────────────────────────────────── #
def plot_score_distribution(y_test, y_proba, metrics):
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["surface"])

    bins = np.linspace(0, 1, 50)
    for label, color, name, alpha in [
        (0, PALETTE["normal"], "Normal", 0.7),
        (1, PALETTE["fraud"],  "Fraude", 0.85),
    ]:
        mask = y_test == label
        ax.hist(y_proba[mask], bins=bins, color=color, alpha=alpha,
                label=name, edgecolor="none", density=True)

    ax.axvline(metrics["threshold"], color=PALETTE["gold"], linestyle="--",
               linewidth=2, label=f'Limiar = {metrics["threshold"]:.2f}')
    ax.fill_betweenx([0, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 10],
                     metrics["threshold"], 1,
                     alpha=0.05, color=PALETTE["fraud"])

    _style_axis(ax, "Distribuição de Probabilidade de Fraude",
                "Score de Anomalia (probabilidade predita)", "Densidade")
    ax.legend(facecolor=PALETTE["surface"], labelcolor=PALETTE["text"], fontsize=11)
    _save(fig, "05_score_distribution.png")


# ── 6. Detecção Temporal ──────────────────────────────────────────────── #
def plot_temporal_anomalies(df_raw: pd.DataFrame, y_proba: np.ndarray, y_pred: np.ndarray):
    """
    Plota o score de anomalia ao longo do tempo, destacando transações flagradas.
    Usa apenas o conjunto de teste (últimos 20% do df ordenado por timestamp).
    """
    df_test = df_raw.iloc[-len(y_proba):].copy()
    df_test = df_test.sort_values("timestamp").reset_index(drop=True)

    # Reindex y_proba para acompanhar df_test (já ordenado por split estratificado)
    scores = pd.Series(y_proba, name="score")
    preds  = pd.Series(y_pred,  name="pred")
    df_test["score"] = scores.values
    df_test["pred"]  = preds.values

    fig, ax = plt.subplots(figsize=(14, 5), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["surface"])

    ax.plot(df_test.index, df_test["score"], color=PALETTE["normal"],
            linewidth=0.8, alpha=0.6, label="Score de Anomalia")
    ax.fill_between(df_test.index, df_test["score"], alpha=0.1, color=PALETTE["normal"])

    # Destaca anomalias detectadas
    flagged = df_test[df_test["pred"] == 1]
    ax.scatter(flagged.index, flagged["score"], c=PALETTE["fraud"],
               s=50, zorder=5, label=f"Fraude Detectada ({len(flagged)})", alpha=0.9)

    ax.axhline(df_test["score"].mean() + 2 * df_test["score"].std(),
               color=PALETTE["gold"], linestyle="--", linewidth=1.2,
               alpha=0.7, label="Limiar 2σ")

    _style_axis(ax, "Detecção Temporal de Anomalias",
                "Índice de Transação (ordenado por tempo)", "Score de Anomalia")
    ax.set_ylim(0, 1.05)
    ax.legend(facecolor=PALETTE["surface"], labelcolor=PALETTE["text"], fontsize=10)
    _save(fig, "06_temporal_anomalies.png")


# ── 7. Dashboard Final ────────────────────────────────────────────────── #
def plot_dashboard(model, X_test, y_test, y_pred, y_proba, metrics):
    """Painel resumo com 4 gráficos combinados."""
    fig = plt.figure(figsize=(16, 11), facecolor=PALETTE["bg"])
    fig.suptitle("Dashboard — Detecção de Anomalias em Transações (XGBoost)",
                 color=PALETTE["text"], fontsize=16, fontweight="bold", y=0.97)

    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    # A: ROC
    ax1 = fig.add_subplot(gs[0, 0])
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    ax1.plot(fpr, tpr, color=PALETTE["accent"], linewidth=2)
    ax1.fill_between(fpr, tpr, alpha=0.15, color=PALETTE["accent"])
    ax1.plot([0, 1], [0, 1], "--", color=PALETTE["grid"])
    _style_axis(ax1, f"ROC (AUC={metrics['auc_roc']:.3f})", "FPR", "TPR")

    # B: PR Curve
    ax2 = fig.add_subplot(gs[0, 1])
    prec, rec, _ = precision_recall_curve(y_test, y_proba)
    ax2.plot(rec, prec, color=PALETTE["gold"], linewidth=2)
    ax2.fill_between(rec, prec, alpha=0.15, color=PALETTE["gold"])
    _style_axis(ax2, f"Precision-Recall (AP={metrics['avg_precision']:.3f})", "Recall", "Precision")

    # C: Matriz de Confusão
    ax3 = fig.add_subplot(gs[1, 0])
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", ax=ax3,
                cmap=sns.color_palette("rocket_r", as_cmap=True),
                xticklabels=["Normal", "Fraude"], yticklabels=["Normal", "Fraude"],
                cbar=False, linewidths=1.5, linecolor=PALETTE["bg"],
                annot_kws={"size": 14, "weight": "bold", "color": "white"})
    ax3.set_title("Matriz de Confusão", color=PALETTE["text"], fontsize=12, fontweight="bold")
    ax3.set_xlabel("Predito", color=PALETTE["text"])
    ax3.set_ylabel("Real", color=PALETTE["text"])
    for lbl in ax3.get_xticklabels() + ax3.get_yticklabels():
        lbl.set_color(PALETTE["text"])
    ax3.tick_params(colors=PALETTE["text"])
    ax3.set_facecolor(PALETTE["surface"])

    # D: Feature Importance (top 8)
    ax4 = fig.add_subplot(gs[1, 1])
    importance = pd.Series(model.feature_importances_, index=X_test.columns)
    importance = importance.sort_values(ascending=True).tail(8)
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(importance)))
    ax4.barh(importance.index, importance.values, color=colors, height=0.6)
    _style_axis(ax4, "Top 8 Features (XGBoost)", "Importância", "")

    # Métricas em texto
    metric_text = (
        f"F1={metrics['f1']:.3f}  |  Precision={metrics['precision']:.3f}  |  "
        f"Recall={metrics['recall']:.3f}  |  Limiar={metrics['threshold']:.2f}"
    )
    fig.text(0.5, 0.01, metric_text, ha="center", va="bottom",
             color=PALETTE["gold"], fontsize=11, fontweight="bold")

    _save(fig, "07_dashboard.png")
