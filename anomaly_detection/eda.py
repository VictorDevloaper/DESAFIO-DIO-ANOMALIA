"""
eda.py
Análise exploratória de dados (EDA) com visualizações Matplotlib/Seaborn.
Salva todos os gráficos em outputs/eda/.
"""

import os
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import pandas as pd
import numpy as np

# Paleta de cores do projeto
PALETTE = {
    "normal": "#4ECDC4",
    "fraud":  "#FF6B6B",
    "bg":     "#1A1A2E",
    "surface":"#16213E",
    "text":   "#E8E8E8",
    "grid":   "#2A2A4A",
}

OUTPUT_DIR = os.path.join("outputs", "eda")


def _apply_dark_style(ax, title: str, xlabel: str = "", ylabel: str = ""):
    """Aplica tema escuro padronizado nos eixos."""
    ax.set_facecolor(PALETTE["surface"])
    ax.set_title(title, color=PALETTE["text"], fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color=PALETTE["text"], fontsize=10)
    ax.set_ylabel(ylabel, color=PALETTE["text"], fontsize=10)
    ax.tick_params(colors=PALETTE["text"])
    ax.spines["bottom"].set_color(PALETTE["grid"])
    ax.spines["left"].set_color(PALETTE["grid"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color(PALETTE["text"])


def run_eda(df: pd.DataFrame):
    """
    Executa a EDA completa e salva os gráficos.

    Gráficos gerados:
    1. Proporção de classes (pie chart)
    2. Distribuição de amount por classe (KDE)
    3. Transações por hora do dia (normal vs fraude)
    4. Heatmap de correlação
    5. Boxplot de amount por categoria e classe
    6. Scatter: distance vs amount (colorido por label)
    7. Distribuição de frequência nas últimas 24h
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"

    df_plot = df.copy()
    df_plot["Classe"] = df_plot["label"].map({0: "Normal", 1: "Fraude"})

    print("\n📊 Gerando gráficos EDA...")

    # ── 1. Proporção de classes ──────────────────────────────────────── #
    fig, ax = plt.subplots(figsize=(7, 7), facecolor=PALETTE["bg"])
    counts = df_plot["Classe"].value_counts()
    wedge_props = {"linewidth": 2, "edgecolor": PALETTE["bg"]}
    patches, texts, autotexts = ax.pie(
        counts,
        labels=counts.index,
        autopct="%1.1f%%",
        colors=[PALETTE["normal"], PALETTE["fraud"]],
        wedgeprops=wedge_props,
        startangle=90,
    )
    for t in texts + autotexts:
        t.set_color(PALETTE["text"])
        t.set_fontsize(13)
    autotexts[0].set_fontweight("bold")
    ax.set_title("Distribuição de Classes\n(Normal vs Fraude)", color=PALETTE["text"],
                 fontsize=15, fontweight="bold")
    ax.set_facecolor(PALETTE["bg"])
    _save(fig, "01_class_distribution.png")

    # ── 2. KDE: distribuição de amount ──────────────────────────────── #
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["surface"])
    for label, color, name in [(0, PALETTE["normal"], "Normal"), (1, PALETTE["fraud"], "Fraude")]:
        data = df_plot[df_plot["label"] == label]["amount"].clip(upper=8000)
        data.plot.kde(ax=ax, color=color, linewidth=2.5, label=name)
        ax.fill_between(
            np.linspace(data.min(), data.max(), 300),
            *_kde_fill(data),
            alpha=0.15, color=color
        )
    _apply_dark_style(ax, "Distribuição do Valor das Transações", "Valor (R$)", "Densidade")
    ax.legend(facecolor=PALETTE["surface"], labelcolor=PALETTE["text"], fontsize=11)
    ax.axvline(df_plot[df_plot["label"]==1]["amount"].mean(), color=PALETTE["fraud"],
               linestyle="--", alpha=0.6, linewidth=1.5, label="Média fraude")
    _save(fig, "02_amount_distribution.png")

    # ── 3. Transações por hora ───────────────────────────────────────── #
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=PALETTE["bg"])
    for ax, (label, color, name) in zip(axes, [(0, PALETTE["normal"], "Normal"), (1, PALETTE["fraud"], "Fraude")]):
        subset = df_plot[df_plot["label"] == label]
        hora_counts = subset["hour"].value_counts().sort_index()
        ax.bar(hora_counts.index, hora_counts.values, color=color, alpha=0.85, width=0.8)
        _apply_dark_style(ax, f"Transações por Hora — {name}", "Hora do Dia", "Quantidade")
        ax.set_xticks(range(0, 24, 2))
    fig.suptitle("Volume de Transações por Hora do Dia", color=PALETTE["text"],
                 fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, "03_hourly_distribution.png")

    # ── 4. Heatmap de correlação ─────────────────────────────────────── #
    numeric_cols = ["amount", "hour", "day_of_week", "distance_from_home_km",
                    "freq_last_24h", "is_international", "user_avg_amount", "label"]
    corr = df_plot[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["surface"])
    sns.heatmap(
        corr, ax=ax, annot=True, fmt=".2f", linewidths=0.5,
        cmap="RdYlGn", center=0,
        annot_kws={"size": 9, "color": "white"},
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Heatmap de Correlação", color=PALETTE["text"], fontsize=14, fontweight="bold")
    ax.tick_params(colors=PALETTE["text"])
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color(PALETTE["text"])
    _save(fig, "04_correlation_heatmap.png")

    # ── 5. Boxplot: amount por categoria ─────────────────────────────── #
    fig, ax = plt.subplots(figsize=(13, 6), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["surface"])
    sns.boxplot(
        data=df_plot[df_plot["amount"] < 5000],
        x="merchant_category", y="amount", hue="Classe",
        palette={"Normal": PALETTE["normal"], "Fraude": PALETTE["fraud"]},
        ax=ax, linewidth=1.2, flierprops={"marker": ".", "alpha": 0.3},
    )
    _apply_dark_style(ax, "Distribuição de Valores por Categoria e Classe",
                      "Categoria do Estabelecimento", "Valor (R$)")
    ax.legend(facecolor=PALETTE["surface"], labelcolor=PALETTE["text"])
    ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right")
    _save(fig, "05_boxplot_category.png")

    # ── 6. Scatter: distance vs amount ──────────────────────────────── #
    fig, ax = plt.subplots(figsize=(10, 6), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["surface"])
    for label, color, name, alpha, size in [
        (0, PALETTE["normal"], "Normal", 0.3, 15),
        (1, PALETTE["fraud"],  "Fraude", 0.85, 40),
    ]:
        subset = df_plot[df_plot["label"] == label]
        ax.scatter(
            subset["distance_from_home_km"],
            subset["amount"],
            c=color, alpha=alpha, s=size, label=name, edgecolors="none"
        )
    _apply_dark_style(ax, "Distância vs Valor da Transação",
                      "Distância da Residência (km)", "Valor (R$)")
    ax.legend(facecolor=PALETTE["surface"], labelcolor=PALETTE["text"], fontsize=11)
    ax.set_ylim(0, 16_000)
    _save(fig, "06_scatter_distance_amount.png")

    # ── 7. Frequência nas últimas 24h ────────────────────────────────── #
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["surface"])
    for label, color, name in [(0, PALETTE["normal"], "Normal"), (1, PALETTE["fraud"], "Fraude")]:
        subset = df_plot[df_plot["label"] == label]
        freq_counts = subset["freq_last_24h"].value_counts().sort_index()
        ax.plot(freq_counts.index, freq_counts.values, "o-", color=color,
                linewidth=2, markersize=7, label=name, alpha=0.9)
        ax.fill_between(freq_counts.index, freq_counts.values, alpha=0.15, color=color)
    _apply_dark_style(ax, "Frequência de Transações nas Últimas 24h",
                      "Nº de Transações (24h)", "Quantidade")
    ax.legend(facecolor=PALETTE["surface"], labelcolor=PALETTE["text"], fontsize=11)
    _save(fig, "07_frequency_24h.png")

    print(f"✅ {7} gráficos EDA salvos em: {os.path.abspath(OUTPUT_DIR)}")


# ── Helpers ─────────────────────────────────────────────────────────── #

def _kde_fill(series: pd.Series):
    """Retorna os valores y do KDE para fill_between."""
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(series)
    x = np.linspace(series.min(), series.max(), 300)
    return np.zeros_like(x), kde(x)


def _save(fig, filename: str):
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, bbox_inches="tight", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  💾 Salvo: {filename}")
