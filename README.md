# 🔍 Detecção de Anomalias em Transações Financeiras

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-green.svg)](https://xgboost.readthedocs.io/)
[![Gradio](https://img.shields.io/badge/Gradio-UI-orange.svg)](https://gradio.app/)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Concluído-success.svg)]()

> Projeto Completo de Machine Learning para identificação de transações financeiras fraudulentas utilizando **XGBoost**. O projeto abrange desde a geração de dados sintéticos realistas até a avaliação do modelo e disponibiliza um **Dashboard Interativo em Gradio** para visualização dos resultados. Desenvolvido como desafio prático para o bootcamp da **DIO**.

---

## 📑 Índice

- [📋 Sobre o Projeto](#-sobre-o-projeto)
- [✨ Funcionalidades](#-funcionalidades)
- [🛠️ Tecnologias Utilizadas](#️-tecnologias-utilizadas)
- [🏗️ Arquitetura do Projeto](#️-arquitetura-do-projeto)
- [🚀 Como Executar](#-como-executar)
- [📊 Pipeline de Machine Learning](#-pipeline-de-machine-learning)
- [📁 Outputs e Visualizações](#-outputs-e-visualizações)
- [👨‍💻 Autor](#-autor)

---

## 📋 Sobre o Projeto

Este projeto implementa um pipeline completo para treinamento de um modelo capaz de detectar anomalias e fraudes. Devido à natureza altamente desbalanceada dos dados de fraudes (apenas 3% neste cenário), o projeto aborda técnicas cruciais como _Feature Engineering_ e ponderação de classes (`scale_pos_weight`) no XGBoost. 

**Resultados de Destaque no Dataset Sintético:**
- ✅ **AUC-ROC:** 1.0000
- ✅ **F1-Score:** 1.0000
- ✅ **Precision:** 1.0000
- ✅ **Recall:** 1.0000

---

## ✨ Funcionalidades

- **Gerador de Dados Realista**: Cria dados transacionais simulando comportamentos de fraude como: altos valores de madrugada, alta frequência repentina, e transações internacionais anômalas.
- **Análise Exploratória (EDA)**: Geração automatizada de gráficos estatísticos (KDE, Heatmaps de Correlação, Boxplots).
- **Feature Engineering**: Derivação inteligente de novas variáveis a partir dos dados originais das transações.
- **Treinamento e Avaliação via XGBoost**: Pipeline automatizado que treina o modelo, calcula métricas e salva gráficos de validação cruzada.
- **Dashboard em Gradio**: Interface web interativa para navegar facilmente através de dezenas de gráficos gerados pelo pipeline.

---

## 🛠️ Tecnologias Utilizadas

| Tecnologia | Descrição |
|:---:|---|
| **XGBoost** | `xgboost` - Algoritmo "State-of-the-Art" para classificação em dados tabulares. |
| **Gradio** | `gradio` - Criação do Dashboard interativo para apresentação dos gráficos e métricas. |
| **Scikit-Learn**| `scikit-learn` - Pré-processamento, Validação Cruzada (CV) e cálculo de métricas. |
| **Data Science**| `pandas` e `numpy` - Manipulação e limpeza dos dados. |
| **Visualização**| `matplotlib` e `seaborn` - Geração da suite de gráficos analíticos. |

---

## 🏗️ Arquitetura do Projeto

```text
DESAFIO-DIO-ANOMALIA/
├── anomaly_detection/
│   ├── __init__.py
│   ├── data_generator.py       # Algoritmo de geração de transações
│   ├── eda.py                  # Análise exploratória automatizada
│   ├── feature_engineering.py  # Engenharia de features
│   ├── model.py                # Implementação e validação do XGBClassifier
│   └── visualizations.py       # Geração dos gráficos de resultados
├── outputs/
│   ├── eda/                    # Artefatos da análise exploratória
│   └── results/                # Imagens das métricas (Curva ROC, Matriz, etc.)
├── main.py                     # Script Principal do Pipeline
├── app.py                      # Script do Dashboard Web (Gradio)
├── requirements.txt            # Dependências do Projeto
└── README.md                   # Documentação
```

---

## 🚀 Como Executar

### 1️⃣ Pré-requisitos
Certifique-se de que o **Python 3.9+** esteja instalado em seu sistema. É recomendável o uso de um ambiente virtual (venv).

### 2️⃣ Instalar dependências
Faça o clone deste repositório e na pasta raiz do projeto, instale as bibliotecas necessárias:

```bash
git clone https://github.com/VictorDevloaper/DESAFIO-DIO-ANOMALIA.git
cd DESAFIO-DIO-ANOMALIA
pip install -r requirements.txt
```

### 3️⃣ Executar o Pipeline Base
Executando o script principal, o algoritmo fará todo o fluxo: 1) Gerar Dados → 2) Fazer a EDA → 3) Feature Engineering → 4) Treinar Modelo → 5) Avaliar Métrica e gerar as imagens nas pastas `outputs`.
```bash
python main.py
```

### 4️⃣ Visualizar os Resultados (Dashboard)
Após o pipeline concluir e popular as pastas com as imagens, basta iniciar o painel web interativo:
```bash
python app.py
```
*O sistema abrirá automaticamente uma página no seu navegador padrão contendo todos os gráficos gerados.*

---

## 📊 Pipeline de Machine Learning

### Etapa 1 — Geração de Dados Sintéticos
- **10.000 transações** geradas com comportamento inspirado no mundo real.
- **3% de fraudes** predefinidas em 3 grandes padrões:
  - 🌙 **Padrão 1**: Valores muito acima do habitual durante a madrugada.
  - ⚡ **Padrão 2**: Alta contagem de transações em um curto intervalo.
  - 🌍 **Padrão 3**: Uso internacional combinando valores altos e distâncias irreais desde o cartão até a sua residência.

### Etapa 2 — Análise Exploratória (EDA)
Gerador de 7 relatórios visuais essenciais incluindo: Proporção de classes, Densidade KDE, Heatmap de Correlação Estatística, Boxplot comparativo e Scatter Plot de Distância x Valor.

### Etapa 3 — Feature Engineering
Criação inteligente das colunas de aprendizado:
- `amount_ratio`: Fator do valor da compra em relação ao ticket médio histórico.
- `is_night` e `is_weekend`: Identificadores temporais e comportamentais.
- `freq_risk` e `distance_risk`: Flags booleanas de risco por alta velocidade de compras ou quilometragem anômala.
- `log_amount`, `log_distance`: Logaritmização de dados de grandezas exponenciais.

### Etapa 4 — Modelo XGBoost
- Utilização do parâmetro `scale_pos_weight` calculando o peso dinâmico e exato das fraudes para calibrar as árvores ante os 97% de dados não-fraudulentos.
- Validação Cruzada Estratificada em 5 divisões (5-Folds).
- Otimização automática do limiar de probabilidade (*threshold*) visando sempre a maximização do *F1-Score*.

---

## 📁 Outputs e Visualizações

### Interface Gráfica Interativa
Desenvolvido com `Gradio`, apresentando abas únicas e dedicadas para os resultados. É a maneira mais recomendada de navegar pelo app através do `python app.py`. 
* Visualize na íntegra a eficácia do modelo como quais `Features` foram fundamentais para as decisões das árvores de decisão.

<br>

*Caso o desenvolvedor queira checar os arquivos brutos:*
- **`outputs/eda/`**: `04_correlation_heatmap.png`, `07_frequency_24h.png`, etc.
- **`outputs/results/`**: `01_roc_curve.png`, `04_feature_importance.png`, etc.

---

## 👨‍💻 Autor

Desenvolvido por **Victor** ([VictorDevloaper](https://github.com/VictorDevloaper))  
*Projeto Prático Construído Para o Bootcamp Data Analytics & Machine Learning — DIO (2024)*
