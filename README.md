# Sistema Quantitativo de Trading com Machine Learning

Framework modular em Python para investigação e simulação de estratégias quantitativas em ações e ETFs. O sistema combina **Tree Ensembles (LightGBM)**, **Regressão Logística**, **Hidden Markov Models (regimes)** e gera relatórios automáticos com métricas profissionais.

## Estrutura do Projeto

```
project/
├── asset_selection/   # Seleção de ativos (profiler, ranker, universe filter)
├── data/              # Download e cache (yfinance, parquet)
├── config/            # Configurações (datas, thresholds, paths)
├── features/          # Feature engineering (técnicos, volatilidade, targets)
├── models/            # LightGBM, Logistic Meta, Ranker, LSTM (opcional)
├── regime/            # HMM para deteção de regimes (bull/bear/sideways)
├── backtesting/       # Walk-forward backtest, custos, slippage
├── portfolio/         # Equal weight, volatility targeting
├── evaluation/        # CAGR, Sharpe, Sortino, MaxDD, gráficos
├── utils/             # Logger
└── main.py            # Pipeline principal
```

## Requisitos

- Python 3.10+
- Ver `requirements.txt`

## Instalação

```bash
pip install -r requirements.txt
```

## Utilização

Execute o pipeline a partir da raiz do projeto:

```bash
python main.py
```

O programa pede:

**Introduza os ativos a analisar (separados por vírgula):**

Exemplos:
- `AMZN`
- `AMZN,MSFT,SPY`
- `BCP.LS,EDP.LS,GALP.LS`

Em seguida o sistema:

1. Faz **download** (ou usa cache) dos dados
2. **Seleção de ativos**: perfila cada ativo (tendência, volatilidade, risco), corre um backtest rápido (momentum) e rankeia com um modelo de ML; seleciona os melhores (score ≥ min_sharpe, top N)
3. Mostra no terminal os **ativos selecionados** e **rejeitados**
4. Executa o **pipeline ML completo** apenas nos ativos selecionados: features, regimes, treino LightGBM + meta-modelo, sinais, backtest
5. Calcula **métricas** (CAGR, Sharpe, Sortino, Max Drawdown, Calmar) e gera **relatório** em `output/relatorio.md` (com secção de Seleção de Ativos) e gráficos em `output/`.

## Configuração

- **config/settings.py**: datas padrão, horizontes de retorno, janelas de MAs/vol, custos de transação, thresholds de compra/venda, etc.

## Notas

- Os resultados do backtest dependem do período e dos ativos; métricas negativas num período de teste são possíveis e indicam necessidade de ajuste de parâmetros ou de features.
- O código está preparado para expansão: LSTM, ranking cross-sectional e reinforcement learning podem ser integrados nos mesmos módulos.
# trading-machine-learning
# trading-machine-learning
