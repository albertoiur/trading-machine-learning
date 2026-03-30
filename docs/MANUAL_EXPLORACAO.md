# Manual de Exploração — Sistema Quantitativo de Trading com Machine Learning

Este manual descreve o funcionamento, a lógica e os objetivos da aplicação, de forma a que qualquer utilizador possa entender de forma clara o que o programa faz e como interpretar os resultados.

---

## 1. Objetivo final

O sistema tem um **objetivo duplo**:

1. **Selecionar ativos** onde uma estratégia de trading baseada em momentum e regimes tem **edge histórico** (ganha dinheiro e com métricas de risco aceitáveis).
2. **Gerar sinais operacionais** (Comprar / Manter / Vender / Esperar) para **hoje**, com base no último dia de dados, para que o utilizador saiba **o que fazer** com cada ativo selecionado.

**O que o sistema NÃO faz:**  
Não prevê o preço futuro diretamente. Prevê **decisões** (probabilidade de subida, regime de mercado, score de tendência) e combina-as num sinal acionável. O foco é **expectativa positiva** e **filtragem de ativos ruins**, não previsão de preço.

---

## 2. Visão geral do fluxo

O programa segue um **pipeline em fases**:

```
Utilizador introduz ativos (opcional)
        ↓
Universo = ativos do utilizador + universo base (ETFs, USA, Europa)
        ↓
Download de dados (yfinance) → cache local
        ↓
Fase 1: Profiling + Filtros heurísticos (volatilidade, liquidez, tendência, etc.)
        ↓
Fase 2: Quick Backtest (estratégia momentum simples) só nos sobreviventes
        ↓
Fase 3: Filtros pós-backtest (CAGR>0%, Sharpe, Profit Factor, MaxDD)
        ↓
Fase 4: Pipeline ML completo apenas nos selecionados (features, regimes, LightGBM, meta-modelo)
        ↓
Fase 5: Full Backtest + métricas
        ↓
Fase 6: Final Safety Check (remover quem tem CAGR negativo ou Sharpe baixo no full backtest)
        ↓
Sinais atuais (último dia) + Relatório final
```

Ou seja: **primeiro** restringe o universo com regras e um backtest rápido; **depois** corre a estratégia ML completa só nos ativos que passaram; **por fim** valida com o backtest completo e remove falsos positivos, e só então mostra sinais e relatório.

---

## 3. Estrutura da aplicação (módulos)

| Pasta / ficheiro | Função |
|------------------|--------|
| **main.py** | Orquestra todo o fluxo: input do utilizador, universo, seleção, pipeline ML, safety check, sinais e relatório. |
| **config/settings.py** | Datas padrão (~5 anos), janelas de médias móveis, custos de transação, thresholds de compra/venda (0.6 / 0.4). |
| **data/** | Download de preços (yfinance), cache em parquet, alinhamento de vários ativos. |
| **features/** | Cálculo de indicadores (retornos, RSI, MACD, MAs, Bollinger, ATR, volatilidade, drawdown) e targets (retorno futuro, binary up). Sem lookahead. |
| **regime/** | Deteção de regime de mercado (bull/bear/sideways) com HMM sobre retornos e volatilidade do índice de referência. |
| **models/** | LightGBM (retorno + probabilidade de subida), meta-modelo logístico, ensemble (combina probabilidades + regime + volatilidade → score → sinal). |
| **backtesting/** | Backtest walk-forward com custos e slippage; gera curva de equity, drawdowns e log de trades. |
| **evaluation/** | Cálculo de CAGR, Sharpe, Sortino, Max Drawdown, Calmar, etc., e gráficos (equity, drawdown, distribuição de retornos). |
| **asset_selection/** | Universo base, profiling, filtros heurísticos, quick backtest, filtros pós-backtest, ranking e seleção final. |
| **portfolio/** | Funções de gestão de carteira (equal weight, volatility targeting, etc.), preparadas para expansão. |

---

## 4. Universo de ativos

- O utilizador pode introduzir **zero ou mais** tickers (separados por vírgula), por exemplo: `BCP.LS, JPM` ou deixar em branco.
- O **universo analisado** é sempre:  
  **ativos introduzidos pelo utilizador + universo base** (sem duplicados).

O **universo base** inclui:

- **ETFs:** SPY, QQQ, IWM, EFA, EEM, TLT, GLD, XLF, XLK, XLE, XLV, XLY, VWO, VEA  
- **Mega caps USA:** AAPL, MSFT, AMZN, GOOG, META, NVDA, TSLA, AMD, NFLX, CRM, ORCL, etc.  
- **Líquidos globais:** JPM, BAC, GS, XOM, CVX, KO, PEP, WMT, COST, etc.  
- **Europa:** Portugal (.LS), Espanha (.MC), França (.PA), Alemanha (.DE), Holanda (.AS), Itália (.MI) — dezenas de blue chips.

Ficheiro relevante: `asset_selection/universe_builder.py`.

---

## 5. Fase 1 — Profiling e filtros heurísticos

**Objetivo:** Eliminar ativos claramente inadequados antes de qualquer backtest (ex.: sem volatilidade, sem liquidez, tendência muito fraca).

- **Profiling** (`asset_profiler.py`): Para cada ativo calcula, entre outros:
  - Tendência: retorno anual, trend strength (slope da regressão nos preços), % de meses positivos  
  - Volatilidade: anual, volatilidade da volatilidade, ATR  
  - Comportamento: autocorrelação, mean reversion, momentum persistence  
  - Liquidez: volume médio, dollar volume  
  - Risco: max drawdown histórico, skewness, kurtosis  

- **Filtros heurísticos** (`heuristic_filters.py`): Um ativo **só passa** se cumprir **todos** os critérios:
  - Volatilidade anual ≥ 15%  
  - Liquidez: dollar volume acima do limiar **por bolsa** (ex.: .LS = 2M€, .MC = 3M€, .PA = 5M€, default 5M)  
  - Tendência: trend_strength ≥ 0  
  - Movimento: max drawdown histórico ≤ -20% (rejeita ativos que “nunca caem”)  
  - Autocorrelação: **desativada** (para não excluir ações de momentum)

Quem falhar **um** critério é rejeitado e o motivo é registado (terminal e logs).

---

## 6. Fase 2 — Quick Backtest

**Objetivo:** Avaliar rapidamente se uma **estratégia simples de momentum** (retorno 5d > 0 → Long, < 0 → Short) tem edge nesse ativo, sem treinar modelos.

- Corrido **apenas** nos ativos que passaram os filtros heurísticos.
- Para cada um: gera sinal diário (1 / -1 / 0), corre backtest, calcula:
  - **Sharpe**, **win rate**, **profit factor**, **total return**, **max drawdown**, **CAGR**.
- Estes números servem para **filtros pós-backtest** e para **ranking** (score).

Ficheiro: `asset_selection/asset_ranker.py` (função `quick_backtest_score`).

---

## 7. Fase 3 — Filtros pós-backtest (robustez)

**Objetivo:** Só manter ativos em que o **quick backtest** mostra **lucro e risco controlado**. Evita que ativos “que perdem dinheiro” entrem na fase ML.

Um ativo **só passa** se cumprir **todos** (sem exceções):

- **CAGR > 0%** (não aceita perdas)  
- **Sharpe ≥ 0.25**  
- **Profit factor ≥ 1.05**  
- **Max drawdown ≤ 40%**  
- **Win rate ≥ 40%**

Se falhar **uma** condição, é rejeitado e a mensagem é explícita, por exemplo:  
`REJECTED [TICKER]: CAGR -5.1% is below threshold (0.0%)`.

Não há “score override”: ninguém entra só por ter score alto se falhar algum limiar.

O **score** de ranking combina Sharpe, win rate, profit factor, retorno e drawdown; ativos com **total return ≤ 0** têm o score fortemente penalizado (×0.1), para ficarem no fundo da lista.

Ficheiro: `asset_selection/post_backtest_filter.py`.

---

## 8. Estratégia de trading (Pipeline ML completo)

Apenas os ativos que passaram **todas** as fases anteriores entram no pipeline “pesado”:

1. **Dados:** Preços OHLCV (do cache/download).
2. **Features:** Retornos em vários horizontes, RSI, MACD, MAs, distância à MA, Bollinger, ATR, volatilidade rolling, drawdown, targets (retorno futuro 5d/10d, binary up). Opcionalmente features cross-sectionais (rank, força vs mercado) se houver vários ativos.
3. **Regime:** HMM sobre retornos (e volatilidade) do índice de referência (ex.: SPY ou primeiro ativo) → labels bull/bear/sideways; cada dia fica com um “peso bull” (0–1).
4. **Treino (por ativo):**  
   - Split temporal (ex.: 80% treino, 20% teste).  
   - **LightGBM** treina para: (a) prever retorno futuro, (b) prever probabilidade de subida (binary).  
   - **Meta-modelo logístico** combina: probabilidade do LightGBM + regime (peso bull) + score de volatilidade.
5. **Sinal no teste:**  
   - Score final = combinação (pesos configuráveis) de: probabilidade do meta-modelo, retorno esperado, regime, volatilidade.  
   - Score é convertido em decisão:  
     - Score ≥ 0.6 → **Long (1)**  
     - Score ≤ 0.4 → **Short (-1)**  
     - Entre 0.4 e 0.6 → **Cash (0)**  
   - Thresholds em `config/settings.py`: `THRESHOLD_BUY`, `THRESHOLD_SELL`.
6. **Backtest completo:** Curva de equity, custos, slippage, drawdowns; cálculo de CAGR, Sharpe, Sortino, Max DD, Calmar, etc.

Ou seja: a “estratégia” é **treinar um modelo que prevê probabilidade de subida e retorno**, condicionado a indicadores técnicos e regime, e **mapear esse score num sinal discreto** (Comprar / Vender / Neutro).

---

## 9. Fase 6 — Final Safety Check

**Objetivo:** Corrigir **falsos positivos**: ativos que passaram no quick backtest mas que, no **full backtest** (estratégia ML), têm desempenho mau.

- Depois do full backtest, para cada ativo selecionado leem-se as métricas **do backtest completo** (CAGR, Sharpe).
- São **removidos** da lista final quem tiver:
  - **CAGR ≤ 0%**, ou  
  - **Sharpe < 0.2**
- A lista **“Selected Assets”** no relatório e nos **Sinais de Trading Atuais** usa **apenas** os que passaram neste check.
- Os removidos aparecem na secção **“Removidos no Final Safety Check”** do relatório, com o motivo (ex.: “CAGR full backtest -6.0% <= 0.0%”).

Assim, a lista final e os sinais referem-se só a ativos que **também** ganharam dinheiro na simulação completa.

---

## 10. Sinais de trading atuais (último dia)

**Objetivo:** Dizer ao utilizador **o que fazer hoje** com cada ativo final.

Para cada ativo que sobreviveu ao Final Safety Check, o sistema mostra (terminal e relatório):

- **Data** do último dia de dados  
- **Preço de fecho**  
- **Posição atual** (1 = Comprado, 0 = Neutro, -1 = Vendido), igual ao sinal do último dia  
- **Sinal no último dia** (Buy / Sell / Nenhum)  
- **Conselho acionável:**
  - Sinal = Buy → **ACTION: BUY NOW**  
  - Sinal = Sell → **ACTION: CLOSE POSITION / SELL**  
  - Posição > 0 e sem Sell → **ACTION: HOLD (Ride the trend)**  
  - Posição = 0 e sem sinal → **ACTION: WAIT (Stay in Cash)**

**Importante:** Estes sinais referem-se ao **último dia disponível nos dados**. Se os dados não estiverem atualizados até “hoje”, o sinal é do último dia com dados. O relatório avisa para confirmar a atualização dos dados.

---

## 11. Relatório final (`output/relatorio.md`)

O relatório inclui, em sequência:

1. **Universo analisado** e **ativos selecionados (após Final Safety Check)**  
2. **Universo e Filtros:** Número de ativos em cada etapa (inicial, após heurísticas, após quick backtest, após pós-backtest, finais); lista de rejeitados pelos filtros heurísticos com razão  
3. **Seleção de Ativos:** Ranking, selecionados, rejeitados, métricas do quick backtest dos selecionados; **Removidos no Final Safety Check** (se houver)  
4. **Sinais de Trading Atuais (Último Dia):** Por ativo final — data, preço, posição, sinal, conselho  
5. **Métricas por ativo** (CAGR, Sharpe, Sortino, Max DD, Calmar, N_Trades) dos que correram no pipeline  
6. **Resumo** com uma linha por ativo (CAGR, Sharpe, MaxDD)

Os gráficos (curva de equity, drawdown, distribuição de retornos) são guardados em `output/` por ativo.

---

## 12. Configuração e limiares (resumo)

- **config/settings.py:**  
  Datas (DEFAULT_START/END), custos (transaction cost, slippage), capital inicial, thresholds de compra/venda (0.6 / 0.4).

- **asset_selection/heuristic_filters.py:**  
  Volatilidade mínima, liquidez por bolsa (.LS, .MC, .PA, default), trend strength, drawdown mínimo, e (opcional) win rate.

- **asset_selection/post_backtest_filter.py:**  
  MIN_CAGR_PCT (0), MIN_SHARPE (0.25), MIN_PROFIT_FACTOR (1.05), MAX_DRAWDOWN_TOLERANCE (0.40), MIN_WIN_RATE_FRAC (0.40).

- **main.py (Final Safety Check):**  
  FINAL_MIN_CAGR_PCT (0), FINAL_MIN_SHARPE (0.2).

Ajustar estes valores permite “afinar” o equilíbrio entre **número de ativos selecionados** e **exigência de qualidade** (ex.: subir Sharpe mínimo para ser mais restritivo, ou baixar ligeiramente para ter mais diversificação).

---

## 13. Interpretação prática

- **“Muitos rejeitados nos heurísticos”**  
  Universo com ativos pouco voláteis, sem liquidez ou sem tendência; é esperado em mercados laterais ou em bolsas pequenas. Pode relaxar limiares (ex.: volatilidade ou liquidez) se quiser mais candidatos.

- **“Muitos rejeitados no pós-backtest”**  
  O quick backtest (momentum simples) não mostra edge nesses ativos (CAGR ≤ 0 ou Sharpe/Profit Factor baixos). O sistema está a filtrar ativos onde a estratégia não ganha.

- **“Removidos no Final Safety Check”**  
  Esses ativos pareceram bons no quick backtest mas, com a estratégia ML completa, tiveram CAGR negativo ou Sharpe baixo. O safety check evita que entrem na lista final e nos sinais.

- **“Apenas 1 ou 2 ativos selecionados”**  
  O sistema está a ser conservador: só mantém ativos com histórico de lucro e risco aceitável. Pode baixar ligeiramente MIN_SHARPE ou MIN_PROFIT_FACTOR (mantendo MIN_CAGR=0) para obter mais 1–2 ativos, com o custo de aceitar mais volatilidade ou menor profit factor.

- **Sinais “BUY NOW” / “HOLD” / “WAIT”**  
  Devem ser lidos como **sugestões** com base no último dia. O utilizador deve cruzar com o seu contexto (horizonte, risco, custos reais) e confirmar que os dados estão atualizados.

---

## 14. Resumo em uma página

| O que faz | Como |
|-----------|------|
| **Universo** | Utilizador (opcional) + universo base (ETFs, USA, Europa PT/ES/FR/DE/NL/IT). |
| **1.ª triagem** | Profiling + filtros heurísticos (vol, liquidez por bolsa, tendência, drawdown). |
| **2.ª triagem** | Quick backtest (momentum) → filtros por CAGR>0, Sharpe, PF, MaxDD, win rate. |
| **Estratégia** | LightGBM + meta-modelo + regime (HMM) → score → Long/Short/Cash por dia. |
| **3.ª triagem** | Full backtest → Final Safety Check (CAGR>0 e Sharpe≥0.2 no full backtest). |
| **Output** | Lista final de ativos, sinais “último dia” (BUY/HOLD/SELL/WAIT), relatório e gráficos. |
| **Objetivo** | Selecionar ativos com edge histórico e dar um conselho operacional claro para o dia a dia. |

Este manual reflete o comportamento da aplicação tal como implementada; ao alterar limiares ou lógica nos ficheiros referidos, convém atualizar o manual em conformidade.
