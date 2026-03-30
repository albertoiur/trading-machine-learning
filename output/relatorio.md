# Relatório do Sistema de Trading Quantitativo
Universo analisado: 121 ativos (de 122 solicitados)
Ativos selecionados para estratégia (após Final Safety Check): ['BCP.LS', 'TEF.MC', 'BAC', 'JPM']

## Universo e Filtros
- **Universo inicial:** 121 ativos
- **Após filtros heurísticos:** 94 ativos
- **Após quick backtest:** 94 ativos
- **Após filtros pós-backtest:** 6 ativos
- **Ativos finais selecionados:** 4

### Rejeitados pelos filtros heurísticos (com razão)
- **ADBE**: tendência negativa (trend_strength=-0.000)
- **ADS.DE**: tendência negativa (trend_strength=-0.000)
- **AKZA.AS**: tendência negativa (trend_strength=-0.000)
- **BAS.DE**: tendência negativa (trend_strength=-0.000)
- **BAYN.DE**: tendência negativa (trend_strength=-0.000)
- **BMW.DE**: tendência negativa (trend_strength=-0.000)
- **CAP.PA**: tendência negativa (trend_strength=-0.000)
- **DIS**: tendência negativa (trend_strength=-0.000)
- **DSY.PA**: tendência negativa (trend_strength=-0.000)
- **EDP.LS**: tendência negativa (trend_strength=-0.000)
- **EDPR.LS**: tendência negativa (trend_strength=-0.000)
- **FER.MC**: movimento insuficiente (max_drawdown=-17.8% > -20%)
- **GRF.MC**: tendência negativa (trend_strength=-0.000)
- **HEIA.AS**: tendência negativa (trend_strength=-0.000)
- **INTC**: tendência negativa (trend_strength=-0.000)
- **MBG.DE**: tendência negativa (trend_strength=-0.000)
- **MC.PA**: tendência negativa (trend_strength=-0.000)
- **MCD**: movimento insuficiente (max_drawdown=-18.2% > -20%)
- **PEP**: tendência negativa (trend_strength=-0.000)
- **PHIA.AS**: tendência negativa (trend_strength=-0.000)
- **RAND.AS**: tendência negativa (trend_strength=-0.000)
- **SAN.PA**: tendência negativa (trend_strength=-0.000)
- **STMMI.MI**: tendência negativa (trend_strength=-0.000)
- **TLT**: tendência negativa (trend_strength=-0.000)
- **UNH**: tendência negativa (trend_strength=-0.000)
- **VOW3.DE**: tendência negativa (trend_strength=-0.000)
- **XLV**: volatilidade insuficiente (14.5% < 15%)

### Ativos finais para trading
- BCP.LS
- TEF.MC
- BAC
- JPM

---

## Seleção de Ativos
### Ranking completo
- 1) **BCP.LS** (score 0.46) — ✓ selecionado
- 2) **RMS.PA** (score 0.32) — rejeitado
- 3) **INGA.AS** (score 0.31) — rejeitado
- 4) **ITX.MC** (score 0.31) — rejeitado
- 5) **TEF.MC** (score 0.30) — ✓ selecionado
- 6) **EGL.LS** (score 0.28) — rejeitado
- 7) **BAC** (score 0.27) — ✓ selecionado
- 8) **IAG.MC** (score 0.26) — rejeitado
- 9) **CTT.LS** (score 0.23) — rejeitado
- 10) **JPM** (score 0.23) — ✓ selecionado
- 11) **TSLA** (score 0.21) — rejeitado
- 12) **ACA.PA** (score 0.21) — rejeitado
- 13) **DTE.DE** (score 0.21) — rejeitado
- 14) **SEM.LS** (score 0.20) — rejeitado
- 15) **UCG.MI** (score 0.19) — rejeitado
- 16) **EN.PA** (score 0.18) — rejeitado
- 17) **DG.PA** (score 0.18) — rejeitado
- 18) **REP.MC** (score 0.17) — rejeitado
- 19) **ISP.MI** (score 0.16) — rejeitado
- 20) **JMT.LS** (score 0.16) — rejeitado
- 21) **MAP.MC** (score 0.15) — rejeitado
- 22) **CS.PA** (score 0.15) — rejeitado
- 23) **JNJ** (score 0.01) — rejeitado
- 24) **ENR.DE** (score 0.01) — rejeitado
- 25) **G.MI** (score 0.01) — rejeitado
- 26) **GLD** (score 0.01) — rejeitado
- 27) **SAN.MC** (score 0.01) — rejeitado
- 28) **AAPL** (score 0.01) — rejeitado
- 29) **PRY.MI** (score 0.01) — rejeitado
- 30) **KO** (score 0.01) — rejeitado
- 31) **IBE.MC** (score 0.01) — rejeitado
- 32) **LDO.MI** (score 0.01) — rejeitado
- 33) **BNP.PA** (score 0.01) — rejeitado
- 34) **GS** (score 0.01) — rejeitado
- 35) **COST** (score 0.01) — rejeitado
- 36) **UNA.AS** (score 0.01) — rejeitado
- 37) **CABK.MC** (score 0.01) — rejeitado
- 38) **TTE.PA** (score 0.01) — rejeitado
- 39) **XLF** (score 0.01) — rejeitado
- 40) **NOS.LS** (score 0.01) — rejeitado
- 41) **SIE.DE** (score 0.01) — rejeitado
- 42) **NVG.LS** (score 0.01) — rejeitado
- 43) **ACS.MC** (score 0.01) — rejeitado
- 44) **XLY** (score 0.01) — rejeitado
- 45) **ENI.MI** (score 0.01) — rejeitado
- 46) **SON.LS** (score 0.01) — rejeitado
- 47) **PG** (score 0.01) — rejeitado
- 48) **NVDA** (score 0.01) — rejeitado
- 49) **DB1.DE** (score 0.01) — rejeitado
- 50) **AENA.MC** (score 0.01) — rejeitado
- 51) **ORCL** (score 0.01) — rejeitado
- 52) **WMT** (score 0.01) — rejeitado
- 53) **XOM** (score 0.01) — rejeitado
- 54) **ALV.DE** (score 0.01) — rejeitado
- 55) **BBVA.MC** (score 0.01) — rejeitado
- 56) **VWO** (score 0.01) — rejeitado
- 57) **SU.PA** (score 0.01) — rejeitado
- 58) **ENEL.MI** (score 0.01) — rejeitado
- 59) **AMZN** (score 0.01) — rejeitado
- 60) **HD** (score 0.01) — rejeitado
- 61) **OR.PA** (score 0.01) — rejeitado
- 62) **VEA** (score 0.01) — rejeitado
- 63) **EEM** (score 0.01) — rejeitado
- 64) **META** (score 0.01) — rejeitado
- 65) **TIT.MI** (score 0.01) — rejeitado
- 66) **QQQ** (score 0.01) — rejeitado
- 67) **AIR.PA** (score 0.01) — rejeitado
- 68) **KPN.AS** (score 0.01) — rejeitado
- 69) **AD.AS** (score 0.01) — rejeitado
- 70) **MSFT** (score 0.01) — rejeitado
- 71) **ABN.AS** (score 0.01) — rejeitado
- 72) **SPY** (score 0.01) — rejeitado
- 73) **ASML.AS** (score 0.01) — rejeitado
- 74) **EFA** (score 0.01) — rejeitado
- 75) **XLE** (score 0.01) — rejeitado
- 76) **NFLX** (score 0.01) — rejeitado
- 77) **DBK.DE** (score 0.01) — rejeitado
- 78) **XLK** (score 0.01) — rejeitado
- 79) **SAP.DE** (score 0.01) — rejeitado
- 80) **ELE.MC** (score 0.01) — rejeitado
- 81) **CVX** (score 0.01) — rejeitado
- 82) **IWM** (score 0.01) — rejeitado
- 83) **V** (score 0.01) — rejeitado
- 84) **RENE.LS** (score 0.01) — rejeitado
- 85) **GALP.LS** (score 0.01) — rejeitado
- 86) **AMD** (score 0.01) — rejeitado
- 87) **VIE.PA** (score 0.01) — rejeitado
- 88) **MUV2.DE** (score 0.01) — rejeitado
- 89) **RWE.DE** (score 0.01) — rejeitado
- 90) **CRM** (score 0.01) — rejeitado
- 91) **GOOG** (score 0.01) — rejeitado
- 92) **GOOGL** (score 0.01) — rejeitado
- 93) **NBA.LS** (score 0.01) — rejeitado
- 94) **SNC.LS** (score 0.01) — rejeitado

### Ativos selecionados
- BCP.LS
- TEF.MC
- BAC
- JPM

### Métricas do quick backtest (ativos selecionados)
- **BCP.LS**: score=0.46, sharpe=0.666, win_rate=52.1%, profit_factor=1.12, max_drawdown=37.5%, total_return=145.4%
- **TEF.MC**: score=0.30, sharpe=0.483, win_rate=51.5%, profit_factor=1.09, max_drawdown=21.9%, total_return=51.7%
- **BAC**: score=0.27, sharpe=0.423, win_rate=49.1%, profit_factor=1.08, max_drawdown=39.2%, total_return=47.2%
- **JPM**: score=0.23, sharpe=0.295, win_rate=52.0%, profit_factor=1.05, max_drawdown=32.9%, total_return=23.3%

### Ativos rejeitados
- ABN.AS
- DTE.DE
- IWM
- AD.AS
- IBE.MC
- AIR.PA
- ELE.MC
- NBA.LS
- DBK.DE
- TIT.MI
- KO
- SU.PA
- EFA
- TSLA
- SIE.DE
- CRM
- EGL.LS
- V
- VEA
- RWE.DE
- SON.LS
- ENI.MI
- AENA.MC
- NOS.LS
- GOOG
- DG.PA
- CTT.LS
- WMT
- EEM
- XLF
- GOOGL
- XLY
- CVX
- INGA.AS
- MAP.MC
- SPY
- REP.MC
- RENE.LS
- BNP.PA
- SNC.LS
- ORCL
- GLD
- UNA.AS
- NVDA
- MSFT
- PG
- XOM
- NVG.LS
- UCG.MI
- GS
- IAG.MC
- VWO
- SAN.MC
- MUV2.DE
- CS.PA
- ENR.DE
- ISP.MI
- KPN.AS
- PRY.MI
- TTE.PA
- BBVA.MC
- META
- RMS.PA
- DB1.DE
- XLE
- QQQ
- SEM.LS
- VIE.PA
- JNJ
- EN.PA
- NFLX
- G.MI
- ALV.DE
- OR.PA
- XLK
- HD
- SAP.DE
- AMD
- CABK.MC
- ACS.MC
- LDO.MI
- ENEL.MI
- AMZN
- ASML.AS
- JMT.LS
- COST
- AAPL
- GALP.LS
- ITX.MC
- ACA.PA

### Explicação automática
O sistema avaliou todos os ativos com um backtest rápido (momentum) e um modelo de ranking. Foram selecionados os ativos onde a estratégia apresenta maior expectativa de desempenho (score mais alto). Em média, os ativos selecionados têm score 0.32 e os rejeitados 0.05. A estratégia tende a funcionar melhor em ativos com maior persistência de momentum e volatilidade adequada; ativos rejeitados podem ter menor edge ou perfil menos compatível com o modelo.

### Removidos no Final Safety Check (Full Backtest)
*Ativos que passaram no Quick Backtest mas falharam no backtest completo (CAGR ≤ 0% ou Sharpe < 0.2).*

- **INGA.AS**: CAGR full backtest -12.6% <= 0.0%
- **ACA.PA**: CAGR full backtest -20.4% <= 0.0%


---

## Sinais de Trading Atuais (Último Dia)

*Sinais gerados pelo modelo no último dia de dados disponível. Verifica se os dados estão atualizados até hoje.*

### BCP.LS
- **Data:** 2026-03-27
- **Preço Fecho:** 0.8080
- **Posição Atual:** 1 (Comprado)
- **Sinal Último Dia:** Buy
- **Tendência (Score):** 0.46
- **Conselho:** ACTION: BUY NOW

### TEF.MC
- **Data:** 2026-03-27
- **Preço Fecho:** 3.6720
- **Posição Atual:** 1 (Comprado)
- **Sinal Último Dia:** Buy
- **Tendência (Score):** 0.30
- **Conselho:** ACTION: BUY NOW

### BAC
- **Data:** 2026-03-27
- **Preço Fecho:** 46.9700
- **Posição Atual:** -1 (Vendido)
- **Sinal Último Dia:** Sell
- **Tendência (Score):** 0.27
- **Conselho:** ACTION: CLOSE POSITION / SELL

### JPM
- **Data:** 2026-03-27
- **Preço Fecho:** 282.8400
- **Posição Atual:** -1 (Vendido)
- **Sinal Último Dia:** Sell
- **Tendência (Score):** 0.23
- **Conselho:** ACTION: CLOSE POSITION / SELL


---


## JPM
- **CAGR (%)**: 10.2660
- **Sharpe Ratio**: 0.5236
- **Sortino Ratio**: 0.8404
- **Max Drawdown (%)**: -24.9126
- **Calmar Ratio**: 0.4121
- **N_Trades**: 32

## BAC
- **CAGR (%)**: 11.4462
- **Sharpe Ratio**: 0.5428
- **Sortino Ratio**: 1.0970
- **Max Drawdown (%)**: -32.3063
- **Calmar Ratio**: 0.3543
- **N_Trades**: 7

## BCP.LS
- **CAGR (%)**: 14.2466
- **Sharpe Ratio**: 0.6018
- **Sortino Ratio**: 0.8087
- **Max Drawdown (%)**: -21.2908
- **Calmar Ratio**: 0.6691
- **N_Trades**: 24

## TEF.MC
- **CAGR (%)**: 33.2214
- **Sharpe Ratio**: 1.2727
- **Sortino Ratio**: 2.6024
- **Max Drawdown (%)**: -15.7098
- **Calmar Ratio**: 2.1147
- **N_Trades**: 24

## ACA.PA
- **CAGR (%)**: -20.3999
- **Sharpe Ratio**: -1.0182
- **Sortino Ratio**: -1.5216
- **Max Drawdown (%)**: -21.6902
- **Calmar Ratio**: -0.9405
- **N_Trades**: 81

## INGA.AS
- **CAGR (%)**: -12.5718
- **Sharpe Ratio**: -0.4977
- **Sortino Ratio**: -0.7174
- **Max Drawdown (%)**: -27.8187
- **Calmar Ratio**: -0.4519
- **N_Trades**: 68

## Resumo
- **JPM**: CAGR=10.27%, Sharpe=0.52, MaxDD=-24.91%
- **BAC**: CAGR=11.45%, Sharpe=0.54, MaxDD=-32.31%
- **BCP.LS**: CAGR=14.25%, Sharpe=0.60, MaxDD=-21.29%
- **TEF.MC**: CAGR=33.22%, Sharpe=1.27, MaxDD=-15.71%
- **ACA.PA**: CAGR=-20.40%, Sharpe=-1.02, MaxDD=-21.69%
- **INGA.AS**: CAGR=-12.57%, Sharpe=-0.50, MaxDD=-27.82%
