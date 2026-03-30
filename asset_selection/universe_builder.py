"""
Universe Builder: universo base diversificado para seleção híbrida (heurísticas + ML).
"""

from __future__ import annotations


def get_default_universe() -> list[str]:
    """
    Devolve um universo inicial diversificado.
    Combina ETFs, mega caps USA, líquidos globais e Europa (PT, ES, FR, DE, NL, IT).
    """
    etfs = [
        "SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD",
        "XLF", "XLK", "XLE", "XLV", "XLY", "VWO", "VEA",
    ]
    mega_caps_usa = [
        "AAPL", "MSFT", "AMZN", "GOOG", "GOOGL", "META", "NVDA", "TSLA",
        "AMD", "NFLX", "CRM", "ORCL", "ADBE", "INTC",
    ]
    liquid_global = [
        "JPM", "BAC", "GS", "XOM", "CVX", "KO", "PEP", "MCD",
        "WMT", "COST", "UNH", "JNJ", "PG", "HD", "DIS", "V",
    ]
    # Portugal - Euronext Lisbon
    portugal = [
        "BCP.LS", "EDP.LS", "EDPR.LS", "GALP.LS", "JMT.LS", "NOS.LS",
        "RENE.LS", "SON.LS", "SNC.LS", "NVG.LS", "CTT.LS", "NBA.LS",
        "EGL.LS", "SEM.LS",
    ]
    # Espanha - Blue chips e empresas relevantes
    spain = [
        "ITX.MC", "IBE.MC", "SAN.MC", "TEF.MC", "REP.MC", "BBVA.MC",
        "ACS.MC", "FER.MC", "ELE.MC", "IAG.MC", "CABK.MC", "MAP.MC",
        "AENA.MC", "GRF.MC",
    ]
    # França - CAC 40 principais
    france = [
        "TTE.PA", "MC.PA", "OR.PA", "SAN.PA", "AIR.PA", "BNP.PA",
        "ACA.PA", "SU.PA", "CAP.PA", "RMS.PA", "DG.PA", "EN.PA",
        "CS.PA", "DSY.PA", "VIE.PA",
    ]
    # Alemanha - DAX principais
    germany = [
        "SAP.DE", "SIE.DE", "ALV.DE", "VOW3.DE", "BMW.DE", "MBG.DE",
        "BAS.DE", "BAYN.DE", "DB1.DE", "DBK.DE", "MUV2.DE", "DTE.DE",
        "ADS.DE", "ENR.DE", "RWE.DE",
    ]
    # Holanda - AEX principais
    netherlands = [
        "ASML.AS", "PHIA.AS", "HEIA.AS", "INGA.AS", "ABN.AS", "AD.AS",
        "AKZA.AS", "KPN.AS", "RAND.AS", "UNA.AS",
    ]
    # Itália - FTSE MIB principais
    italy = [
        "ENI.MI", "ISP.MI", "UCG.MI", "ENEL.MI", "TIT.MI", "STMMI.MI",
        "G.MI", "FCA.MI", "PRY.MI", "LDO.MI",
    ]
    europe = portugal + spain + france + germany + netherlands + italy
    combined = etfs + mega_caps_usa + liquid_global + europe
    # Remover duplicados mantendo ordem
    seen = set()
    out = []
    for t in combined:
        u = t.strip().upper()
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out
