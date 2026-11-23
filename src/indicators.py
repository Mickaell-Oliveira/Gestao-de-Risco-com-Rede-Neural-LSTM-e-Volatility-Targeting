from .config import CONFIG
from .volatility import HestonModel, GarchModel, RealVolatilityModel


class RiskIndicators:
    def __init__(self, config=CONFIG):
        self.config = config
        self.heston = HestonModel(config)
        self.garch = GarchModel(config)
        self.real_vol = RealVolatilityModel(config)

    def _zscore(self, series, window):
        # Padronização em janela móvel
        return (series - series.rolling(window).mean()) / series.rolling(window).std()

    def compute(self, df, params):
        df = df.copy()
        w = self.config["zscore_window"]

        # Previsões Heston e GARCH
        df["Heston_Vol"] = self.heston.estimate(df["Returns"], params)
        df["GARCH_Vol"] = self.garch.estimate(df["Log_Returns"])
        df["Vol_Consensus"] = (df["Heston_Vol"] + df["GARCH_Vol"]) / 2.0
        df["Z_Score_Unified"] = self._zscore(df["Vol_Consensus"], w)

        # Volatilidade real passada (21d)
        df["Real_Vol_Past_21d"] = self.real_vol.estimate_past(df["Returns"], window=w)
        df["Z_Score_Real_Past"] = self._zscore(df["Real_Vol_Past_21d"], w)

        # Volatilidade real futura (Oráculo)
        df["Real_Vol_Future_21d"] = self.real_vol.estimate_future_oracle(df["Returns"], horizon=21)
        df["Z_Score_Real_Future_21d"] = self._zscore(df["Real_Vol_Future_21d"], w)

        df["Real_Vol_Future_5d"] = self.real_vol.estimate_future_oracle(df["Returns"], horizon=5)
        df["Z_Score_Real_Future_5d"] = self._zscore(df["Real_Vol_Future_5d"], w)

        # Médias exponenciais
        df["EMA_7"] = df["Close"].ewm(span=7, adjust=False).mean()
        df["EMA_21"] = df["Close"].ewm(span=21, adjust=False).mean()

        return df
