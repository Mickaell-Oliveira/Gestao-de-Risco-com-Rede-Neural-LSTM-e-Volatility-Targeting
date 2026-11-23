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

        # Volatilidade real (5 dias)
        df["Real_Vol"] = self.real_vol.estimate(df["Returns"], horizon=5)
        df["Z_Score_Real"] = self._zscore(df["Real_Vol"], w)

        # Médias exponenciais
        df["EMA_7"] = df["Close"].ewm(span=7, adjust=False).mean()
        df["EMA_21"] = df["Close"].ewm(span=21, adjust=False).mean()

        return df
