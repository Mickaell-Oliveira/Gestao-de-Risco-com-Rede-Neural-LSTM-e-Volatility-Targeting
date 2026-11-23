import numpy as np
import pandas as pd
from .config import CONFIG


class HestonGarchStrategy:
    def __init__(self, config=CONFIG):
        self.config = config

    def _apply_rule(self, bullish, z_series):
        # Panic Override + filtro EMA
        pos = np.where(z_series > self.config["z_panic"], 0, np.where(bullish, 1, 0))
        return pd.Series(pos, index=bullish.index)

    def generate_positions(self, df):
        # Filtro de tendência
        bullish = df["EMA_7"] > df["EMA_21"]

        return {
            "Buy & Hold": pd.Series(1, index=df.index),
            "Nível 1: Apenas Tendência (EMA)": pd.Series(np.where(bullish, 1, 0), index=df.index),
            "Nível 2: Vol. Real Passada (21d)": self._apply_rule(bullish, df["Z_Score_Real_Past"]),
            "Nível 3: Meta-Estratégia Heston-GARCH": self._apply_rule(bullish, df["Z_Score_Unified"]),
            "Nível 4A: Vol. Real Futura (Oráculo 21d)": self._apply_rule(bullish, df["Z_Score_Real_Future_21d"]),
            "Nível 4B: Vol. Real Futura (Oráculo 5d)": self._apply_rule(bullish, df["Z_Score_Real_Future_5d"]),
        }
