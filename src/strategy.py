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
            "Meta-Estratégia Heston-GARCH": self._apply_rule(bullish, df["Z_Score_Unified"]),
            "Estratégia com Volatilidade Real": self._apply_rule(bullish, df["Z_Score_Real"]),
        }


class VolatilityTargetingStrategy:
    def __init__(self, config=CONFIG):
        self.config = config

    def generate_weights(self, df):
        # Peso contínuo: alvo / vol prevista
        target_vol = self.config["target_vol"]
        weights = (target_vol / df["Vol_Consensus"]).clip(0.0, 1.0)
        return weights.fillna(0.0)
