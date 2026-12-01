import os
import tempfile
import matplotlib.pyplot as plt
from .config import CONFIG, RESULTS_DIR


class ResultPlotter:
    META_KEY = "Meta-Estratégia Heston-GARCH"
    REAL_KEY = "Estratégia com Volatilidade Real"
    PHASE2_KEY = "Fase 2: Volatility Targeting + CDI"

    def __init__(self, output_dir=RESULTS_DIR, config=CONFIG):
        self.output_dir = output_dir
        self.config = config
        plt.style.use("seaborn-v0_8-darkgrid" if "seaborn-v0_8-darkgrid" in plt.style.available else "default")

    def plot_comparison(self, sp500_res, ibov_res, show=False):
        fig, ax = plt.subplots(figsize=(12, 5))

        # Curvas de retorno
        sp_ret = (sp500_res[self.META_KEY]["equity_curve"] - 1.0) * 100.0
        ib_ret = (ibov_res[self.META_KEY]["equity_curve"] - 1.0) * 100.0
        sp_bh = (sp500_res["Buy & Hold"]["equity_curve"] - 1.0) * 100.0
        ib_bh = (ibov_res["Buy & Hold"]["equity_curve"] - 1.0) * 100.0

        ax.plot(sp_ret.index, sp_ret, label=f"Meta-Estratégia S&P 500 ({sp_ret.iloc[-1]:.1f}%)", color="#1f77b4", linewidth=2.2)
        ax.plot(ib_ret.index, ib_ret, label=f"Meta-Estratégia Ibovespa ({ib_ret.iloc[-1]:.1f}%)", color="#2ca02c", linewidth=2.2)
        ax.plot(sp_bh.index, sp_bh, label=f"Buy & Hold S&P 500 ({sp_bh.iloc[-1]:.1f}%)", color="#1f77b4", linestyle="--", alpha=0.5)
        ax.plot(ib_bh.index, ib_bh, label=f"Buy & Hold Ibovespa ({ib_bh.iloc[-1]:.1f}%)", color="#2ca02c", linestyle="--", alpha=0.5)

        ax.set_title("Comparativo de Rentabilidade: S&P 500 vs. Ibovespa (2018 - 2025)", fontsize=12, weight="bold")
        ax.set_xlabel("Ano")
        ax.set_ylabel("Retorno Acumulado (%)")
        ax.axhline(0, color="black", linewidth=0.8, linestyle=":")
        ax.legend(loc="upper left")
        plt.tight_layout()

        self._save(fig, "grafico_comparativo_sp500_ibov.png")
        if show:
            plt.show()
        plt.close(fig)

    def plot_panic_override(self, ibov_df, ibov_res, show=False):
        # Recorte COVID-19
        mask = (ibov_df.index >= "2019-10-01") & (ibov_df.index <= "2020-07-01")
        df_c = ibov_df.loc[mask].copy()
        pos_c = ibov_res[self.META_KEY]["position"].loc[mask]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})

        # Painel de preços
        ax1.plot(df_c.index, df_c["Close"], label="Ibovespa", color="black", linewidth=1.4)
        ax1.plot(df_c.index, df_c["EMA_7"], label="EMA 7", color="blue", linestyle="--")
        ax1.plot(df_c.index, df_c["EMA_21"], label="EMA 21", color="orange", linestyle="--")
        ax1.fill_between(df_c.index, df_c["Close"].min() * 0.95, df_c["Close"].max() * 1.05,
                         where=(pos_c == 1), color="green", alpha=0.15, label="Comprado (Long)")
        ax1.fill_between(df_c.index, df_c["Close"].min() * 0.95, df_c["Close"].max() * 1.05,
                         where=(pos_c == 0), color="red", alpha=0.15, label="Panic Override (Proteção)")
        ax1.set_title("Proteção na Crise de 2020: Ibovespa e Panic Override", fontsize=12, weight="bold")
        ax1.set_ylabel("Pontos")
        ax1.legend(loc="lower left", fontsize=9)

        # Painel do Z-score
        ax2.plot(df_c.index, df_c["Z_Score_Unified"], label="Z-Score Unificado", color="purple", linewidth=1.4)
        ax2.axhline(self.config["z_panic"], color="red", linestyle="--", label=f"Pânico (Z = {self.config['z_panic']})")
        ax2.axhline(self.config["z_calm"], color="green", linestyle=":", label=f"Calma (Z = {self.config['z_calm']})")
        ax2.axhline(0, color="grey", linewidth=0.8)
        ax2.set_ylabel("Z-Score")
        ax2.set_xlabel("Data")
        ax2.legend(loc="upper left", fontsize=9)

        plt.tight_layout()
        self._save(fig, "grafico_panic_override_2020.png")
        if show:
            plt.show()
        plt.close(fig)

    def plot_real_volatility_comparison(self, ibov_res, show=False):
        fig, ax = plt.subplots(figsize=(12, 5.5))

        # Estilo limpo (3 curvas)
        styles = {
            "Buy & Hold": ("#555555", "--", 1.5),
            self.META_KEY: ("#2ca02c", "-", 2.3),
            self.REAL_KEY: ("#1f77b4", "-", 2.3),
        }

        for name, res in ibov_res.items():
            ret = (res["equity_curve"] - 1.0) * 100.0
            color, ls, lw = styles.get(name, ("black", "-", 1.5))
            ax.plot(ret.index, ret, label=f"{name} ({ret.iloc[-1]:.1f}%)", color=color, linestyle=ls, linewidth=lw)

        ax.set_title("Ibovespa: Buy & Hold vs. Heston-GARCH vs. Volatilidade Real (2018 - 2025)", fontsize=12, weight="bold")
        ax.set_xlabel("Ano")
        ax.set_ylabel("Retorno Acumulado (%)")
        ax.axhline(0, color="black", linewidth=0.8, linestyle=":")
        ax.legend(loc="upper left", fontsize=10)
        plt.tight_layout()

        self._save(fig, "grafico_ibov_volatilidade_real.png")
        if show:
            plt.show()
        plt.close(fig)

    def plot_vol_real_vs_predicted(self, ibov_df, show=False):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)

        # Volatilidade anualizada (%)
        ax1.plot(ibov_df.index, ibov_df["Real_Vol"], label="Volatilidade Real (5d)", color="#1f77b4", alpha=0.7, linewidth=1.2)
        ax1.plot(ibov_df.index, ibov_df["Vol_Consensus"], label="Volatilidade Prevista (Heston-GARCH)", color="#2ca02c", linewidth=1.5)
        ax1.set_title("Ibovespa: Volatilidade Real vs. Prevista e Gatilho de Pânico", fontsize=12, weight="bold")
        ax1.set_ylabel("Volatilidade Anualizada (%)")
        ax1.legend(loc="upper right", fontsize=9.5)

        # Comparação dos Z-Scores
        ax2.plot(ibov_df.index, ibov_df["Z_Score_Real"], label="Z-Score Vol. Real", color="#1f77b4", alpha=0.7, linewidth=1.1)
        ax2.plot(ibov_df.index, ibov_df["Z_Score_Unified"], label="Z-Score Heston-GARCH", color="#2ca02c", linewidth=1.3)
        ax2.axhline(self.config["z_panic"], color="red", linestyle="--", linewidth=1.2, label=f"Pânico (Z = {self.config['z_panic']})")
        ax2.axhline(0, color="grey", linewidth=0.8)
        ax2.set_ylabel("Z-Score")
        ax2.set_xlabel("Ano")
        ax2.legend(loc="upper right", fontsize=9.5)

        plt.tight_layout()
        self._save(fig, "grafico_vol_real_vs_prevista_ibov.png")
        if show:
            plt.show()
        plt.close(fig)

    def plot_phase2_comparison(self, ibov_res, show=False):
        fig, ax = plt.subplots(figsize=(12, 5.5))

        # Curvas da evolução (Ibovespa)
        bh = (ibov_res["Buy & Hold"]["equity_curve"] - 1.0) * 100.0
        f1 = (ibov_res[self.META_KEY]["equity_curve"] - 1.0) * 100.0
        f2 = (ibov_res[self.PHASE2_KEY]["equity_curve"] - 1.0) * 100.0

        ax.plot(bh.index, bh, label=f"Buy & Hold Ibovespa ({bh.iloc[-1]:.1f}%)", color="#555555", linestyle="--", linewidth=1.5)
        ax.plot(f1.index, f1, label=f"Fase 1: Heston-GARCH Binária ({f1.iloc[-1]:.1f}%)", color="#2ca02c", linewidth=2.0)
        ax.plot(f2.index, f2, label=f"Fase 2: Volatility Targeting + CDI ({f2.iloc[-1]:.1f}%)", color="#1f3a5f", linewidth=2.5)

        ax.set_title("Ibovespa: Evolução da Fase 1 para a Fase 2 (Volatility Targeting + CDI)", fontsize=12, weight="bold")
        ax.set_xlabel("Ano")
        ax.set_ylabel("Retorno Acumulado (%)")
        ax.axhline(0, color="black", linewidth=0.8, linestyle=":")
        ax.legend(loc="upper left", fontsize=10)
        plt.tight_layout()

        self._save(fig, "grafico_fase2_volatility_targeting_ibov.png")
        if show:
            plt.show()
        plt.close(fig)

    def plot_phase2_allocation(self, ibov_df, ibov_res, show=False):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.8), sharex=True, gridspec_kw={"height_ratios": [1, 1.2]})

        # Painel superior: Volatilidade vs. Alvo
        ax1.plot(ibov_df.index, ibov_df["Vol_Consensus"], label="Volatilidade Prevista (Heston-GARCH)", color="#2ca02c", linewidth=1.3)
        ax1.axhline(self.config["target_vol"], color="#d62728", linestyle="--", linewidth=1.3, label=f"Volatilidade-Alvo ({self.config['target_vol']:.0f}% a.a.)")
        ax1.set_title("Fase 2 (Ibovespa): Termostato de Risco e Alocação Dinâmica (Ações vs. CDI)", fontsize=12, weight="bold")
        ax1.set_ylabel("Volatilidade (% a.a.)")
        ax1.legend(loc="upper right", fontsize=9.5)

        # Painel inferior: Composição da carteira
        w_stock = ibov_res[self.PHASE2_KEY]["executed_pos"] * 100.0
        ax2.fill_between(w_stock.index, 0, w_stock, color="#2ca02c", alpha=0.65, label="Ações Ibovespa (%)")
        ax2.fill_between(w_stock.index, w_stock, 100, color="#6baed6", alpha=0.45, label="Renda Fixa CDI (%)")
        ax2.set_ylabel("Alocação (%)")
        ax2.set_xlabel("Ano")
        ax2.set_ylim(0, 100)
        ax2.legend(loc="lower left", fontsize=9.5)

        plt.tight_layout()
        self._save(fig, "grafico_fase2_alocacao_dinamica_ibov.png")
        if show:
            plt.show()
        plt.close(fig)

    def plot_phase3_lstm(self, forecast_df, p3_results, show=False):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.8), sharex=True)

        # Painel superior: Previsão vs. Volatilidade Realizada (5d)
        valid = forecast_df.dropna(subset=["Real_Vol_Future"])
        ax1.plot(valid.index, valid["Real_Vol_Future"], label="Volatilidade Realizada (5d)", color="#555555", alpha=0.55, linewidth=1.2)
        ax1.plot(valid.index, valid["GARCH"], label="GARCH (5 passos)", color="#2ca02c", linewidth=1.4, alpha=0.85)
        ax1.plot(valid.index, valid["LSTM"], label="LSTM (treino 2017)", color="#1f3a5f", linewidth=1.8)
        ax1.set_title("Fase 3 (Ibovespa 2024–2025): Previsão de Volatilidade e Desempenho da Carteira", fontsize=12, weight="bold")
        ax1.set_ylabel("Volatilidade (% a.a.)")
        ax1.legend(loc="upper right", ncol=3, fontsize=9)

        # Painel inferior: Retorno acumulado (%) no período de teste
        styles = {
            "Buy & Hold": ("#555555", "--", 1.5),
            "Histórica 21d": ("#ff7f0e", ":", 1.8),
            "GARCH": ("#2ca02c", "-", 2.0),
            "LSTM": ("#1f3a5f", "-", 2.5),
        }
        for name in ("Buy & Hold", "Histórica 21d", "GARCH", "LSTM"):
            ret = (p3_results[name]["equity_curve"] - 1.0) * 100.0
            color, ls, lw = styles[name]
            ax2.plot(ret.index, ret, label=f"{name} ({ret.iloc[-1]:.2f}%)", color=color, linestyle=ls, linewidth=lw)

        ax2.axhline(0, color="black", linewidth=0.8, linestyle=":")
        ax2.set_ylabel("Retorno Acumulado (%)")
        ax2.set_xlabel("Data")
        ax2.legend(loc="upper left", ncol=2, fontsize=9.5)

        plt.tight_layout()
        self._save(fig, "grafico_fase3_lstm_ibov.png")
        if show:
            plt.show()
        plt.close(fig)

    def _save(self, fig, filename):
        os.makedirs(self.output_dir, exist_ok=True)
        path = os.path.join(self.output_dir, filename)
        try:
            fig.savefig(path, dpi=300)
        except PermissionError:
            fallback = os.path.join(tempfile.gettempdir(), filename)
            fig.savefig(fallback, dpi=300)
