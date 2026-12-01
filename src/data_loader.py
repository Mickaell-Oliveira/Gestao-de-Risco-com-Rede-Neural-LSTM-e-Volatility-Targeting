import os
from io import StringIO
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from .config import DATA_DIR, CONFIG, CDI_ANNUAL_RATES


class MarketDataLoader:
    def __init__(self, data_dir=DATA_DIR, config=CONFIG):
        self.data_dir = data_dir
        self.config = config

    def load(self, ticker):
        safe_ticker = ticker.replace("^", "")
        cache_path = os.path.join(self.data_dir, f"dados_{safe_ticker}.csv")
        df = self._read_cache(cache_path)

        # Download se necessário
        if df is None or df.empty:
            df = self._download(ticker, cache_path)

        close = self._extract_close(df, ticker)
        close = pd.to_numeric(close, errors="coerce").ffill().dropna()

        # Cálculo de retornos
        returns = close.pct_change().dropna()
        log_returns = np.log(close / close.shift(1)).dropna()
        cdi_daily = self._build_cdi_series(returns.index, ticker)

        return pd.DataFrame({
            "Close": close.loc[returns.index],
            "Returns": returns,
            "Log_Returns": log_returns,
            "CDI_Return": cdi_daily
        })

    def _build_cdi_series(self, index, ticker):
        # Taxa diária composta (apenas Ibovespa)
        if ticker != "^BVSP":
            return pd.Series(0.0, index=index)
        rates = [((1.0 + CDI_ANNUAL_RATES.get(dt.year, 0.10)) ** (1.0 / 252.0)) - 1.0 for dt in index]
        return pd.Series(rates, index=index)

    def _read_cache(self, path):
        if not (os.path.exists(path) and os.path.getsize(path) > 1000):
            return None
        try:
            return pd.read_csv(path, header=[0, 1], index_col=0, parse_dates=True)
        except Exception:
            try:
                return pd.read_csv(path, index_col=0, parse_dates=True)
            except Exception:
                return None

    def _download(self, ticker, cache_path):
        os.makedirs(self.data_dir, exist_ok=True)
        df = yf.download(
            ticker,
            start=self.config["start_burnin"],
            end=self.config["end_date"],
            auto_adjust=False,
            progress=False
        )
        if not df.empty:
            df.to_csv(cache_path)
        return df

    def _extract_close(self, df, ticker):
        if isinstance(df.columns, pd.MultiIndex):
            if ("Adj Close", ticker) in df.columns:
                return df[("Adj Close", ticker)]
            if ("Close", ticker) in df.columns:
                return df[("Close", ticker)]
            if "Close" in df.columns.levels[0]:
                return df["Close"].iloc[:, 0]
            return df.iloc[:, 0]

        if "Adj Close" in df.columns:
            return df["Adj Close"]
        if "Close" in df.columns:
            return df["Close"]
        return df.iloc[:, 0]

    def load_daily_cdi(self, start_date="2023-12-01", end_date=None):
        # Série diária BCB/SGS 12 com cache local
        cache_path = os.path.join(self.data_dir, "cdi_diario_sgs12.csv")
        if os.path.exists(cache_path) and os.path.getsize(cache_path) > 100:
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            return df.iloc[:, 0].rename("CDI_Return").sort_index()

        end_dt = pd.Timestamp(end_date or self.config["end_date"])
        url = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.12/dados"
        params = {
            "formato": "json",
            "dataInicial": pd.Timestamp(start_date).strftime("%d/%m/%Y"),
            "dataFinal": end_dt.strftime("%d/%m/%Y"),
        }
        resp = requests.get(url, params=params, timeout=45)
        resp.raise_for_status()
        dados = pd.DataFrame(resp.json())
        datas = pd.to_datetime(dados["data"], format="%d/%m/%Y")
        valores = pd.to_numeric(dados["valor"].astype(str).str.replace(",", ".", regex=False)) / 100.0
        serie = pd.Series(valores.to_numpy(), index=datas, name="CDI_Return").sort_index()
        try:
            os.makedirs(self.data_dir, exist_ok=True)
            serie.to_csv(cache_path)
        except PermissionError:
            pass
        return serie

    def load_extended_ibov(self, ib_raw):
        # Histórico B3 1994-2016 combinado ao cache atual
        cache_path = os.path.join(self.data_dir, "ibovespa_b3_1994_2016.csv")
        start_cache = ib_raw.index.min()

        if os.path.exists(cache_path) and os.path.getsize(cache_path) > 1000:
            hist_old = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        else:
            url = "https://raw.githubusercontent.com/AlexLucs/ibov/main/ibovespa_diario_1968_2026.csv"
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            b3 = pd.read_csv(StringIO(resp.text), sep=";", decimal=",")
            b3["data"] = pd.to_datetime(b3["data"], format="%d/%m/%Y")
            b3 = b3.set_index("data").sort_index()
            preco = b3.loc["1994-07-01":start_cache, "fechamento"]
            preco = preco.loc[preco.index < start_cache].astype(float)
            ret = preco.pct_change().dropna()
            hist_old = pd.DataFrame({
                "Close": preco.reindex(ret.index),
                "Returns": ret,
                "Log_Returns": np.log(preco / preco.shift(1)).reindex(ret.index),
                "CDI_Return": np.nan,
            })
            try:
                os.makedirs(self.data_dir, exist_ok=True)
                hist_old.to_csv(cache_path)
            except PermissionError:
                pass

        hist_old = hist_old.loc[hist_old.index < start_cache]
        return pd.concat([hist_old, ib_raw]).sort_index()
