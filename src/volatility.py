import numpy as np
import pandas as pd
from arch import arch_model
from .config import CONFIG


class HestonModel:
    def __init__(self, config=CONFIG):
        self.config = config

    def estimate(self, returns, params):
        # Semente fixa
        np.random.seed(self.config["seed"])
        n_days = len(returns)
        dt = 1.0 / 252.0
        horizon = self.config["heston_horizon_days"]
        n_sims = self.config["heston_sims"]

        kappa = params["kappa"]
        theta = params["theta"]
        sigma = params["sigma"]

        # Variância histórica 21d
        rolling_vol = returns.rolling(window=21).std() * np.sqrt(252)
        rolling_var = (rolling_vol.fillna(np.sqrt(theta)) ** 2).values

        heston_vol = np.zeros(n_days)
        Z = np.random.normal(0.0, 1.0, size=(horizon, n_sims))

        # Simulação Monte Carlo
        for t in range(n_days):
            v_paths = np.full(n_sims, max(rolling_var[t], 1e-6))
            for step in range(horizon):
                drift = kappa * (theta - v_paths) * dt
                diffusion = sigma * np.sqrt(np.maximum(v_paths, 1e-6)) * np.sqrt(dt) * Z[step]
                v_paths = np.maximum(v_paths + drift + diffusion, 1e-6)
            heston_vol[t] = np.sqrt(np.mean(v_paths)) * 100.0

        return pd.Series(heston_vol, index=returns.index)


class GarchModel:
    def __init__(self, config=CONFIG):
        self.config = config

    def estimate(self, log_returns):
        window = self.config["garch_window"]
        n = len(log_returns)
        garch_vol = np.zeros(n)

        scaled_rets = log_returns.values * 100.0
        sample_std = float(np.std(scaled_rets[:window]) * np.sqrt(252))
        last_sigma = sample_std

        # Janela móvel 250d
        for t in range(n):
            if t < window:
                garch_vol[t] = sample_std
                continue

            window_rets = scaled_rets[t - window:t]
            try:
                am = arch_model(window_rets, vol="Garch", p=1, q=1, mean="Constant", dist="normal", rescale=False)
                res = am.fit(disp="off", show_warning=False)
                var_next = res.forecast(horizon=1).variance.values[-1, 0]
                vol_ann = np.sqrt(var_next * 252.0)
                if np.isnan(vol_ann) or vol_ann <= 0.0 or vol_ann > 250.0:
                    vol_ann = last_sigma
            except Exception:
                vol_ann = last_sigma

            last_sigma = vol_ann
            garch_vol[t] = vol_ann

        return pd.Series(garch_vol, index=log_returns.index)


class RealVolatilityModel:
    def __init__(self, config=CONFIG):
        self.config = config

    def estimate(self, returns, horizon=5):
        # Volatilidade real observada
        return returns.rolling(window=horizon).std().shift(-horizon) * np.sqrt(252) * 100.0


class VolatilityDatasetBuilder:
    FEATURES = ("Returns", "Abs_Return", "Vol_5", "Vol_21", "Vol_60")

    def __init__(self, config=CONFIG):
        self.config = config

    def compute(self, df):
        # Features conhecidas em t e alvo futuro de 5 pregões
        out = df.copy()
        ret = out["Returns"]
        out["Abs_Return"] = ret.abs()
        for janela in (5, 21, 60):
            out[f"Vol_{janela}"] = ret.rolling(janela).std() * np.sqrt(252) * 100.0
        h = self.config["lstm_horizon"]
        out["Real_Vol_Future"] = ret.rolling(h).std().shift(-h) * np.sqrt(252) * 100.0
        return out

    def sequences(self, df, scaler):
        # Sequências de 60 pregões por data de decisão
        features = scaler.transform(df[list(self.FEATURES)].fillna(0.0))
        lookback = self.config["lstm_seq_len"]
        xs, positions = [], []
        for t in range(lookback - 1, len(df)):
            bloco = df.iloc[t - lookback + 1:t + 1][list(self.FEATURES)]
            if bloco.isna().any().any():
                continue
            xs.append(features[t - lookback + 1:t + 1])
            positions.append(t)
        return np.asarray(xs, dtype="float32"), np.asarray(positions, dtype=int)


class LSTMVolatilityModel:
    def __init__(self, config=CONFIG):
        self.config = config

    def _new_model(self, n_features):
        import tensorflow as tf

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(self.config["seed"])
        model = tf.keras.Sequential([
            tf.keras.layers.Input((self.config["lstm_seq_len"], n_features)),
            tf.keras.layers.LSTM(32),
            tf.keras.layers.Dropout(0.10),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(1),
        ])
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss="mse")
        return model

    def fit_predict_year(self, df, year, builder):
        import tensorflow as tf
        from sklearn.preprocessing import StandardScaler

        val_start = pd.Timestamp(year=year - 1, month=1, day=1)
        test_start = pd.Timestamp(year=year, month=1, day=1)
        idx = df.index
        h = self.config["lstm_horizon"]

        # Escalonamento restrito ao treino e proteção contra vazamento de horizonte
        train_rows = df.loc[idx < val_start, list(builder.FEATURES)].dropna()
        scaler = StandardScaler().fit(train_rows)
        X, pos = builder.sequences(df, scaler)
        dates = idx[pos]
        end_pos = pos + h
        label_end = pd.DatetimeIndex([idx[p] if p < len(idx) else pd.NaT for p in end_pos])
        target = df["Real_Vol_Future"].to_numpy()[pos]
        has_label = np.isfinite(target) & (target > 0)

        train = (dates < val_start) & (label_end < val_start) & has_label
        val = (dates >= val_start) & (dates < test_start) & (label_end < test_start) & has_label
        test = dates.year == year

        model = self._new_model(X.shape[-1])
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=self.config["lstm_patience"],
                restore_best_weights=True,
            )
        ]
        history = model.fit(
            X[train],
            np.log(target[train]),
            validation_data=(X[val], np.log(target[val])),
            epochs=self.config["lstm_epochs"],
            batch_size=self.config["lstm_batch_size"],
            callbacks=callbacks,
            shuffle=False,
            verbose=0,
        )
        pred = np.exp(model.predict(X[test], verbose=0).ravel())
        result = pd.Series(pred, index=dates[test], name="LSTM_Vol")
        return result, history.history

    def estimate(self, df, builder):
        # Previsão walk-forward anual (2024 e 2025)
        parts, histories = [], {}
        for year in self.config["lstm_test_years"]:
            pred, histories[year] = self.fit_predict_year(df, year, builder)
            parts.append(pred)
        return pd.concat(parts).sort_index(), histories


class GarchHorizonModel:
    def __init__(self, config=CONFIG):
        self.config = config

    def estimate(self, returns, dates):
        # GARCH(1,1) para horizonte de 5 pregões
        out = pd.Series(index=dates, dtype=float, name="GARCH_Vol")
        window = self.config["garch_window"]
        horizon = self.config["lstm_horizon"]
        for date in dates:
            history = returns.loc[:date].iloc[-window:]
            if len(history) != window or history.isna().any():
                continue
            am = arch_model(
                history.to_numpy() * 100.0,
                mean="Zero",
                vol="GARCH",
                p=1,
                q=1,
                dist="normal",
                rescale=False,
            )
            fit = am.fit(disp="off", show_warning=False)
            variances = fit.forecast(horizon=horizon, reindex=False).variance.iloc[-1].to_numpy()
            out.loc[date] = np.sqrt(variances.mean() * 252.0)
        return out
