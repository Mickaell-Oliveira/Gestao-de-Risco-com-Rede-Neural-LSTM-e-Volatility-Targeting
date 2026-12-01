import pandas as pd
from src import (
    ASSET_PARAMS,
    CONFIG,
    MarketDataLoader,
    RiskIndicators,
    Backtester,
    Phase3Backtester,
    VolatilityDatasetBuilder,
    LSTMVolatilityModel,
    GarchHorizonModel,
    ResultPlotter,
)


def run_asset_pipeline(ticker, loader, indicators, backtester, include_phase2=False):
    params = ASSET_PARAMS[ticker]
    print(f"Processando {params['name']} ({ticker})...")

    # Carga e indicadores
    df = loader.load(ticker)
    df = indicators.compute(df, params)

    # Simulação e métricas
    df_eval, results = backtester.run(df, include_phase2=include_phase2)
    summary = backtester.summarize(results, params["name"])
    return df_eval, results, summary


def run_phase3_pipeline(loader, plotter):
    print("\nProcessando Fase 3: Previsão de Volatilidade com LSTM (Ibovespa 2024–2025)...")
    ib_raw = loader.load("^BVSP").sort_index()
    cdi_daily = loader.load_daily_cdi("2023-12-01", ib_raw.index.max())

    builder = VolatilityDatasetBuilder(CONFIG)
    ib_df = builder.compute(ib_raw)
    test_dates = ib_df.index[ib_df.index.year.isin(CONFIG["lstm_test_years"])]

    # Modelos: LSTM (treino 2017), GARCH (5 passos) e Histórica 21d
    lstm_model = LSTMVolatilityModel(CONFIG)
    lstm_vol_2017, _ = lstm_model.estimate(ib_df, builder)
    garch_vol = GarchHorizonModel(CONFIG).estimate(ib_df["Returns"], test_dates)

    # Experimento adicional: treino ampliado desde 1994
    ib_raw_1994 = loader.load_extended_ibov(ib_raw)
    ib_df_1994 = builder.compute(ib_raw_1994)
    lstm_vol_1994, _ = lstm_model.estimate(ib_df_1994, builder)

    forecast = pd.DataFrame({
        "Real_Vol_Future": ib_df.loc[test_dates, "Real_Vol_Future"],
        "Histórica 21d": ib_df.loc[test_dates, "Vol_21"],
        "GARCH": garch_vol,
        "LSTM": lstm_vol_2017,
        "LSTM (desde 1994)": lstm_vol_1994,
    }, index=test_dates)

    p3_bt = Phase3Backtester(CONFIG)
    cols = ("Histórica 21d", "GARCH", "LSTM", "LSTM (desde 1994)")
    err_table = p3_bt.evaluate_forecasts(forecast, cols)
    p3_res = p3_bt.run(forecast, ib_df["Returns"], cdi_daily, cols)
    p3_summary = p3_bt.summarize(p3_res, cdi_daily)

    print("\n" + "=" * 98)
    print("FASE 3 - QUALIDADE DA PREVISÃO DE VOLATILIDADE (IBOVESPA 2024 - 2025)")
    print("=" * 98)
    print(err_table.to_string(index=False))
    print("=" * 98)
    print("FASE 3 - BACKTEST VOLATILITY TARGETING + CDI DIÁRIO (IBOVESPA 2024 - 2025)")
    print("=" * 98)
    print(p3_summary.to_string(index=False))
    print("=" * 98)

    plotter.plot_phase3_lstm(forecast, p3_res)
    return forecast, err_table, p3_res, p3_summary


def main():
    loader = MarketDataLoader()
    indicators = RiskIndicators()
    backtester = Backtester()
    plotter = ResultPlotter()

    # Execução por índice (Fases 1 e 2)
    sp_df, sp_res, sp_table = run_asset_pipeline("^GSPC", loader, indicators, backtester, include_phase2=False)
    ib_df, ib_res, ib_table = run_asset_pipeline("^BVSP", loader, indicators, backtester, include_phase2=True)

    # Tabela consolidada
    comparison = pd.concat([sp_table, ib_table], ignore_index=True)
    print("\n" + "=" * 98)
    print("COMPARATIVO FASES 1 E 2 + VOLATILIDADE REAL: S&P 500 vs. IBOVESPA (2018 - 2025)")
    print("=" * 98)
    print(comparison.to_string(index=False))
    print("=" * 98)

    # Gráficos Fases 1 e 2
    plotter.plot_comparison(sp_res, ib_res)
    plotter.plot_panic_override(ib_df, ib_res)
    plotter.plot_real_volatility_comparison(ib_res)
    plotter.plot_vol_real_vs_predicted(ib_df)
    plotter.plot_phase2_comparison(ib_res)
    plotter.plot_phase2_allocation(ib_df, ib_res)

    # Execução Fase 3 (LSTM)
    run_phase3_pipeline(loader, plotter)
    print("\nGráficos atualizados na pasta 'resultados/'.")


if __name__ == "__main__":
    main()
