import pandas as pd
from src import (
    ASSET_PARAMS,
    MarketDataLoader,
    RiskIndicators,
    Backtester,
    ResultPlotter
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


def main():
    loader = MarketDataLoader()
    indicators = RiskIndicators()
    backtester = Backtester()
    plotter = ResultPlotter()

    # Execução por índice
    sp_df, sp_res, sp_table = run_asset_pipeline("^GSPC", loader, indicators, backtester, include_phase2=False)
    ib_df, ib_res, ib_table = run_asset_pipeline("^BVSP", loader, indicators, backtester, include_phase2=True)

    # Tabela consolidada
    comparison = pd.concat([sp_table, ib_table], ignore_index=True)
    print("\n" + "=" * 98)
    print("COMPARATIVO FASES 1 E 2 + VOLATILIDADE REAL: S&P 500 vs. IBOVESPA (2018 - 2025)")
    print("=" * 98)
    print(comparison.to_string(index=False))
    print("=" * 98)

    # Gráficos
    plotter.plot_comparison(sp_res, ib_res)
    plotter.plot_panic_override(ib_df, ib_res)
    plotter.plot_real_volatility_comparison(ib_res)
    plotter.plot_vol_real_vs_predicted(ib_df)
    plotter.plot_phase2_comparison(ib_res)
    plotter.plot_phase2_allocation(ib_df, ib_res)
    print("\nGráficos atualizados na pasta 'resultados/'.")


if __name__ == "__main__":
    main()
