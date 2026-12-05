import argparse
import sys
import pandas as pd
import yfinance as yf
from src.backtest.engine import BacktestEngine
from src.agents.graph import StrategyRobustnessChecker

def main():
    parser = argparse.ArgumentParser(description="Evaluate strategy robustness and backtest metrics on historical market data.")
    parser.add_argument("--ticker", type=str, default=None, help="Stock symbol to evaluate (e.g., TSLA, NVDA, AAPL)")
    parser.add_argument("--period", type=str, default="1y", help="Historical data timeframe (e.g., 6mo, 1y, 2y)")
    parser.add_argument("--stance", type=str, default="LONG", choices=["LONG", "SHORT"], help="Trading stance")
    parser.add_argument("--capital", type=float, default=100000.0, help="Initial capital in USD")
    args = parser.parse_args()

    # Dynamic interactive fallback if no ticker was supplied via CLI
    ticker = args.ticker
    if not ticker:
        try:
            ticker = input("🔍 No ticker provided. Enter a stock symbol to evaluate (e.g., TSLA, NVDA, AAPL): ").strip().upper()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting evaluation.")
            sys.exit(0)
            
        if not ticker:
            ticker = "AAPL"
            print(f"No input detected. Defaulting to {ticker}.")

    print(f"\n==================================================")
    print(f"📊 Running Strategy Evaluation for: {ticker}")
    print(f"   Period: {args.period} | Stance: {args.stance} | Capital: ${args.capital:,.2f}")
    print(f"==================================================\n")

    # 1. Fetch historical price data via yfinance
    print(f"Downloading historical data for {ticker} and SPY benchmark...")
    ticker_df = yf.download(ticker, period=args.period, progress=False)
    benchmark_df = yf.download("SPY", period=args.period, progress=False)

    if ticker_df.empty:
        print(f"❌ Error: Could not download historical data for ticker '{ticker}'. Please check the symbol.")
        return

    # Handle multi-index columns if returned by yfinance
    if isinstance(ticker_df.columns, pd.MultiIndex):
        ticker_df.columns = ticker_df.columns.get_level_values(0)
    if isinstance(benchmark_df.columns, pd.MultiIndex):
        benchmark_df.columns = benchmark_df.columns.get_level_values(0)

    strat_returns = ticker_df['Close'].pct_change().dropna()
    bench_returns = benchmark_df['Close'].pct_change().dropna()

    # 2. Run Quantitative Robustness Checker (PSR, DSR, Regimes)
    checker = StrategyRobustnessChecker(strat_returns)
    psr = checker.compute_psr()
    dsr = checker.compute_dsr(num_trials=50)
    mc_results = checker.monte_carlo_permutation_test()
    stability = checker.in_out_sample_stability()
    regime = checker.regime_consistency_test(bench_returns)

    print("\n--- Institutional Quantitative Metrics ---")
    print(f"• Probabilistic Sharpe Ratio (PSR): {psr:.4f} (Threshold > 0.60)")
    print(f"• Deflated Sharpe Ratio (DSR):     {dsr:.4f} (Threshold > 0.30)")
    print(f"• Monte Carlo Permutation p-value: {mc_results['p_value']:.4f}")
    print(f"• In-Sample Sharpe:                {stability['in_sample_sharpe']:.4f}")
    print(f"• Out-of-Sample Sharpe:            {stability['out_of_sample_sharpe']:.4f}")
    print(f"• Bear Regime Annualized Return:   {regime['bear_market_annualized_return']:.2%}")
    print(f"• Survives Bear Regime Drawdown:   {regime['survives_bear_regime']}")

    # 3. Run Backtest Engine Simulation
    engine = BacktestEngine(initial_capital=args.capital)
    backtest_results = engine.run_simulation(ticker_df, stance=args.stance)

    print("\n--- Backtest Engine Performance Results ---")
    for key, value in backtest_results.items():
        if isinstance(value, float):
            print(f"• {key.replace('_', ' ').title()}: {value:.4f}")
        else:
            print(f"• {key.replace('_', ' ').title()}: {value}")
            
    print(f"\n==================================================")
    print(f"✅ Evaluation complete for {ticker}!")
    print(f"==================================================\n")

if __name__ == "__main__":
    main()