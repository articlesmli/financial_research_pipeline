import sys
import os
import argparse
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm, skew, kurtosis

class StrategyRobustnessChecker:
    """
    Institutional-grade quantitative validation suite for measuring strategy robustness,
    overfitting risk, statistical significance, and stability.
    """
    
    def __init__(self, returns: pd.Series):
        self.returns = returns.dropna()
        self.T = len(self.returns)
        
    def compute_psr(self, sr_benchmark: float = 0.0) -> float:
        if self.T < 2:
            return 0.0
            
        mean_ret = self.returns.mean()
        std_ret = self.returns.std(ddof=1)
        if std_ret == 0:
            return 0.0
            
        sr_observed = mean_ret / std_ret
        s = skew(self.returns)
        k = kurtosis(self.returns, fisher=True)
        
        numerator = (sr_observed - sr_benchmark) * np.sqrt(self.T - 1)
        denominator = np.sqrt(1.0 - s * sr_observed + ((k) / 4.0) * (sr_observed ** 2))
        
        if denominator <= 0:
            return 0.0
            
        return float(norm.cdf(numerator / denominator))

    def compute_dsr(self, num_trials: int, sr_benchmark_trials: float = 0.0) -> float:
        if num_trials <= 1:
            return self.compute_psr(sr_benchmark_trials)
            
        euler_gamma = 0.5772156649
        expected_max_z = (
            (1 - euler_gamma) * norm.ppf(1.0 - 1.0 / num_trials) +
            euler_gamma * norm.ppf(1.0 - 1.0 / (num_trials * np.e))
        )
        
        trial_std_dev = self.returns.std(ddof=1)
        sr_hurdle = sr_benchmark_trials + (trial_std_dev * expected_max_z if trial_std_dev > 0 else 0)
        
        return self.compute_psr(sr_benchmark=sr_hurdle)

    def monte_carlo_permutation_test(self, n_simulations: int = 1000) -> dict:
        observed_total_return = (1 + self.returns).prod() - 1
        simulated_returns = []
        
        ret_array = self.returns.values
        for _ in range(n_simulations):
            shuffled = np.random.permutation(ret_array)
            sim_total = np.prod(1 + shuffled) - 1
            simulated_returns.append(sim_total)
            
        simulated_array = np.array(simulated_returns)
        p_value = np.sum(simulated_array >= observed_total_return) / n_simulations
        
        return {
            "observed_return": float(observed_total_return),
            "monte_carlo_median": float(np.median(simulated_array)),
            "p_value": float(p_value),
            "is_path_significant": p_value < 0.05
        }

    def in_out_sample_stability(self, split_ratio: float = 0.7) -> dict:
        split_idx = int(self.T * split_ratio)
        is_returns = self.returns.iloc[:split_idx]
        oos_returns = self.returns.iloc[split_idx:]
        
        def get_metrics(r: pd.Series):
            if len(r) < 2:
                return 0.0, 0.0
            ann_ret = r.mean() * 252
            ann_vol = r.std() * np.sqrt(252)
            sharpe = (ann_ret / ann_vol) if ann_vol > 0 else 0.0
            return float(ann_ret), float(sharpe)
            
        is_ret, is_sharpe = get_metrics(is_returns)
        oos_ret, oos_sharpe = get_metrics(oos_returns)
        degradation_ratio = (oos_sharpe / is_sharpe) if is_sharpe != 0 else 0.0
        
        return {
            "in_sample_sharpe": is_sharpe,
            "out_of_sample_sharpe": oos_sharpe,
            "degradation_ratio": degradation_ratio,
            "is_stable": degradation_ratio >= 0.5
        }

    def regime_consistency_test(self, market_benchmark_returns: pd.Series) -> dict:
        aligned = pd.concat([self.returns, market_benchmark_returns], axis=1).dropna()
        aligned.columns = ['strategy', 'market']
        
        bull_regime = aligned[aligned['market'] >= 0]['strategy']
        bear_regime = aligned[aligned['market'] < 0]['strategy']
        
        bull_ann = float(bull_regime.mean() * 252) if len(bull_regime) > 0 else 0.0
        bear_ann = float(bear_regime.mean() * 252) if len(bear_regime) > 0 else 0.0
        
        return {
            "bull_market_annualized_return": bull_ann,
            "bear_market_annualized_return": bear_ann,
            "survives_bear_regime": bear_ann > -0.10
        }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run institutional robustness tests on real market data.")
    parser.add_argument("--ticker", type=str, default="MSFT", help="Asset ticker symbol (e.g., MSFT, AAPL, TSLA)")
    parser.add_argument("--benchmark", type=str, default="SPY", help="Market benchmark ticker for regime testing")
    parser.add_argument("--period", type=str, default="2y", help="Historical data duration (e.g., 1y, 2y, 5y)")
    args = parser.parse_args()
    
    print(f"Fetching real historical data for {args.ticker} and benchmark {args.benchmark} (Period: {args.period})...")
    
    ticker_df = yf.download(args.ticker, period=args.period, progress=False)
    benchmark_df = yf.download(args.benchmark, period=args.period, progress=False)
    
    if ticker_df.empty:
        print(f"Error: Could not retrieve data for ticker '{args.ticker}'.")
        sys.exit(1)
        
    if isinstance(ticker_df.columns, pd.MultiIndex):
        ticker_df.columns = ticker_df.columns.get_level_values(0)
    if isinstance(benchmark_df.columns, pd.MultiIndex):
        benchmark_df.columns = benchmark_df.columns.get_level_values(0)
        
    strategy_returns = ticker_df['Close'].pct_change().dropna()
    benchmark_returns = benchmark_df['Close'].pct_change().dropna()
    
    checker = StrategyRobustnessChecker(strategy_returns)
    
    print("\n" + "="*50)
    print(f"--- Quantitative Robustness Report: {args.ticker.upper()} ---")
    print("="*50)
    
    psr = checker.compute_psr()
    print(f"Probabilistic Sharpe Ratio (PSR):       {psr:.3f} ({psr*100:.1f}% confidence edge)")
    
    dsr = checker.compute_dsr(num_trials=50)
    print(f"Deflated Sharpe Ratio (DSR - 50 trials):  {dsr:.3f}")
    
    mc = checker.monte_carlo_permutation_test(n_simulations=1000)
    print(f"Monte Carlo Permutation P-Value:        {mc['p_value']:.4f} (Path Significant: {mc['is_path_significant']})")
    
    stability = checker.in_out_sample_stability(split_ratio=0.7)
    print(f"In-Sample Sharpe (First 70%):           {stability['in_sample_sharpe']:.2f}")
    print(f"Out-of-Sample Sharpe (Last 30%):        {stability['out_of_sample_sharpe']:.2f}")
    print(f"OOS/IS Sharpe Degradation Ratio:        {stability['degradation_ratio']:.2f} (Stable: {stability['is_stable']})")
    
    regime = checker.regime_consistency_test(benchmark_returns)
    print(f"Bull Regime Annualized Return:          {regime['bull_market_annualized_return']*100:.2f}%")
    print(f"Bear Regime Annualized Return:          {regime['bear_market_annualized_return']*100:.2f}%")
    print(f"Survives Bear Regime Check:             {regime['survives_bear_regime']}")
    print("="*50)