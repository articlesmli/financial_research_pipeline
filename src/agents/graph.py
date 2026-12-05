from typing import TypedDict, Annotated, List, Dict, Any
from langgraph.graph import StateGraph, END
import operator
import time
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm, skew, kurtosis
from langchain_ollama import ChatOllama

class AgentState(TypedDict):
    ticker: str
    debate_history: Annotated[List[Dict[str, str]], operator.add]
    debate_rounds: int
    risk_assessment: Any
    quantitative_metrics: Dict[str, Any]

llm = ChatOllama(model="llama3")

def extract_text(response) -> str:
    """Robust helper to extract plain text from LLM responses regardless of block structure."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text", ""))
            else:
                parts.append(str(block))
        return "\n".join(parts)
    return str(content)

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
        if std_ret == 0 or np.isnan(std_ret):
            return 0.0
            
        sr_observed = mean_ret / std_ret
        s = skew(self.returns)
        k = kurtosis(self.returns, fisher=True)
        
        numerator = (sr_observed - sr_benchmark) * np.sqrt(self.T - 1)
        
        # Guard against negative values or NaNs under the square root
        inner_val = 1.0 - s * sr_observed + ((k) / 4.0) * (sr_observed ** 2)
        if inner_val <= 0 or np.isnan(inner_val):
            return 0.0
            
        denominator = np.sqrt(inner_val)
        if denominator <= 0 or np.isnan(denominator):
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
            "p_value": float(p_value),
            "is_path_significant": p_value < 0.05
        }

    def in_out_sample_stability(self, split_ratio: float = 0.7) -> dict:
        split_idx = int(self.T * split_ratio)
        is_returns = self.returns.iloc[:split_idx]
        oos_returns = self.returns.iloc[split_idx:]
        
        def get_sharpe(r: pd.Series):
            if len(r) < 2:
                return 0.0
            ann_ret = r.mean() * 252
            ann_vol = r.std() * np.sqrt(252)
            return (ann_ret / ann_vol) if ann_vol > 0 else 0.0
            
        is_sharpe = get_sharpe(is_returns)
        oos_sharpe = get_sharpe(oos_returns)
        degradation_ratio = (oos_sharpe / is_sharpe) if is_sharpe != 0 else 0.0
        return {
            "in_sample_sharpe": float(is_sharpe),
            "out_of_sample_sharpe": float(oos_sharpe),
            "degradation_ratio": float(degradation_ratio)
        }

    def regime_consistency_test(self, market_benchmark_returns: pd.Series) -> dict:
        aligned = pd.concat([self.returns, market_benchmark_returns], axis=1).dropna()
        aligned.columns = ['strategy', 'market']
        bear_regime = aligned[aligned['market'] < 0]['strategy']
        bear_ann = float(bear_regime.mean() * 252) if len(bear_regime) > 0 else 0.0
        return {
            "bear_market_annualized_return": bear_ann,
            "survives_bear_regime": bear_ann > -0.10
        }

class RiskAssessmentObject:
    def __init__(self, approved: bool, stance: str, size: float, max_drawdown_limit: float = 0.20, rationale: str = "", metrics: dict = None):
        self.approved = approved
        self.stance = stance
        self.position_size_pct = size
        self.max_drawdown_limit = max_drawdown_limit
        self.rationale = rationale
        self.metrics = metrics or {}

def macro_node(state: AgentState):
    print("--- [ENTER] MACRO NODE ---")
    start = time.time()
    ticker = str(state.get("ticker", "AAPL")).strip().upper()
    prompt = f"Analyze macroeconomic conditions and rate outlook for {ticker}."
    try:
        response = llm.invoke(prompt)
    except Exception as e:
        print(f"--- [ERROR] MACRO NODE LLM FAIL: {e} ---")
        raise
    content = extract_text(response)
    print(f"--- [EXIT] MACRO NODE: {time.time() - start:.2f}s ---")
    return {"debate_history": [{"agent": "Macro Analyst", "content": content}]}

def bull_node(state: AgentState):
    print("--- [ENTER] BULL NODE ---")
    start = time.time()
    ticker = str(state.get("ticker", "AAPL")).strip().upper()
    history_str = "\n".join([f"{d['agent']}: {d['content']}" for d in state["debate_history"]])
    prompt = f"Given the macro context:\n{history_str}\n\nFormulate a strong bullish investment thesis for {ticker}."
    try:
        response = llm.invoke(prompt)
    except Exception as e:
        print(f"--- [ERROR] BULL NODE LLM FAIL: {e} ---")
        raise
    content = extract_text(response)
    print(f"--- [EXIT] BULL NODE: {time.time() - start:.2f}s ---")
    return {"debate_history": [{"agent": "Bullish Researcher", "content": content}]}

def bear_node(state: AgentState):
    print("--- [ENTER] BEAR NODE ---")
    start = time.time()
    ticker = str(state.get("ticker", "AAPL")).strip().upper()
    history_str = "\n".join([f"{d['agent']}: {d['content']}" for d in state["debate_history"]])
    prompt = f"Given the debate so far:\n{history_str}\n\nCritique the bull thesis and present downside risks for {ticker}."
    try:
        response = llm.invoke(prompt)
    except Exception as e:
        print(f"--- [ERROR] BEAR NODE LLM FAIL: {e} ---")
        raise
    content = extract_text(response)
    print(f"--- [EXIT] BEAR NODE: {time.time() - start:.2f}s ---")
    return {"debate_history": [{"agent": "Bearish Advocate", "content": content}]}

def risk_manager_node(state: AgentState):
    print("--- [ENTER] RISK MANAGER NODE ---")
    start = time.time()
    ticker = str(state.get("ticker", "AAPL")).strip().upper()
    rounds = state.get("debate_rounds", 0) + 1
    
    print(f"[Risk Manager] Fetching live historical market data for {ticker} & SPY benchmark...")
    ticker_df = yf.download(ticker, period="2y", progress=False)
    benchmark_df = yf.download("SPY", period="2y", progress=False)
    
    metrics = {}
    quant_violations = []
    
    if not ticker_df.empty:
        if isinstance(ticker_df.columns, pd.MultiIndex):
            ticker_df.columns = ticker_df.columns.get_level_values(0)
        if isinstance(benchmark_df.columns, pd.MultiIndex):
            benchmark_df.columns = benchmark_df.columns.get_level_values(0)
            
        strat_returns = ticker_df['Close'].pct_change().dropna()
        bench_returns = benchmark_df['Close'].pct_change().dropna()
        
        checker = StrategyRobustnessChecker(strat_returns)
        metrics = {
            "psr": checker.compute_psr(),
            "dsr": checker.compute_dsr(num_trials=50),
            "monte_carlo_p_value": checker.monte_carlo_permutation_test()['p_value'],
            **checker.in_out_sample_stability(),
            **checker.regime_consistency_test(bench_returns)
        }
        
        # Hard Quantitative Guardrails
        if metrics["psr"] < 0.60:
            quant_violations.append(f"Low PSR ({metrics['psr']:.2f} < 0.60)")
        if metrics["dsr"] < 0.30:
            quant_violations.append(f"High overfitting risk / DSR ({metrics['dsr']:.2f} < 0.30)")
        if not metrics["survives_bear_regime"]:
            quant_violations.append("Fails bear regime drawdown survival test")
    else:
        quant_violations.append("Failed to download historical market data.")

    # Get LLM qualitative summary
    history_str = "\n".join([f"{d['agent']}: {d['content']}" for d in state["debate_history"]])
    prompt = f"""Review this investment debate for {ticker} (Round {rounds}/2):
{history_str}

Quantitative validation violations found: {quant_violations}
Evaluate whether to approve or reject the trade based on qualitative debate and quantitative safety."""
    
    try:
        response = llm.invoke(prompt)
    except Exception as e:
        print(f"--- [ERROR] RISK MANAGER NODE LLM FAIL: {e} ---")
        raise
    
    content = extract_text(response)
    
    # Quantitative Guardrails Override: If quant checks fail, force REJECTED / NEUTRAL stance
    approved = len(quant_violations) == 0 and rounds >= 1
    stance = "LONG" if len(quant_violations) == 0 else "NEUTRAL"
    size = 100.0 if approved else 0.0
    
    rationale = content + f"\n\n[Quantitative Guardrail Audit]: Violations -> {quant_violations}"
    
    print(f"--- [EXIT] RISK MANAGER NODE: {time.time() - start:.2f}s (Approved: {approved}, Violations: {len(quant_violations)}) ---")
    return {
        "debate_rounds": rounds,
        "quantitative_metrics": metrics,
        "risk_assessment": RiskAssessmentObject(
            approved=approved, 
            stance=stance, 
            size=size, 
            rationale=rationale,
            metrics=metrics
        )
    }

def should_continue(state: AgentState):
    risk_assessment = state.get("risk_assessment")
    is_approved = getattr(risk_assessment, "approved", False) if risk_assessment else False
    if is_approved or state.get("debate_rounds", 0) >= 2:
        return "end"
    return "refine"

def build_financial_pipeline():
    workflow = StateGraph(AgentState)
    
    workflow.add_node("macro", macro_node)
    workflow.add_node("bull", bull_node)
    workflow.add_node("bear", bear_node)
    workflow.add_node("risk_manager", risk_manager_node)
    
    workflow.set_entry_point("macro")
    workflow.add_edge("macro", "bull")
    workflow.add_edge("bull", "bear")
    workflow.add_edge("bear", "risk_manager")
    
    workflow.add_conditional_edges(
        "risk_manager",
        should_continue,
        {
            "refine": "bull",
            "end": END
        }
    )
    
    return workflow.compile()