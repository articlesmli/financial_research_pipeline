import pytest
import pandas as pd
from unittest.mock import patch, MagicMock
from src.utils.portfolio_optimizer import optimize_multi_asset_portfolio
from src.agents.graph import build_financial_pipeline


@patch("src.utils.portfolio_optimizer.yf.download")
def test_portfolio_optimizer(mock_yf_download):
    # Provide synthetic price data to avoid network calls and database locks
    dates = pd.date_range(start="2026-01-01", periods=30, freq='B')
    mock_df = pd.DataFrame({
        "AAPL": [100 + i for i in range(30)],
        "MSFT": [200 + i * 0.5 for i in range(30)]
    }, index=dates)
    
    # yfinance returns a DataFrame with 'Close' column level when multiple tickers are passed
    mock_yf_download.return_value = pd.DataFrame({
        ("Close", "AAPL"): mock_df["AAPL"],
        ("Close", "MSFT"): mock_df["MSFT"]
    }, index=dates)
    
    result = optimize_multi_asset_portfolio(["AAPL", "MSFT"], period="1mo")
    assert isinstance(result, dict)
    assert "optimal_weights" in result
    
    total_weight = sum(result["optimal_weights"].values())
    assert abs(total_weight - 1.0) < 1e-3


@patch("src.agents.graph.yf.download")
@patch("src.agents.graph.llm")
def test_pipeline_integration(mock_llm, mock_yf_download):
    # 1. Mock LLM response
    mock_response = MagicMock()
    mock_response.content = "Simulated pipeline integration output."
    mock_llm.invoke.return_value = mock_response
    
    # 2. Mock yfinance price data for the Risk Manager node (handling ticker and benchmark calls)
    dates = pd.date_range(start="2026-01-01", periods=50, freq='B')
    mock_ticker_df = pd.DataFrame({"Close": [150 + (i * 0.5) for i in range(50)]}, index=dates)
    mock_bench_df = pd.DataFrame({"Close": [100 + (i * 0.3) for i in range(50)]}, index=dates)
    mock_yf_download.side_effect = [mock_ticker_df, mock_bench_df, mock_ticker_df, mock_bench_df]
    
    # 3. Invoke pipeline
    app = build_financial_pipeline()
    initial_state = {
        "ticker": "AAPL",
        "debate_history": [],
        "debate_rounds": 0,
        "risk_assessment": None,
        "quantitative_metrics": {}
    }
    final_state = app.invoke(initial_state)
    
    # 4. Assertions
    assert final_state["ticker"] == "AAPL"
    assert "debate_history" in final_state
    assert final_state["risk_assessment"] is not None
    assert "quantitative_metrics" in final_state
    assert isinstance(final_state["quantitative_metrics"], dict)


@patch("src.agents.graph.yf.download")
@patch("src.agents.graph.llm")
def test_pipeline_quantitative_guardrail_override(mock_llm, mock_yf_download):
    # Test that poor historical returns trigger guardrail violations and force rejection/neutral stance
    mock_response = MagicMock()
    mock_response.content = "Bullish LLM thesis despite poor data."
    mock_llm.invoke.return_value = mock_response
    
    # Provide sharply declining price data for the asset, and a benchmark that includes down periods
    dates = pd.date_range(start="2026-01-01", periods=50, freq='B')
    mock_risky_df = pd.DataFrame({"Close": [200 - (i * 3.0) for i in range(50)]}, index=dates)
    bench_prices = [100 + i if i < 25 else 125 - (i - 25) * 1.5 for i in range(50)]
    mock_bench_df = pd.DataFrame({"Close": bench_prices}, index=dates)
    
    # Provide enough return values for both rounds if refinement loop triggers
    mock_yf_download.side_effect = [
        mock_risky_df, mock_bench_df, 
        mock_risky_df, mock_bench_df
    ]
    
    app = build_financial_pipeline()
    initial_state = {
        "ticker": "RISKY",
        "debate_history": [],
        "debate_rounds": 0,
        "risk_assessment": None,
        "quantitative_metrics": {}
    }
    final_state = app.invoke(initial_state)
    
    risk_obj = final_state.get("risk_assessment")
    assert risk_obj is not None
    assert risk_obj.approved is False
    assert risk_obj.stance == "NEUTRAL"
    assert risk_obj.position_size_pct == 0.0
    assert "Quantitative Guardrail Audit" in risk_obj.rationale