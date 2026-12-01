# Portfolio-Optimizer

Portfolio-Optimizer is a Python tool that constructs optimal long-only stock portfolios from historical market data. Give it a list of tickers and a goal, either **minimize risk for a target return** or **maximize return for a risk budget**, and it returns the best allocation.

Based on Markowitz's modern portfolio theory. The core statistics are implemented from scratch, and the optimization is solved with SciPy.

---

## Features

- Downloads adjusted daily closing prices with `yfinance`
- Estimates expected returns and the covariance matrix from historical data (implemented from scratch, no `np.cov`)
- Two optimization modes:
  - **Minimum variance** for a given minimum target return
  - **Maximum return** for a given maximum target variance
- Long-only, fully invested constraints (weights between 0 and 1, summing to 1)
- A backtesting script that optimizes on past data and compares expected vs. realized returns on a later period

## The Math

Let **w** be the vector of portfolio weights, **μ** the vector of annualized expected returns, and **Σ** the annualized covariance matrix.

**Minimum variance portfolio** (`target_return` mode)

```
minimize     wᵀ Σ w
subject to   μᵀ w ≥ r_target
             Σ wᵢ = 1
             0 ≤ wᵢ ≤ 1
```

**Maximum return portfolio** (`target_variance` mode)

```
maximize     μᵀ w
subject to   wᵀ Σ w ≤ σ²_target
             Σ wᵢ = 1
             0 ≤ wᵢ ≤ 1
```

**Expected returns** are estimated with a recency-weighted average of daily returns, where more recent days get higher weight:

```
μ̂ = ( Σ λⁱ · r(n−i) ) / ( Σ λⁱ ),    i = 0, 1, ..., n−1
```

Here λ is the decay factor (default 0.99) and i = 0 is the most recent observation. Daily estimates are annualized by multiplying by 252 trading days. Both optimization problems are solved with SciPy's SLSQP method.

## Project Structure

```
Portfolio-Optimizer/
├── main.py                    # Run the optimizer on live historical data
├── backtest.py                # Train/test backtest of the optimized weights
├── optimization_functions.py  # Min-variance and max-return solvers, results table
├── mean.py                    # Simple and weighted mean
├── variance.py                # Variance, covariance, covariance matrix, portfolio variance
├── requirements.txt
└── LICENSE
```

## Installation

```bash
git clone https://github.com/<your-username>/Portfolio-Optimizer.git
cd Portfolio-Optimizer
pip install -r requirements.txt
```

## Usage

### Optimize a portfolio

Edit the inputs at the top of `main.py`:

```python
target_return = 0.10                                # Minimum annual return (set None to skip)
target_variance = None                              # Maximum annual variance (set None to skip)
stocks = ["AAPL", "KO", "JPM", "JNJ", "XOM"]        # Tickers
time_period = "3y"                                  # History to download
optimization_period = 252                           # Trading days used to annualize
```

Then run:

```bash
python main.py
```

The output is a table of each stock's expected return and optimal weight, followed by the portfolio's expected return and variance.

If the solver cannot satisfy the constraints (for example, a target return higher than any stock's expected return), it prints a message asking you to try a different target.

### Backtest

`backtest.py` fits the optimizer on a training window and evaluates the resulting weights on a later test window:

```python
start_date = "2022-01-01"        # Training start
end_date = "2025-01-01"          # Training end
start_test_date = "2025-01-01"   # Test start
end_test_date = "2026-01-01"     # Test end
```

```bash
python backtest.py
```

It prints the expected return, the realized return, and the error between them.

## Limitations

- **Estimation error**: Mean-variance optimization is very sensitive to the expected return estimates, and historical returns are a noisy predictor of future ones.
- **Long-only, no costs**: There are no short positions, transaction costs, taxes, or rebalancing logic.
- **Single-period backtest**: The backtest is a single buy-and-hold test with no rolling re-optimization.

## Roadmap

- [ ] Efficient frontier plot   
- [ ] Sharpe ratio (maximum Sharpe / tangency portfolio) optimization
- [ ] Covariance shrinkage (Ledoit-Wolf)
- [ ] Rolling-window backtests with periodic rebalancing
- [ ] Risk-parity and CVaR-based objectives
- [ ] Streamlit front end

## License

Distributed under the terms of the license in the [LICENSE](LICENSE) file.