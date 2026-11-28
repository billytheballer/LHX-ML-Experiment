# Can Machine Learning Predict L3Harris (LHX)?

A follow-up experiment to my Young Investors Society stock pitch on **L3Harris Technologies (NYSE: LHX)**. The pitch rated LHX a BUY with a $393.66 target, based on a DCF and a comparable-company analysis.

**Question:** could a machine-learning model, using only price and market data, predict LHX's direction over the next week?

**Answer: no.** Tested properly, every model did worse than simply guessing "up" every week.

![Leaky vs honest testing](figures/02_leaky_vs_honest.png)

## What I did
1. **Data:** daily prices from 2012 to 2026 for LHX, the peers from my comps table (LMT, NOC, RTX, GD), the defense ETF (ITA), the S&P 500, VIX, the 10-year Treasury yield and oil.
2. **Features:** 18 inputs covering momentum, volatility, RSI, moving averages, LHX's strength relative to peers and the sector, and macro changes. Every feature uses only information available at that day's close.
3. **Target:** is LHX higher 5 trading days from now?
4. **Models:** Logistic Regression, Random Forest and Gradient Boosting (scikit-learn).
5. **Testing:** first with a random train/test split (the common mistake), then with **walk-forward validation**: the models were retrained each year using only past data, with a 5-day purge gap, and tested on 2016–2026.
6. **Checks:** baselines, a binomial significance test on non-overlapping weeks, a backtest with 0.10% trading costs, a 1-month horizon, and the stability of feature importance.

## Results

| Test | Random Forest | Gradient Boosting | Logistic Reg. | "Always up" baseline |
|---|---|---|---|---|
| Random split, accuracy (leaky) | 63.1% | 62.9% | 52.8% | 54.5% |
| **Walk-forward accuracy (honest)** | **53.5%** | **53.0%** | **51.4%** | **55.7%** |
| Walk-forward AUC (0.5 = coin flip) | 0.51 | 0.51 | 0.47 | – |
| Training accuracy (overfitting check) | 84% | 87% | 59% | – |
| p-value vs. "always up" | 0.84 | 0.91 | 0.98 | – |

| Backtest 2016–2026 (after costs) | CAGR | Sharpe | Max drawdown |
|---|---|---|---|
| Buy & hold LHX | **13.4%** | **0.64** | -36.6% |
| Random Forest timing | 8.7% | 0.49 | -30.8% |
| Gradient Boosting timing | 8.2% | 0.49 | -35.4% |
| Logistic Regression timing | 6.5% | 0.39 | -40.2% |

**Robustness checks:**
- Predicting 1 month ahead instead of 1 week didn't help: accuracy was 51.6–54.7%, against a 58.4% "always up" rate.
- No model beat the baseline in more than 5 of the 11 test years.

![Backtest](figures/04_backtest.png)

## Takeaways
1. **Price-based ML didn't predict LHX.** Charts and market indicators don't capture what drives a defense contractor's value: contract awards, backlog, defense budgets and cash flow.
2. **Validation matters more than the model.** Fixing one kind of data leakage turned a "63% accurate" model into one that was worse than guessing.
3. **It supports the fundamental approach in the original pitch.** Valuing the business through a DCF, peer multiples and analysis of defense budgets is a sounder basis for a BUY call than price-pattern ML.

**Next experiment:** add fundamental data, such as earnings-estimate revisions and contract-award news, to test the drivers the pitch is actually built on.

## Run it yourself
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/get_data.py        # optional: refresh data/prices.csv (results will change slightly)
jupyter notebook LHX_ML_Experiment.ipynb
```

| File | Contents |
|---|---|
| `LHX_ML_Experiment.ipynb` | The full experiment, with explanations and charts |
| `src/experiment.py` | Features, models, walk-forward validation, backtest |
| `src/get_data.py` | Data download from Yahoo Finance |
| `data/prices.csv` | Fixed data snapshot (through Nov 4, 2026) so results are reproducible |
| `figures/` | Charts exported by the notebook |

*Educational project, not investment advice.*
