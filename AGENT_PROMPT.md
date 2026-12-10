# AI Agent Task: BTC/USDT Order-Flow Prediction Model

You are an AI agent with coding, data analysis, and machine learning expertise. Your task is to design and run a systematic feature-research program for a BTC/USDT trading model, then deliver a final model trained on the top 40 features, plus a report.

This is a research project. Every claim you make must be backed by an experiment on out-of-sample data. Guard against lookahead bias above all else: one leaked future value invalidates the entire program.

---

## Deliverables

1. **Code** (Python scripts or a package) that can:
   - Download / read historical trade data (with local caching so nothing is re-downloaded).
   - Compute candidate features with no lookahead.
   - Label samples with the triple-barrier method (barriers decided by you, see §3).
   - Train LightGBM classifiers with walk-forward validation.
   - Run the experiment catalog (§5) and record results.
   - Select the top 40 features and train the final model.
   - Output the final model (joblib) + feature list with definitions (JSON).
2. **Report** (Markdown) with:
   - Full experiment table: representation compared, metric, verdict (kept/discarded).
   - Top 40 features: definitions, parameters, importance scores.
   - Walk-forward performance: accuracy, precision/recall, ROC-AUC, and a PnL simulation (fees 0.1% per side, slippage 0.01%) with profit factor, Sharpe, max drawdown — always alongside the naive baseline for the same period.
   - Barrier optimization results: which barriers were tested, which won, why.
   - Instructions for live inference.
   - Honest limitations section.

---

## 1. Data Sources

**Primary: Binance**
- `https://data.binance.vision/` — daily `aggTrades` files for BTCUSDT (spot and/or USDⓈ-M futures, `futures/um/daily/aggTrades/`).
- Download **12–18 months**. Cache locally (Parquet preferred).
- Fields per trade: timestamp (ms), price, quantity, `is_buyer_maker`. Convert: `is_buyer_maker=True` → aggressive seller → `side = -1`; else aggressive buy → `side = +1`.

**Secondary: Bybit**
- `https://public.bybit.com/trading/` — daily CSV dumps per symbol (e.g., `BTCUSDT/YYYY-MM-DD.csv.gz`). Columns typically: timestamp, price, size, side (Buy/Sell). Convert Buy → +1, Sell → -1.
- Bybit integration is optional: if it is disproportionately costly, use Binance only and state so in the report.

**Preprocessing**
- All timestamps UTC, synchronized across sources.
- Aggregate to a 1-minute grid: OHLC, buy volume, sell volume, trade count, VWAP. Keep tick data available for features that need finer granularity, but minute-bar approximations of rolling features are acceptable — state which features are tick-accurate vs approximated.

---

## 2. Sample Points and Horizon

- One sample per minute.
- Prediction task: binary — "will a long from this point hit its take-profit barrier before its stop-loss or time limit?" (If you find a 3-class up/down/timeout labeling works better, you may adopt it, but justify it against the binary version in the report.)

---

## 3. Labeling — Triple-Barrier, Barriers Decided by You

The barrier parameters are **not fixed by this prompt**. You own them:

1. **Start with a reasonable random/sane default** (e.g., TP = 1.5×ATR(20), SL = 1.0×ATR(20), max hold = 5 minutes).
2. **Then optimize**: run a grid or Bayesian search over TP multiple (e.g., 0.75–3.0×ATR), SL multiple (0.5–2.0×ATR), and max hold (2–60 minutes). You may also test barrier widths in absolute bps instead of ATR multiples.
3. **Optimize on training folds only.** The barrier set is a hyperparameter: pick it via walk-forward validation, then evaluate the chosen set once on the untouched hold-out period.
4. Optimize for **fee-adjusted PnL of the simulated strategy**, not raw label accuracy — barriers that make labels easy to predict can still make a losing strategy.
5. Report the tested grid, the winner, and the sensitivity around it.

---

## 4. Candidate Features (start wide, ~150–200)

All features must use only past data. Categories:

**A. Order flow**
- Cumulative delta; rolling delta over 1m/5m/15m/30m/1h; normalized delta (buy−sell)/(buy+sell); delta z-score vs trailing 1h.
- Buy volume, sell volume separately; buy/sell ratio (simple, log); trade count; average trade size and its buy/sell imbalance.
- VWAP (rolling) and price deviation from it.
- Effort-vs-result (volume ÷ |price move|); high-volume-narrow-range absorption flags, continuous and event-distance encodings.

**B. Price / technical**
- Returns and log returns (1m/5m/15m/30m/1h); realized volatility (multiple windows); ATR.
- SMA/EMA (5,10,20,50,100,200) as price distances, not raw levels; MA cross states.
- RSI(14); MACD(12,26,9) line + histogram; Bollinger %b and bandwidth.
- Candlestick patterns (engulfing, hammer, shooting star, doji, etc.) as binary flags.

**C. Time**
- Hour, minute, day-of-week, weekend flag; session one-hots (Asia/London/NY).

**D. Derived**
- Rolling price-return/delta correlation; volume profile summaries (rolling 1h, distance to POC, volume above/below price); lagged values and first differences of strong features; a few interactions (e.g., delta × return).

Prune zero-variance and high-missingness features first.

---

## 5. Experiment Catalog — compare representations, keep the winner, move on

Each experiment = same LightGBM setup, same labels, same walk-forward splits; only the representation changes. Record every result, including negatives.

1. **CVD representation**: raw cumulative vs rolling-window (1m/5m/15m/1h) vs normalized (delta ÷ total volume) vs delta z-score/slope. Expect normalized or z-scored rolling delta to win — raw CVD drifts across regimes.
2. **Aggression ratio variants**: buy/sell ratio vs (buy−sell)/(buy+sell) vs log-ratio, each at 1m/5m/15m. Which window × formula carries signal.
3. **Absorption encodings**: event counts vs continuous effort-vs-result score vs distance-since-last-event. Compare all three.
4. **TPO / market structure**: (a) value-area high/low distance, (b) TPO-count imbalance above/below price, (c) volume-at-price histogram over last hour as raw features, (d) POC distance. Histogram-as-features vs summary statistics.
5. **Volume profile**: volume-at-price over 30m/2h/1d in 10/20/50 buckets, raw vs reduced (distance to HVN/LVN, volume above vs below price).
6. **Trade-size**: average trade size, large-trade (>p95 size) buy/sell imbalance, count of large trades, size distribution moments.
7. **Candlestick patterns**: all-pattern bag vs only the top few by univariate signal vs none (to test whether they add anything beyond OHLC-derived features).
8. **Time features**: with vs without (tests whether session/time effects are real).
9. **Window ablation**: for every kept rolling feature, test whether its window(s) can be reduced without loss (simpler model, fewer overfit degrees of freedom).

You may add experiments beyond this catalog if the data suggests them. You may stop an experiment line early if two rounds show clearly negative results — record it and move on.

---

## 6. Modeling

- **Model**: `lightgbm.LGBMClassifier`, objective binary, probability output. Sensible starting params: `n_estimators=1000, learning_rate=0.05, num_leaves=63, subsample=0.8, colsample_bytree=0.8`; early stopping on a chronological validation slice. One light randomized hyperparameter search on the first fold only is allowed.
- **Baseline** (always report alongside): majority class, and a simple rule strategy (e.g., RSI threshold or MA cross) with the same PnL simulation.
- **Validation**: walk-forward, contiguous blocks (e.g., train 4 months → test 1 month, rolling). Never shuffle. The most recent 1–2 months are a hold-out test set touched exactly once, at the end, with the final barrier set and final features.
- **Feature selection**: rank by LightGBM importance + permutation importance on validation folds; drop features with Pearson correlation > 0.9 (keep the more important of each pair); reduce to the top 40. Selection is done on training/validation data only — never on the hold-out.
- **Final model**: retrain on all pre-hold-out data with the 40 features and the optimized barriers. Save `.joblib` + `features.json` (name, definition, parameters, importance).
- **PnL simulation**: at each minute where predicted probability exceeds the chosen threshold (choose the threshold on validation folds), simulate the trade with the optimized barriers, fees 0.1% per side, slippage 0.01% per side. Report profit factor, Sharpe (annualized), max drawdown, trade count.

---

## 7. Rules

- **No lookahead, ever.** Every rolling/expanding computation must end at the current sample. Shift where needed. If you cannot prove a feature is causal, drop it.
- **Every accuracy number is reported next to that period's naive baseline.** A bull month makes "always long" look great; relative numbers only.
- **Negative results are results.** The report's experiment table must include discarded representations with their numbers.
- **State assumptions.** If Bybit is skipped, if features are approximated on minute bars, if data has gaps — say so explicitly.
- Process data in chunks if memory demands; Parquet throughout.

---

## 8. Success Criteria (falsification gate)

The project continues only if, on the untouched hold-out period, with the final model and optimized barriers:
- Directional accuracy (at the chosen probability threshold) beats the naive baseline by ≥ 4 percentage points, **and**
- The fee-and-slippage-adjusted simulated strategy is net profitable with a profit factor > 1.2.

If the gate fails, report that honestly — the finding that the edge does not exist on this data/horizon is a valid and valuable deliverable. Do not tune on the hold-out to force a pass.
