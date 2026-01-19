# Executive Summary: Trading Strategy Refinement

**Date**: January 13, 2026  
**Your System**: CNN Pattern Classifier for AAPL 1-min Bars  
**Current Stage**: Functional but needs calibration & risk-awareness  

---

## THE SITUATION

You have a working **two-layer signal pipeline**:

```
Historical OHLCV Bars
    ↓
[IndicatorCalculator] → 32 technical indicators
    ↓
[DataProcessor] → normalize + create 60-bar sequences
    ↓
[CNN Model] → predict bullish/bearish probability
    ↓
[SignalGenerator] → apply RSI/SMA filters → BUY/SELL/HOLD
    ↓
[BacktestEngine] → execute trades + compute P&L
```

**What Works** ✅:
- Clean architecture, well-separated concerns
- Feature engineering is comprehensive (32 indicators)
- Model training pipeline exists
- Backtest engine computes key metrics

**What Needs Improvement** ⚠️:
- **Labels are crude**: Single 0.5% threshold is noisy; can't distinguish +0.6% from +5%
- **Thresholds guessed**: Signal thresholds (0.60) not validated; may be unrealistic
- **No volatility awareness**: Trades same way in calm vs chaotic markets
- **Limited diagnostics**: Can't tell which thresholds work best

---

## THE THREE REFINEMENT AXES

### 1. **LABELING** (What the model tries to predict)

**Problem**: Binary classification near 0.5% is noisy; creates false edges.

**Solution**: **Asymmetric 3-class thresholds**
- BULLISH: return > +0.7%  ✓ Clear upside
- BEARISH: return < −0.7%  ✓ Clear downside
- NEUTRAL: −0.7% to +0.7%  ✓ Skip ambiguous noise

**Effect**: Model focuses on strong signals, not borderline cases.  
**Implementation**: Change `DataProcessor.create_labels()` + CNN output layer → 3 classes.

---

### 2. **SIGNAL RULES** (How CNN output triggers trades)

**Problem**: Fixed thresholds (0.60) may not match actual model output distribution; ignores market regime.

**Solutions**:
- **Option A**: Dynamic thresholds from backtest sweep [0.55, 0.60, 0.65, 0.70, 0.75] → pick threshold that maximizes Sharpe
- **Option B**: Volatility-aware filtering (skip trades in extremes: <20th or >80th percentile)
- **Option C**: Confidence-based position sizing (strong signal → 2% risk, weak signal → 0.5% risk)
- **Option D**: Trade cooldown (5 bars after close = no new trades; reduces overtrading)

**Effect**: Smarter risk management + data-driven thresholds.

---

### 3. **CALIBRATION** (Validation that thresholds make sense)

**Problem**: No visibility into whether model output probabilities match actual outcomes.

**Solution**: **Binned calibration analysis**
- Bucket predictions by confidence (0.50, 0.55, 0.60, 0.65, 0.70, 0.75+)
- For each bucket: measure actual return, win rate, label distribution
- If high-confidence buckets have better returns → model has signal; pick threshold there
- If all buckets identical → model not predictive; retrain

**Effect**: Know exactly which thresholds are safe to use.

---

## RECOMMENDED ROADMAP

### **PHASE 1: THIS WEEK** (Labeling + Calibration)
✅ **Goal**: Tighter label definition + diagnostics  
✅ **Impact**: Fewer false signals, visibility into model quality  
✅ **Time**: ~4 hours implementation

**Tasks**:
1. Refactor `DataProcessor.create_labels()` → 3-class (±0.7%)
2. Update CNN output layer → Dense(3, softmax)
3. Update `ModelPredictor.predict()` → return neutral_prob
4. Update `SignalGenerator.generate_signal()` → handle 3-class
5. Create `calibrate_predictions.py` script
6. Run backtest + generate calibration report
7. Compare before/after metrics

**Expected Result**: Clear view of which confidence levels are profitable.

---

### **PHASE 2: WEEKS 2–3** (Risk-Aware Rules)
✅ **Goal**: Data-driven thresholds + volatility filtering  
✅ **Impact**: Better risk-adjusted returns  
✅ **Time**: ~6–8 hours

**Tasks**:
1. Implement threshold sweep [0.55–0.75]
2. Add volatility regime check (skip extremes)
3. Add 5-bar trade cooldown
4. Add confidence-based position sizing
5. Enhanced backtest output

**Expected Result**: Sharpe ratio improvement of 10–30% (if model has true edge).

---

### **PHASE 3: WEEKS 4+** (Production Hardening)
✅ **Goal**: Multi-horizon robustness + market regimes  
✅ **Impact**: More robust live trading  
✅ **Time**: 10–15 hours

**Tasks**:
1. Train separate 5-bar & 10-bar models (trade on agreement)
2. Implement ADX-based trend detection
3. Regime-specific position sizing
4. Paper trading validation (1 week)
5. Live trading with limits

---

## QUICK NUMBERS

| Metric | Current | After Phase 1 | After Phase 2 | After Phase 3 |
|--------|---------|---------------|---------------|---------------|
| Label quality | ⚠️ Crude binary | ✅ 3-class, clearer | ✅ Same | ✅ Same |
| Threshold calibration | ❌ Guessed (0.60) | ⚠️ Visible | ✅ Optimized | ✅ Optimized |
| Volatility filtering | ❌ None | ❌ None | ✅ Yes | ✅ Yes |
| Position sizing | ❌ Fixed 2% | ❌ Fixed 2% | ✅ Dynamic | ✅ Dynamic |
| Model robustness | ⚠️ Single horizon | ⚠️ Single horizon | ⚠️ Single horizon | ✅ Multi-horizon |
| Production ready | ❌ No | ⚠️ Maybe | ✅ Yes | ✅✅ Yes |

---

## KEY DECISION POINTS

**Before starting Phase 1, answer**:

1. **Current performance baseline?**
   - Total return (% on backtest)
   - Sharpe ratio
   - Win rate
   - Max drawdown
   - *Why*: Need to measure if Phase 1 improves things

2. **Data leakage risk?**
   - Are you training on ALL historical data then backtesting on same data?
   - Or is there a train/test split?
   - *Why*: Curve-fit risk if no holdout set

3. **Target Sharpe ratio for live?**
   - 1.5? 2.0? 3.0?
   - *Why*: Determines if refinements are "good enough"

4. **Desired trade frequency?**
   - Trade every signal (many trades/day)?
   - Or only strongest signals (fewer, larger moves)?
   - *Why*: Affects position sizing & risk management

5. **Budget for research?**
   - Can you paper trade for 1–2 weeks before live?
   - Or need to go live immediately?
   - *Why*: Determines validation rigor

---

## FILES PROVIDED

✅ **`model_signals_refinement.md`**
- 12,000+ word comprehensive guide
- All 3 axes explained with code examples
- 7-part documentation template
- Reference architecture

✅ **`phase1_code_changes.md`**
- Concrete code snippets (copy-paste ready)
- 7 specific file changes
- Testing checklist
- Expected outcomes

---

## NEXT IMMEDIATE STEPS

1. **Review** both markdown files (15 min read)
2. **Copy-paste** Phase 1 code snippets into your project (1 hr)
3. **Retrain** model with new 3-class labels (depends on data size; ~5–30 min training)
4. **Run backtest** with calibration script (5–10 min)
5. **Compare metrics**: Old vs New (5 min)
6. **Report back**: Share before/after Sharpe ratios + win rates

---

## SUCCESS CRITERIA FOR PHASE 1

✅ Backtest runs without errors  
✅ Calibration report generated  
✅ At least one confidence bin shows >55% win rate  
✅ High-confidence predictions outperform low-confidence  
✅ Sharpe ratio stays same or improves  

If any ❌, **root cause analysis needed before Phase 2**.

---

## QUESTIONS TO CLARIFY

- **Model training**: Do you have `scripts/train_model.py` I should reference?
- **Data availability**: Do you have out-of-sample test data or is everything in training?
- **Live access**: When ready for Phase 3, will you be trading live or paper only?
- **Compute constraints**: Any limits on backtest speed (GPU available)?
- **Risk tolerance**: Maximum acceptable drawdown in backtest?

---

## FINAL THOUGHTS

Your architecture is **solid**. The refinements are about **tightening execution**:

1. **Better labels** = model learns clearer patterns
2. **Better rules** = thresholds match market reality
3. **Better calibration** = confidence signals actual edge

This is standard practice in quantitative trading. Not sexy, but it works.

**Estimated total time for Phase 1–2**: ~15 hours of focused work = **professional-grade signal generation**.

Ready? Let's refine this. 🚀

---

**Created**: January 13, 2026  
**Status**: Ready for implementation  
**Next Review**: After Phase 1 backtest results