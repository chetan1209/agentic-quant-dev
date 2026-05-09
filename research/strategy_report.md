# Trading Strategy Report

---

## Strategies

### 1. Mean-Reversion Rebound
**Priority:** Medium

| Field | Detail |
|---|---|
| **Hypothesis** | The negative autocorrelation in lagged returns suggests opportunities for mean-reversion trading, capturing gains from transient return dislocations. |
| **Entry Signal** | Enter long when the return over the past two 3-minute bars is negative and less than -0.05%. |
| **Exit Signal** | Close position when the price recovers to within 0.02% of the initial entry price, or after holding for 6 bars (18 minutes). |
| **Holding Period** | 6–8 bars (18–24 minutes) |
| **Position Sizing** | Increase position size by 10% for each additional 0.01% negativity in recent returns, capping at a 50% increase. |

**Key Risks:**
- Adverse selection if the market trend continues against expectations
- High slippage in fast-moving markets
- Crowding if many traders exploit similar patterns

**Supported by:** Lagged returns show negative correlation

---

### 2. Volatility-Adaptive Positioning
**Priority:** High

| Field | Detail |
|---|---|
| **Hypothesis** | Dynamic intraday changes in volatility imply the need for adaptable risk management to harness profits effectively in shifting volatility conditions. |
| **Entry Signal** | Enter long or short based on a momentum signal filtered through a volatility threshold — rising volatility over two 3-minute bars by more than 0.1%. |
| **Exit Signal** | Exit position when volatility starts to decrease or upon a reversal in momentum signal. |
| **Holding Period** | 8–12 bars (24–36 minutes) |
| **Position Sizing** | Adjust position size by ±20% relative to current volatility versus its historical average. |

**Key Risks:**
- Whipsaw in misjudged volatility conditions
- Capital bleed during prolonged sideways markets
- Execution delays due to high volatility

**Supported by:** Rolling volatility changes significantly

---

### 3. Volatility Intensity Avoidance
**Priority:** Medium

| Field | Detail |
|---|---|
| **Hypothesis** | High trade intensity bursts are associated with lower average returns, suggesting a risk-off approach during these periods. |
| **Entry Signal** | Avoid new entries during trade intensity spikes — identified by a sudden increase in trade count by 30% over the average. |
| **Exit Signal** | Re-evaluate the trading environment and enter positions post high-intensity phase. |
| **Holding Period** | N/A |
| **Position Sizing** | Maintain lower leverage during high-intensity periods to limit exposure to potential negative returns. |

**Key Risks:**
- Opportunity cost of avoiding potentially profitable trades
- Misidentification of trade intensity burst
- Liquidity risks during re-opens

**Supported by:** Trade intensity bursts are associated with lower average returns

---

### 4. Contrarian Trade Count Reversion
**Priority:** Low

| Field | Detail |
|---|---|
| **Hypothesis** | Slightly negative autocorrelation in trade count proposes short-term reversals in trading activity, suitable for mean-reversion. |
| **Entry Signal** | Engage in the opposite trade direction if a consistent increase or decrease in trade count is identified over three consecutive bars. |
| **Exit Signal** | Exit if the same trade count direction reestablishes, or after the expected holding period elapses. |
| **Holding Period** | 4–5 bars (12–15 minutes) |
| **Position Sizing** | Initiate smaller positions due to weak signal robustness — leverage each trade at 50% of usual size. |

**Key Risks:**
- Actionability is dependent on initial trade direction
- Weak patterns may lead to false entries
- Unanticipated market moves due to external catalysts

**Supported by:** Rolling autocorrelation of trade count is slightly negative

---

### 5. Defensive Model Enhancement
**Priority:** High

| Field | Detail |
|---|---|
| **Hypothesis** | Amid dynamic volatility, certain defensive postures during heightened market stress can protect against substantial losses. |
| **Entry Signal** | Position into low-risk assets or stay defensive when rolling volatility exceeds the 75th percentile of its trailing 20-bar range. |
| **Exit Signal** | Re-engage in regular trading when volatility regresses below the 50th percentile threshold. |
| **Holding Period** | 15–20 bars (45–60 minutes) |
| **Position Sizing** | Apply smaller sizes proportional to the market volatility index, enhancing capital conservation. |

**Key Risks:**
- Potential underperformance when markets calm quickly
- Missed profit-making opportunities
- Difficulty in timing volatility peaks precisely

**Supported by:** Rolling volatility changes significantly

---

## Rejected Ideas

| Idea | Reason for Rejection |
|---|---|
| Momentum Follow Through | Negligible returns following price shocks, offering weak predictive merit. |
| Trade Volume/Price Impact Strategy | Overly complex due to mixed volume-price correlations with low confidence. |
| High-Frequency Scalp | Logistically infeasible at bar-level trading resolution. |

---

## Researcher Notes

The strategies presented entail diverse approaches, emphasizing adaptability to volatility and risk management in varying market textures. Strategies were consciously distinguished to cover varied dimensions of the intraday landscape. The recommended strategies possess a focus on robustness, embedding volatility considerations and demonstrable evidence alignment. These constructs provide a balanced avenue to capitalize on nuanced intraday dynamics. Note, execution calibration could fine-tune outcome alignments further, ensuring alignment with cost and operational constraints.
