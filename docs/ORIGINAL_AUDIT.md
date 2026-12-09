# Starting implementation audit

Reviewed `attention-dynamics-v2.zip` before editing. Archive SHA-256: `f64bc3e8d993dfb64a8cd981f624a2bf3d328e0388e54b0d1fb0442fc8354a56`.

| Original evidence | Consequence | Revision |
|---|---|---|
| `model.py` sets ranking estimate to latent `match` plus Gaussian noise. The estimate stays fixed. The popularity term grows from clicks. | Personalization receives the response model's answer, while only its popularity term learns. | Train a smoothed user-topic and item ranker on observed interactions. Compare the penalty with the same learning rule. |
| All 120 creators are active at round one. The last 20 receive zero artificial initial clicks. | The original “new” group measures zero-history incumbents, with no entry experiment. | Bring 20 creators into the candidate pool at round 11. Measure cumulative entrant exposure directly. |
| `argpartition` selects five candidates and the response ignores their positions. | Slot one and slot five contribute the same exposure and opportunity to click. | Sort the slate, model rank-biased examination, and report both expected examination and resulting click inequality. |
| Current impressions mechanically lower exit risk, and click rate uses delivered impressions. | The exit result follows a behavioral assumption. A change in fill can alter the click-rate denominator independently of click volume. | Start without exit, add exit as a stress test, and use clicks per scheduled visit plus slate fill. |
| `analyze.py` compares paired terminal outcomes at one 2 percentage point margin. Each interval is pointwise. | The binary conclusion hinges on one tolerance and the many comparisons have no joint coverage. | Retain paired world-level inference, add simultaneous intervals and seven nested engagement tolerances. Include two observation horizons and a new seed block. |
| `report.py` plots unconditional mean positions with tooltips. Four tests check Gini, replay, ranges and zero exit. | Decision bounds, sensitivity and the empirical distinction are hard to inspect. | Build an interactive result explorer, add data-boundary and model-accounting tests, and verify controls in Chromium. |

The revised study retains paired simulation, a simple popularity benchmark, an exposure penalty and Gini as the principal concentration measure. The new engagement definition and exposure weights make the published numbers incomparable with the original CSV values.
