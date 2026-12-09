---
title: "Attention Dynamics"
subtitle: "Exposure-aware ranking in simulated creator markets and a MovieLens backtest"
author: "Divit Sharma"
---

## Abstract

A recommendation policy can make creator exposure more even by subtracting a penalty from the scores of frequently shown creators. The harder question is how much engagement that redistribution costs once the ranker learns from its own recommendations. In 64 paired reference markets, a moderate penalty lowered exposure Gini by 0.063 (simultaneous 95% CI −0.066 to −0.060) against a learned baseline. The change in engagement was −0.35 clicks per 100 visits (CI −0.87 to +0.17), within a tolerance of one click per 100 visits. An independent seed block reached the same decision. The same penalty lost about 4.5 clicks per 100 visits when popularity itself increased the probability of a click. Across four temporal MovieLens windows, the penalty reduced the concentration of assigned movie exposure and lowered held-out NDCG@10. These results delimit when the intervention works under specified assumptions and show why a static relevance check and a dynamic engagement experiment answer different questions.

## Why exposure and feedback need separate measures

Chaney, Stewart and Engelhardt [1] demonstrated in simulation that training on interactions shaped by earlier recommendations can homogenize consumption and harm utility. Their outcome is distinct from concentration across creators, but the feedback mechanism motivates letting each policy produce its own training history here. Abdollahpouri, Burke and Mobasher [2] show how a tunable ranking adjustment can shift attention toward long-tail items, motivating a sweep of penalty strengths. Our penalty tracks exposure allocated by the policy itself. The survey by Klimashevskaia et al. [3] shows that claims about the practical benefit of long-tail recommendations rely heavily on computational tests and assumptions about value to users.

Singh and Joachims [4] formalize position-dependent exposure and distinguish allocation objectives that can depend on relevance or merit. We use Gini as a concentration measure, with equal exposure as its mathematical reference point. It does not establish a fair distribution or say how much exposure an individual creator deserves. Schnabel et al. [5] explain why self-selected ratings lead to biased evaluation and why propensities matter. MovieLens 100K supplies ratings and timestamps but no logged impressions or propensities, so the backtest measures recovery of observed positives. Following Ji et al. [6], it enforces a global time cutoff and excludes future-only movies.

## Simulation and inference

Each world starts with 240 users and 80 active creators. Twenty more creators enter at the start of round 11. Creators each feature one of eight observable topics. Users make one visit in every round and can click several of five recommendations. Independently drawn examination indicators depend on rank. Conditional on examination, the click log-odds are −1.65 plus latent user taste for the topic and latent creator quality. The reference standard deviations are 1.1 and 0.65, respectively. Eight common random warm-up rounds train the ranker before evaluation. During evaluation, 6% of slates are random in every policy. Untuned constants and sensitivities are recorded in the code and in the repository's methods notes.

The learned score adds smoothed item and user-topic click-rate deviations to a global mean. The learner receives only topic labels and simulated examination and click events. Every policy updates from its own observed interactions after each round, except in the frozen-learner sensitivity. The adjusted score subtracts λ log(1 + creator exposure / max(1, catalog-mean exposure)), using cumulative position-weighted exposure from the preceding rounds. The comparison uses the same learner with λ = 0. Popularity based on observed cumulative clicks is a descriptive benchmark.

Engagement is clicks per scheduled visit. Exposure Gini covers the full roster, including creators before entry and after exit. Both outcomes are cumulative. Paired comparisons share the market, exploration and response shocks by seed. One world is the unit of inference. Two-sided paired *t* intervals use Bonferroni adjustment across six penalties and both outcomes for each 40-round reference block. All other scenario–horizon decisions share a separate adjusted family. A setting qualifies when the lower engagement bound clears the allowed loss and the upper exposure-Gini bound is below zero. A single interval per outcome supports all nested tolerances. The CIs describe seed variability within the simulator and do not quantify uncertainty about its assumptions. The new seed block was added after examining the initial runs and uses the same unchanged reference configuration.

## What changes the trade-off?

![Figure 1. Paired mean changes and simultaneous 95% intervals. The dashed line marks a loss of one click per 100 visits. A shows the six tested penalties and the learned baseline at the origin. B holds λ at 0.06.](tradeoff.png)

| Maximum loss, clicks per 100 visits | Largest qualifying λ at 20 rounds | At 40 rounds | 40-round seed replication |
|---:|---:|---:|---:|
| 0 | — | 0.015 | 0.030 |
| 0.5 | 0.030 | 0.030 | 0.030 |
| 1 | 0.030 | 0.060 | 0.060 |
| 2 | 0.060 | 0.060 | 0.060 |
| 3 | 0.060 | 0.060 | 0.060 |
| 5 | 0.060 | 0.120 | 0.120 |
| 10 | 0.120 | 0.120 | 0.120 |

The unpenalized reference averaged 187.82 clicks per 100 visits and 0.758 exposure Gini. At λ = 0.06, entrant exposure rose from 18.2% to 22.6% and click Gini fell by 0.053. The fresh-seed engagement estimate was −0.17 clicks per 100 visits (CI −0.82 to +0.48). A claim of a small engagement gain depends on penalty and seed block, and even the moderate penalty missed the one-click cutoff at 20 rounds. The wider sensitivity-family intervals also make this shorter-horizon decision more conservative.

When users respond to social proof, λ = 0.06 loses 4.50 clicks per 100 visits (CI −5.66 to −3.34). With stronger smoothing, the same penalty gains 3.99 clicks per 100 visits, against a weaker unpenalized baseline in that scenario. This sensitivity makes it difficult to attribute a gain specifically to improved discovery. Under the modeled exit hazard, λ = 0.12 raises mean retained creators from 25.8% to 29.9% at round 40. The model mechanically links exposure to exit, so those rates should not be treated as forecasts. At that same penalty, the reference tenth percentile of user clicks per visit drops by 5.32 clicks per 100 visits, versus 3.14 on average. An average tolerance provides no guarantee for users who experience low engagement.

## MovieLens backtest

We use the GroupLens MovieLens 100K data [7]. Four nonoverlapping test windows cover successive deciles of the global rating timeline after the first 60%, with a growing training prefix. A 24-factor truncated SVD learns from training ratings of at least four stars, represented as positive interactions in a sparse matrix. Each eligible test user gets one ranking of previously unrated, train-known movies. Eligibility requires a training history and at least one eligible held-out positive. Ratings of at least four stars in the test window define positives for NDCG@10 and recall@10. Exposure discounts use 1/log₂(rank + 1). Reranking penalizes exposure allocated to earlier users in the same window; no test labels update the factor model. The user cohort is selected using held-out ratings, and the primary ordering is by first eligible positive timestamp. Three alternate seeded exposure-allocation orders check this design choice.

| Window | Eligible users | SVD NDCG@10 | Δ NDCG@10 at λ = 0.06 | Δ exposure Gini |
|---:|---:|---:|---:|---:|
| 1 | 84 | 0.097 | −0.0065 | −0.0231 |
| 2 | 75 | 0.134 | −0.0042 | −0.0186 |
| 3 | 69 | 0.111 | −0.0058 | −0.0126 |
| 4 | 73 | 0.227 | −0.0057 | −0.0201 |

The 69–84 users per window account for only 14–27% of recorded positive events in those windows after filtering. Popularity beats unpenalized SVD on NDCG@10 in two of four windows. Across alternate ordering sequences, λ = 0.06 changes NDCG@10 by −0.0129 to +0.0046. These are descriptive results on a selected, sparse cohort. Movie Gini measures exposure assigned by a hypothetical ranking, without creator identities or an observed response to that ranking. The two experiments use different score scales and position weights. A numerical λ or engagement tolerance should not be carried from one evaluation into the other.

## Conclusion

A modest exposure penalty can spread simulated attention at low mean engagement cost, and that finding replicates across synthetic seeds. The acceptable penalty can shrink sharply when users value popularity or the learner has little history. The MovieLens backtest shows a corresponding redistribution of ranked exposure and some loss of observed ranking relevance. A stronger next test would use logged randomized impressions and observable provider identities to estimate the ranking and engagement effects of reallocating exposure. Until then, the project supports a conditional trade-off, with the behavioral assumptions as prominent as the point estimates.

## References

1. Chaney, A. J. B., Stewart, B. M., & Engelhardt, B. E. (2018). How algorithmic confounding in recommendation systems increases homogeneity and decreases utility. *RecSys*, 224–232. [Publisher DOI](https://doi.org/10.1145/3240323.3240370)
2. Abdollahpouri, H., Burke, R., & Mobasher, B. (2017). Controlling popularity bias in learning-to-rank recommendation. *RecSys*, 42–46. [Publisher DOI](https://doi.org/10.1145/3109859.3109912)
3. Klimashevskaia, A., Jannach, D., Elahi, M., & Trattner, C. (2024). A survey on popularity bias in recommender systems. *User Modeling and User-Adapted Interaction, 34*, 1777–1834. [Publisher DOI](https://doi.org/10.1007/s11257-024-09406-0)
4. Singh, A., & Joachims, T. (2018). Fairness of exposure in rankings. *KDD*, 2219–2228. [Author manuscript](https://arxiv.org/abs/1802.07281)
5. Schnabel, T., Swaminathan, A., Singh, A., Chandak, N., & Joachims, T. (2016). Recommendations as treatments. *Proceedings of Machine Learning Research, 48*, 1670–1679. [Proceedings](https://proceedings.mlr.press/v48/schnabel16.html)
6. Ji, Y., Sun, A., Zhang, J., & Li, C. (2023). A critical study on data leakage in recommender system offline evaluation. *ACM Transactions on Information Systems, 41*(3). [Author manuscript](https://arxiv.org/abs/2010.11060)
7. Harper, F. M., & Konstan, J. A. (2015). The MovieLens datasets: History and context. *ACM Transactions on Interactive Intelligent Systems, 5*(4), Article 19. [Publisher DOI](https://doi.org/10.1145/2827872) · [MovieLens 100K release](https://grouplens.org/datasets/movielens/100k/)

See the repository for the original implementation audit and methodological review.
