"""Simulated creator markets. User tastes and creator quality belong to the response model."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.special import expit


@dataclass(frozen=True)
class Market:
    users: int = 240
    creators: int = 100
    topics: int = 8
    entrants: int = 20
    launch: int = 10
    periods: int = 40
    slate: int = 5
    warmup: int = 8
    exploration: float = .06
    examination: tuple = (1., .8, .65, .5, .4)
    quality_sd: float = .65
    taste_sd: float = 1.1
    social_proof: float = 0.
    base_exit: float = 0.
    update: bool = True
    shortlist: int = 0
    prior_item: float = 35.
    prior_topic: float = 12.
    fatigue: float = 0.


BASE = Market()
SCENARIOS = {
    "reference": BASE,
    "flat positions": replace(BASE, examination=(1.,)*5),
    "steep positions": replace(BASE, examination=(1., .6, .36, .22, .13)),
    "social proof": replace(BASE, social_proof=.45),
    "heterogeneous quality": replace(BASE, quality_sd=1.35),
    "stronger tastes": replace(BASE, taste_sd=1.8),
    "exposure-linked exit": replace(BASE, base_exit=.06),
    "no exploration": replace(BASE, exploration=0.),
    "more exploration": replace(BASE, exploration=.20),
    "thin warm-up": replace(BASE, warmup=2),
    "frozen learner": replace(BASE, update=False),
    "top-20 retrieval": replace(BASE, shortlist=20),
    "strong shrinkage": replace(BASE, prior_item=100., prior_topic=35.),
    "repeat fatigue": replace(BASE, fatigue=.20),
    "joint stress": replace(BASE, quality_sd=1.35, social_proof=.45, base_exit=.06, shortlist=20),
}
PENALTIES = (.015, .03, .06, .12, .24, .48)


def gini(values):
    values = np.sort(np.asarray(values, dtype=float))
    total = values.sum()
    if not total:
        return 0.
    ranks = np.arange(1, len(values) + 1)
    return float((2 * np.dot(ranks, values) / total - len(values) - 1) / len(values))


def top_k(scores, k):
    """Return ordered positions. The caller supplies tie-breaking noise."""
    candidates = np.argpartition(scores, -k, axis=1)[:, -k:]
    candidate_scores = np.take_along_axis(scores, candidates, axis=1)
    return np.take_along_axis(candidates, np.argsort(-candidate_scores, axis=1), axis=1)


class Learner:
    """Smoothed additive item and user-topic deviations from the global click rate."""

    def __init__(self, users, creators, topics, item_topic, prior_item=35., prior_topic=12.):
        self.item_topic = item_topic
        self.prior_item = prior_item
        self.prior_topic = prior_topic
        self.item_views = np.zeros(creators)
        self.item_clicks = np.zeros(creators)
        self.topic_views = np.zeros((users, topics))
        self.topic_clicks = np.zeros((users, topics))

    def score(self):
        mean = (self.item_clicks.sum() + 2) / (self.item_views.sum() + 10)
        item = (self.item_clicks + self.prior_item * mean) / (self.item_views + self.prior_item)
        topic = (self.topic_clicks + self.prior_topic * mean) / (self.topic_views + self.prior_topic)
        return np.clip(item + topic[:, self.item_topic] - mean, .001, .999)

    def observe(self, slate, examined, clicked):
        np.add.at(self.item_views, slate, examined)
        np.add.at(self.item_clicks, slate, clicked)
        users = np.arange(len(slate))[:, None]
        topics = self.item_topic[slate]
        np.add.at(self.topic_views, (users, topics), examined)
        np.add.at(self.topic_clicks, (users, topics), clicked)


def run(seed, config=BASE, penalty=0., policy="learned", trace=False):
    if policy not in ("learned", "popularity") or penalty < 0:
        raise ValueError("Expected a supported policy and nonnegative penalty")
    c = config
    rng = np.random.default_rng(seed)
    item_topic = rng.permutation(np.arange(c.creators) % c.topics)
    taste = rng.normal(0, c.taste_sd, (c.users, c.topics))
    quality = rng.normal(0, c.quality_sd, c.creators)
    logits = -1.65 + taste[:, item_topic] + quality
    entrants = np.arange(c.creators) >= c.creators - c.entrants
    active = ~entrants
    learner = Learner(c.users, c.creators, c.topics, item_topic, c.prior_item, c.prior_topic)
    views = np.zeros((c.users, c.creators), dtype=np.int32) if c.fatigue else None
    exposure = np.zeros(c.creators)
    clicks = np.zeros(c.creators)
    per_user = np.zeros(c.users)
    occupied = 0
    examination = np.asarray(c.examination)
    history = []
    users = np.arange(c.users)[:, None]

    for period in range(-c.warmup, c.periods):
        # Fixed-shape draws couple each policy to the same market and shocks.
        random_ranking = rng.random((c.users, c.creators))
        explore = rng.random(c.users) < c.exploration
        examine_draw = rng.random((c.users, c.creators))
        click_draw = rng.random((c.users, c.creators))
        exit_draw = rng.random(c.creators)
        if period == c.launch:
            active |= entrants
        available = active.sum()
        k = min(c.slate, available)
        exposure_scale = max(1., exposure.mean())
        if period < 0:
            scores = random_ranking
        else:
            if policy == "popularity":
                scores = np.broadcast_to(np.log1p(learner.item_clicks), random_ranking.shape).copy()
            else:
                scores = learner.score()
            scores += 1e-8 * random_ranking
            scores[:, ~active] = -np.inf
            if c.shortlist and c.shortlist < available:
                retrieved = top_k(scores, c.shortlist)
                eligible = np.zeros_like(scores, dtype=bool)
                np.put_along_axis(eligible, retrieved, True, axis=1)
                scores[~eligible] = -np.inf
            scores -= penalty * np.log1p(exposure / exposure_scale)
            scores[explore] = random_ranking[explore]
        scores[:, ~active] = -np.inf

        if k:
            slate = top_k(scores, k)
            examined = examine_draw[users, slate] < examination[:k]
            proof = c.social_proof * np.log1p(clicks / max(1., clicks.mean()))
            response_logits = logits[users, slate] + proof[slate]
            if views is not None and period >= 0:
                response_logits -= c.fatigue * np.log1p(views[users, slate])
                views[users, slate] += examined
            clicked = examined & (click_draw[users, slate] < expit(response_logits))
            if period < 0 or c.update:
                learner.observe(slate, examined, clicked)
            if period >= 0:
                batch = np.bincount(slate.ravel(), weights=np.tile(examination[:k], c.users),
                                    minlength=c.creators)
                exposure += batch
                clicks += np.bincount(slate.ravel(), weights=clicked.ravel(), minlength=c.creators)
                per_user += clicked.sum(axis=1)
                occupied += slate.size
                # One-period hazard, conditional on attention relative to active creators.
                active &= ~(exit_draw < c.base_exit * np.exp(-batch / max(1., batch.sum() / available)))

        if period >= 0 and (trace or period + 1 in (20, c.periods)):
            visits = c.users * (period + 1)
            history.append({
                "period": period + 1,
                "engagement": float(clicks.sum() / visits),
                "exposure_gini": gini(exposure),
                "click_gini": gini(clicks),
                "entrant_share": float(exposure[entrants].sum() / max(1., exposure.sum())),
                "coverage": float(np.mean(exposure > 0)),
                "retention": float(active.sum() / (c.creators if period >= c.launch else (~entrants).sum())),
                "p10_engagement": float(np.quantile(per_user / (period + 1), .1)),
                "fill": float(occupied / (visits * c.slate)),
            })
    return history
