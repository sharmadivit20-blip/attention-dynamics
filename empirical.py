"""Temporal MovieLens backtest. Ratings provide relevance labels, never impressions."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

from analyze import OUT, write_csv
from model import PENALTIES, gini

SOURCE = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
SHA256 = "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"
WEIGHTS = 1 / np.log2(np.arange(2, 12))


def ratings(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(SOURCE, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("MovieLens download does not match the reference SHA-256")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("MovieLens archive does not match the reference SHA-256")
    with ZipFile(path) as archive:
        rows = np.loadtxt(io.BytesIO(archive.read("ml-100k/u.data")), dtype=np.int64)
    if rows.shape != (100000, 4):
        raise ValueError("Unexpected MovieLens data shape")
    rows[:, :2] -= 1
    return rows


def windows(rows):
    times = np.quantile(rows[:, 3], [.6, .7, .8, .9, 1.], method="higher")
    for index, (start, stop) in enumerate(zip(times[:-1], times[1:])):
        train = rows[rows[:, 3] < start]
        test = rows[(rows[:, 3] >= start) & ((rows[:, 3] < stop) |
                    ((index == 3) & (rows[:, 3] == stop)))]
        yield train, test


def prepare(train, test):
    train_users = np.unique(train[:, 0])
    items = np.unique(train[:, 1])
    shape = (943, len(items))
    item_index = np.full(1682, -1)
    item_index[items] = np.arange(len(items))
    seen = csr_matrix((np.ones(len(train), dtype=bool),
                       (train[:, 0], item_index[train[:, 1]])), shape=shape).toarray()
    positive = train[train[:, 2] >= 4]
    signal = csr_matrix((np.ones(len(positive)), (positive[:, 0], item_index[positive[:, 1]])),
                        shape=shape)
    left, strength, right = svds(signal, k=24, rng=np.random.default_rng(27))
    scores = (left * strength) @ right
    scores[seen] = -np.inf
    popularity = np.asarray(signal.sum(axis=0)).ravel()
    test_positive = test[test[:, 2] >= 4]
    warm = np.isin(test_positive[:, 0], train_users) & (item_index[test_positive[:, 1]] >= 0)
    matched = test_positive[warm]
    matched_items = item_index[matched[:, 1]]
    valid = ~seen[matched[:, 0], matched_items]
    targets = [set() for _ in range(943)]
    first = np.full(943, np.iinfo(np.int64).max)
    for (user, _, _, timestamp), item in zip(matched[valid], matched_items[valid]):
        targets[user].add(item)
        first[user] = min(first[user], timestamp)
    users = sorted((u for u in train_users if targets[u]), key=lambda u: (first[u], u))
    return scores, popularity, targets, users, len(test_positive), int(valid.sum())


def evaluate(scores, popularity, targets, users, penalty, policy):
    exposure = np.zeros(len(popularity))
    ndcg, recall = [], []
    for user in users:
        eligible = np.flatnonzero(np.isfinite(scores[user]))
        if policy == "popularity":
            rank_score = popularity[eligible]
        else:
            rank_score = scores[user, eligible] - penalty * np.log1p(
                exposure[eligible] / max(1., exposure.mean()))
        order = np.argsort(-rank_score, kind="stable")[:len(WEIGHTS)]
        ranked = eligible[order]
        weights = WEIGHTS[:len(ranked)]
        exposure[ranked] += weights
        hits = np.isin(ranked, list(targets[user]))
        ndcg.append(np.dot(weights, hits) / WEIGHTS[:len(targets[user])].sum())
        recall.append(hits.sum() / len(targets[user]))
    return dict(ndcg=float(np.mean(ndcg)), recall=float(np.mean(recall)),
                exposure_gini=gini(exposure), coverage=float(np.mean(exposure > 0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/ml-100k.zip"))
    args = parser.parse_args()
    rows = []
    order_checks = []
    for window, (train, test) in enumerate(windows(ratings(args.data)), 1):
        scores, pop, targets, users, all_pos, kept_pos = prepare(train, test)
        for policy, penalty in [("popularity", 0.), *[("svd", p) for p in (0., *PENALTIES)]]:
            metrics = evaluate(scores, pop, targets, users, penalty, policy)
            metadata = dict(window=window, cutoff_utc=int(test[:, 3].min()),
                             train_ratings=len(train), test_ratings=len(test), users=len(users),
                             items=len(pop), positives=all_pos, eligible_positives=kept_pos,
                             policy=policy, penalty=penalty)
            rows.append(metadata | metrics)
            for permutation in (91, 92, 93):
                shuffled = np.random.default_rng(permutation).permutation(users)
                order_checks.append(metadata | {"order_seed": permutation} |
                                    evaluate(scores, pop, targets, shuffled, penalty, policy))
    OUT.mkdir(exist_ok=True)
    write_csv(OUT / "movielens.csv", rows)
    write_csv(OUT / "movielens_order_checks.csv", order_checks)
    (OUT / "movielens.json").write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    main()
