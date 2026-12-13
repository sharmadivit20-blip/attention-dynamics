# Attention Dynamics

Can exposure-aware recommendation reduce creator attention inequality while preserving engagement? This project compares a learned ranker with six exposure penalties in a synthetic creator market, then measures the relevance–exposure trade-off in a separate MovieLens 100K backtest.

## Explore the results

The interactive results are currently available as a standalone HTML download. [Open the results file on GitHub](index.html), click **Download raw file**, then open `index.html` in your browser. The saved results are embedded in the file, so you can compare simulation scenarios and explore the MovieLens backtest without installing Python or rerunning the analysis.

## Key findings

In the 40-round reference simulation, penalty **0.06** reduced exposure Gini from **0.758 to 0.695**. The paired change in engagement was **−0.35 clicks per 100 visits** (simultaneous 95% CI **−0.87 to +0.17**), within a tolerance of one click per 100 visits. An independent seed block reached the same decision. Under social proof, the same penalty lost **4.50 clicks per 100 visits**. MovieLens tests ranked relevance against self-selected ratings and carries no live engagement result.

- [Research report](docs/REPORT.md)
- [Methods and adversarial review](docs/METHODS.md)
- [Audit of the original implementation](docs/ORIGINAL_AUDIT.md)

## Reproduce

Python 3.12 was used for the release. The simulations, report figure and browser application can run without a backend. MovieLens requires internet access on first download or an existing official ZIP.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
OPENBLAS_NUM_THREADS=1 python analyze.py --seeds 64 --workers 4
OPENBLAS_NUM_THREADS=1 python empirical.py
python figures.py
python report.py
python -m http.server 8000
```

Open [localhost:8000](http://localhost:8000). The full simulation runs 8,192 policy–market trajectories and can take several minutes. Use `python empirical.py --data /path/to/ml-100k.zip` to reuse the official archive. The script checks its SHA-256. Raw data is excluded under the [GroupLens terms](https://grouplens.org/datasets/movielens/100k/).

To repeat the UI checks, use Node 20+ and a Chromium installation. `CHROMIUM_EXECUTABLE` can point to an existing Chromium binary.

```sh
npm install --no-save --package-lock=false playwright@1.58.2
npx playwright install chromium
node app/browser-test.cjs
```

## Result files

| File | Contents |
|---|---|
| [worlds.csv](results/worlds.csv) | Policy outcomes by scenario, seed, and 20- or 40-round horizon |
| [simulation.csv](results/simulation.csv) | Means, paired changes, and interval bounds |
| [tolerances.csv](results/tolerances.csv) | Joint decisions for each scenario, horizon, penalty, and margin |
| [movielens.csv](results/movielens.csv) | Relevance and modeled movie exposure by time window |
| [movielens_order_checks.csv](results/movielens_order_checks.csv) | Backtest repeated under three alternate user orders |
