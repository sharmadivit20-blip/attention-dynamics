"""Build the standalone browser application from experiment outputs."""
import json

from analyze import MARGINS, OUT, ROOT

SCENARIO_NOTES = {
    "reference": "240 users, 100 creators, 20 arrivals, 6% randomized slates and a live learner.",
    "flat positions": "Users examine all five positions.",
    "steep positions": "Examination drops from 100% at rank one to 13% at rank five.",
    "social proof": "Cumulative clicks increase subsequent click propensity.",
    "heterogeneous quality": "The standard deviation of creator quality rises from 0.65 to 1.35.",
    "stronger tastes": "Topic taste standard deviation rises from 1.1 to 1.8.",
    "exposure-linked exit": "Creators can exit after a round, with higher hazard at lower exposure.",
    "no exploration": "All evaluation slates use the assigned ranking policy.",
    "more exploration": "20% of evaluation slates are randomized.",
    "thin warm-up": "The learner has two rounds of initial data instead of eight.",
    "frozen learner": "The ranker retains its warm-up estimates throughout evaluation.",
    "top-20 retrieval": "The adjustment can reorder only the learned top 20, except during exploration.",
    "strong shrinkage": "Item and user-topic priors use weights of 100 and 35 instead of 35 and 12.",
    "repeat fatigue": "Repeated examinations of the same creator reduce a user’s click propensity.",
    "joint stress": "Wider quality spread, social proof, creator exit and a top-20 shortlist operate together.",
    "reference replication": "Reference configuration rerun on an independent block of seeds.",
}


def main():
    data = {
        "simulation": json.loads((OUT / "simulation.json").read_text()),
        "empirical": json.loads((OUT / "movielens.json").read_text()),
        "margins": MARGINS,
        "scenarioNotes": SCENARIO_NOTES,
    }
    template = (ROOT / "app/template.html").read_text()
    (ROOT / "index.html").write_text(template.replace("__DATA__", json.dumps(data).replace("<", "\\u003c")))


if __name__ == "__main__":
    main()
