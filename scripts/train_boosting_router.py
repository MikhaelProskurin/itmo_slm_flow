"""Train the CatBoost routing policy (``core/router/boosting.py``) from the offline oracle cache.

Data: ``generated/routing/oracle_routing.parquet``. One row per question, with the stored metric and cost of both the
SLM and the LLM, the decisions of the two existing policies, and the router features (X1 + X2).

Target: quality gain of the LLM over the SLM on the stored metric (reranking exact_match, compression / QA rouge_l),
divided by the task's mean LLM quality. At inference the prediction is divided by the task's mean extra cost, so the
score means "quality gain per extra dollar". Route to the LLM when score >= threshold.

Usage:
    python scripts/train_boosting_router.py                 # train on all rows, pick thresholds, save model + config
    python scripts/train_boosting_router.py --evaluate      # also run the held-out evaluation and print the results
    python scripts/train_boosting_router.py --recompute-features   # recompute X1 + X2 from the documents first

Evaluation protocol (``--evaluate``):
    3 seeds x grouped, stratified 5-fold. Groups = near-duplicate questions and questions sharing a document, so they
    never sit on both sides of a split. Inside each training part, a grouped 4-fold gives validation scores, and the
    threshold is chosen on them only. The test fold is scored once. P = share of group bootstrap resamples in which
    our router has higher quality than the existing policy.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import StratifiedGroupKFold

X1 = ["n_docs", "q_tokens", "q_words", "q_ttr", "q_digits", "q_avg_word_len", "q_questions", "ctx_tokens",
      "doc_tok_mean", "doc_tok_max", "doc_tok_std",
      "lex_max", "lex_mean", "lex_min", "lex_std", "lex_gap12",
      "bm25_max", "bm25_mean", "bm25_min", "bm25_std", "bm25_gap12"]
X2 = ["cosL_max", "cosL_mean", "cosL_min", "cosL_std", "cosL_gap12", "cosL_n_above_06", "docdocL_cos_mean"]
FEATURES = X1 + X2 + ["task"]
CATBOOST = dict(iterations=400, depth=4, learning_rate=0.03, l2_leaf_reg=5, random_seed=0, verbose=0,
                allow_writing_files=False, cat_features=["task"])
ENCODER = {"encoder_name": "BAAI/bge-small-en-v1.5",
           "query_instruction": "Represent this sentence for searching relevant passages: ", "max_length": 512}
QUALITY_GOALS = (0.90, 0.95, 0.99)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root, for core.*


class Data:
    """Oracle table plus the quality / cost helpers shared by training and evaluation."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.reset_index(drop=True)
        self.n = len(self.df)
        self.task = self.df["task"].astype(str)
        self.gain = (self.df.metric_llm - self.df.metric_slm).values
        self.big_mean = self.df.groupby("task").metric_llm.transform("mean").values
        self.extra_cost = (self.df.cost_llm - self.df.cost_slm).values
        self.rules = self.df.rules_route_llm.values.astype(bool)
        self.slm_router = (self.df.slm_router_confidence >= 4).values
        self.router_call = self.df.slm_router_cost.values * 1000
        self.groups = self.df.group.values
        self.strata = self.task + (self.gain > 0).astype(str)

    def quality(self, to_llm, idx=slice(None)):
        """Per-row quality as a share of the task's always-LLM mean."""
        return np.where(to_llm, self.df.metric_llm.values[idx], self.df.metric_slm.values[idx]) / self.big_mean[idx]

    def usd_1k(self, to_llm, idx=slice(None), extra=0):
        """Model spend in $ per 1,000 requests (plus ``extra``, e.g. the SLM router's own call)."""
        return np.where(to_llm, self.df.cost_llm.values[idx], self.df.cost_slm.values[idx]) * 1000 + extra


class Router:
    """CatBoost regressor on the relative gain; ``predict`` returns gain per extra dollar."""

    def __init__(self, data: Data, idx: np.ndarray) -> None:
        t = data.task.values[idx]
        big = pd.Series(data.df.metric_llm.values[idx]).groupby(t).mean()
        y = data.gain[idx] / pd.Series(t).map(big).values
        self.extra_cost = pd.Series(data.extra_cost[idx]).groupby(t).mean()
        self.model = CatBoostRegressor(**CATBOOST).fit(data.df.iloc[idx][FEATURES], y)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[FEATURES]) / X.task.astype(str).map(self.extra_cost).values


def pick_threshold(data: Data, scores: np.ndarray, idx: np.ndarray, goal: str) -> float:
    """Threshold for a goal, chosen on ``scores`` of rows ``idx`` (validation or out-of-fold)."""
    cands = np.r_[np.inf, np.sort(scores)[::-1]]
    if goal == "match_rules_cost":
        budget = data.usd_1k(data.rules[idx], idx).mean()
        return min(c for c in cands if data.usd_1k(scores >= c, idx).mean() <= budget)
    if goal == "match_slm_router_cost":
        budget = data.usd_1k(data.slm_router[idx], idx, data.router_call[idx]).mean()
        return min(c for c in cands if data.usd_1k(scores >= c, idx).mean() <= budget)
    level = float(goal.split("_")[1]) / 100          # "quality_95" -> cheapest threshold keeping 95% of always-LLM
    ok = [c for c in cands if data.quality(scores >= c, idx).mean() >= level]
    return max(ok) if ok else -np.inf


GOALS = ["match_rules_cost", "match_slm_router_cost"] + [f"quality_{int(q * 100)}" for q in QUALITY_GOALS]


def evaluate(data: Data, seeds: int, bootstrap: int) -> pd.DataFrame:
    """Held-out evaluation (nested grouped CV, threshold on validation only) against the two existing policies."""
    rows = []
    goals = ["match_rules_cost", "match_slm_router_cost", "quality_95"]
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        decisions = {g: np.zeros(data.n, bool) for g in goals}
        outer = StratifiedGroupKFold(5, shuffle=True, random_state=500 + seed)
        for tr, ts in outer.split(data.df, data.strata, data.groups):
            val = np.zeros(len(tr))
            inner = StratifiedGroupKFold(4, shuffle=True, random_state=600 + seed)
            for a, b in inner.split(data.df.iloc[tr], data.strata.iloc[tr], data.groups[tr]):
                val[b] = Router(data, tr[a]).predict(data.df.iloc[tr[b]])
            test_scores = Router(data, tr).predict(data.df.iloc[ts])
            for g in goals:
                decisions[g][ts] = test_scores >= pick_threshold(data, val, tr, g)
        uniq = np.unique(data.groups)
        members = [np.where(data.groups == u)[0] for u in uniq]
        resamples = [np.concatenate([members[j] for j in rng.integers(0, len(uniq), len(uniq))]) for _ in range(bootstrap)]
        q_rules, q_slm = data.quality(data.rules), data.quality(data.slm_router)
        for g, m in decisions.items():
            q = data.quality(m)
            rows.append(dict(seed=seed, goal=g, to_llm=m.mean(), pct_of_llm_quality=q.mean(), usd_1k=data.usd_1k(m).mean(),
                             P_vs_rules=np.mean([q[i].mean() > q_rules[i].mean() for i in resamples]),
                             P_vs_slm_router=np.mean([q[i].mean() > q_slm[i].mean() for i in resamples])))
    return pd.DataFrame(rows)


def references(data: Data) -> pd.DataFrame:
    none, all_ = np.zeros(data.n, bool), np.ones(data.n, bool)
    refs = [("always SLM", none, 0), ("always LLM", all_, 0), ("WeightedRuleBasedRoutingPolicy", data.rules, 0),
            ("SLMRoutingPolicy", data.slm_router, data.router_call)]
    return pd.DataFrame([dict(policy=p, to_llm=m.mean(), pct_of_llm_quality=data.quality(m).mean(),
                              usd_1k=data.usd_1k(m, extra=e).mean()) for p, m, e in refs])


def recompute_features(df: pd.DataFrame) -> pd.DataFrame:
    from core.router.boosting import BoostingFeatureExtractor
    ext = BoostingFeatureExtractor(**ENCODER)
    feats = pd.DataFrame([ext.extract(t, q, list(d)) for t, q, d in zip(df.task, df["query"], df.documents)])
    return df.drop(columns=X1 + X2).join(feats[X1 + X2])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="generated/routing/oracle_routing.parquet")
    ap.add_argument("--out", default="generated/routing")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--bootstrap", type=int, default=4000)
    ap.add_argument("--evaluate", action="store_true", help="run the held-out evaluation before training")
    ap.add_argument("--recompute-features", action="store_true", help="recompute X1 + X2 from the documents")
    args = ap.parse_args()

    df = pd.read_parquet(args.data)
    if args.recompute_features:
        df = recompute_features(df)
    data = Data(df)
    print(f"{data.n} rows, {len(np.unique(data.groups))} groups, tasks {data.task.value_counts().to_dict()}")
    pd.set_option("display.width", 200)

    if args.evaluate:
        print("\nExisting policies (same rows):")
        print(references(data).round(4).to_string(index=False))
        res = evaluate(data, args.seeds, args.bootstrap)
        print("\nBoostingRoutingPolicy, held-out, mean over seeds:")
        print(res.drop(columns="seed").groupby("goal", sort=False).mean().round(4).to_string())

    # Thresholds for deployment: out-of-fold scores (mean over seeds), then one model trained on all rows.
    oof = np.zeros(data.n)
    for seed in range(args.seeds):
        for tr, ts in StratifiedGroupKFold(5, shuffle=True, random_state=500 + seed).split(data.df, data.strata, data.groups):
            oof[ts] += Router(data, tr).predict(data.df.iloc[ts]) / args.seeds
    everything = np.arange(data.n)
    thresholds = {g: float(pick_threshold(data, oof, everything, g)) for g in GOALS}
    summary = {g: {"to_llm": round(float((oof >= c).mean()), 4),
                   "pct_of_llm_quality": round(float(data.quality(oof >= c).mean()), 4),
                   "usd_1k": round(float(data.usd_1k(oof >= c).mean()), 4)} for g, c in thresholds.items()}
    final = Router(data, everything)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    final.model.save_model(str(out / "boosting_router.cbm"))
    config = {"features": FEATURES, "extra_cost_per_task": final.extra_cost.round(10).to_dict(),
              "thresholds": thresholds, "out_of_fold_at_threshold": summary, "encoder": ENCODER,
              "catboost": {k: v for k, v in CATBOOST.items() if k != "cat_features"}, "rows": data.n}
    (out / "boosting_router.json").write_text(json.dumps(config, indent=1))
    print("\nThresholds (out-of-fold):")
    print(pd.DataFrame(summary).T.assign(threshold=pd.Series(thresholds)).to_string())
    print(f"\nSaved {out / 'boosting_router.cbm'} and {out / 'boosting_router.json'}")


if __name__ == "__main__":
    main()
