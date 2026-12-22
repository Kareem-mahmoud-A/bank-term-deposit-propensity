"""Who should the bank call?

A propensity model on 41,188 real sales calls from a Portuguese bank, 2008-2010.

    python train.py

Trains three things and compares them on the same held-out period:
  * random dialling        - the "no model" baseline
  * logistic regression    - the simple baseline
  * LightGBM               - the strong model, hyperparameters tuned on a
                             slice of the training period only

It writes every number quoted in the README, the charts, the saved model, and
the interactive page (index.html) that runs the LightGBM model in the browser.
"""

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path("bank-additional-full.csv")

# 'duration' is how long the sales call lasted. You only know it after the
# call, and it nearly gives the answer away, so it cannot be used to decide
# who to call. See the README for what keeping it would have done.
LEAKY = ["duration"]

NUMERIC = ["age", "campaign", "pdays", "previous", "emp.var.rate",
           "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan",
               "contact", "month", "day_of_week", "poutcome"]

# The campaign can only afford to call 10% of the list.
TOP_FRACTION = 0.10

# Money assumptions for the last table. Replace them with the bank's own.
COST_PER_CALL = 3.0
VALUE_PER_CONVERSION = 60.0


def load():
    df = pd.read_csv(DATA, sep=";")
    df = df.drop(columns=LEAKY)
    y = (df.pop("y") == "yes").astype(int)
    return df, y


def split_by_time(df, y, test_size=0.2):
    """First 80% of the calls train, last 20% test.

    The rows are in the order the calls happened, so this is "learn from the
    past, be judged on the future". A random split would let the model train
    on 2010 calls and be tested on 2008 ones, which is not a decision anyone
    would make in real life.
    """
    cut = int(len(df) * (1 - test_size))
    return df.iloc[:cut], df.iloc[cut:], y.iloc[:cut], y.iloc[cut:]


def preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])


def logistic():
    return Pipeline([("prep", preprocessor()),
                     ("model", LogisticRegression(max_iter=2000))])


def tune_lightgbm(x_train, y_train, trials=18, seed=0):
    """Random search scored on the last 15% of the training period, by the
    precision of the top 10% of that slice.

    The test period is never touched here. That is the whole point: choose the
    settings on data the final score is not computed on.
    """
    inner = int(len(x_train) * 0.85)
    xa, xb = x_train.iloc[:inner], x_train.iloc[inner:]
    ya, yb = y_train.iloc[:inner], y_train.iloc[inner:]

    prep = preprocessor()
    Xa = prep.fit_transform(xa)
    Xb = prep.transform(xb)

    rng = np.random.default_rng(seed)
    space = {
        "num_leaves": [15, 31, 63, 127],
        "learning_rate": [0.02, 0.03, 0.05, 0.08],
        "n_estimators": [300, 500, 800],
        "min_child_samples": [20, 50, 100, 200],
        "feature_fraction": [0.6, 0.8, 1.0],
        "bagging_fraction": [0.7, 0.9, 1.0],
        "lambda_l2": [0.0, 1.0, 5.0],
    }
    best = None
    for _ in range(trials):
        params = {k: v[int(rng.integers(len(v)))] for k, v in space.items()}
        model = lgb.LGBMClassifier(verbose=-1, n_jobs=4, random_state=seed,
                                   bagging_freq=1, **params)
        model.fit(Xa, ya)
        # Score the setting the way the campaign is scored: precision in the
        # top 10% of the list, which is all the bank can call.
        scores = model.predict_proba(Xb)[:, 1]
        n_top = max(1, int(len(scores) * TOP_FRACTION))
        cutoff = np.sort(scores)[::-1][n_top - 1]
        chosen = yb.values[scores >= cutoff]
        score = float(chosen.mean())
        if best is None or score > best[0]:
            best = (score, params)
    return best[1], best[0]


def operating_point(y_true, scores, fraction=TOP_FRACTION):
    """The top `fraction` of the list is what the bank can actually call."""
    n_top = int(len(scores) * fraction)
    cutoff = np.sort(scores)[::-1][n_top - 1]
    predicted = (scores >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, predicted, average="binary", zero_division=0)
    return {
        "called": int(n_top),
        "threshold": float(cutoff),
        "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp),
                             "false_negative": int(fn), "true_positive": int(tp)},
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "precision_no": float(tn / (tn + fn)) if (tn + fn) else 0.0,
        "recall_no": float(tn / (tn + fp)) if (tn + fp) else 0.0,
    }


def evaluate(name, y_true, scores):
    prevalence = float(y_true.mean())
    op = operating_point(y_true, scores)
    return {
        "model": name,
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "brier": float(brier_score_loss(y_true, scores)),
        "precision_top10": op["precision"],
        "recall_top10": op["recall"],
        "lift_top10": op["precision"] / prevalence,
        "conversions": op["confusion_matrix"]["true_positive"],
        "operating_point": op,
    }


def error_analysis(x_test, y_test, scores):
    """Who does the model get wrong, at the point where the bank stops calling?"""
    op = operating_point(y_test, scores)
    called = scores >= op["threshold"]
    frame = x_test.copy()
    frame["actual"] = y_test.values
    frame["score"] = scores
    frame["called"] = called
    frame["outcome"] = np.select(
        [(frame.called) & (frame.actual == 1), (frame.called) & (frame.actual == 0),
         (~frame.called) & (frame.actual == 1)],
        ["called, said yes", "called, said no", "not called, would have said yes"],
        default="not called, said no")
    frame.to_csv("error_analysis.csv", index=False)

    missed = frame[frame.outcome == "not called, would have said yes"]
    wrong = frame[frame.outcome == "called, said no"]
    summary = {
        "missed_yes": len(missed),
        "missed_yes_median_score": float(missed.score.median()) if len(missed) else None,
        "wasted_calls": len(wrong),
        "missed_by_month": missed.month.value_counts().head(4).to_dict(),
        "missed_by_job": missed.job.value_counts().head(4).to_dict(),
        "missed_by_poutcome": missed.poutcome.value_counts().to_dict(),
        "wasted_by_month": wrong.month.value_counts().head(4).to_dict(),
    }
    return summary


def export_browser_model(pipeline, df_train):
    """Write the LightGBM trees as plain numbers so the page can score itself.

    A tree model is just a list of yes/no questions, so the browser can walk
    it. That means the demo runs the real model, not a simplified copy.
    """
    prep = pipeline.named_steps["prep"]
    booster = pipeline.named_steps["model"].booster_
    dump = booster.dump_model()

    features = []
    scaler = prep.named_transformers_["num"]
    for col, mean, std in zip(NUMERIC, scaler.mean_, scaler.scale_):
        features.append({"kind": "num", "col": col, "mean": float(mean),
                         "std": float(std)})
    encoder = prep.named_transformers_["cat"]
    for col, cats in zip(CATEGORICAL, encoder.categories_):
        for value in cats:
            features.append({"kind": "cat", "col": col, "value": str(value)})

    # Flatten every tree into arrays: feature index, threshold, left, right,
    # leaf value. -1 in F marks a leaf.
    F, T, L, R, V, roots = [], [], [], [], [], []
    for tree in dump["tree_info"]:
        roots.append(len(F))

        def walk(node):
            idx = len(F)
            F.append(-1); T.append(0.0); L.append(0); R.append(0); V.append(0.0)
            if "split_feature" not in node:
                V[idx] = float(node["leaf_value"])
            else:
                left = walk(node["left_child"])
                right = walk(node["right_child"])
                F[idx] = int(node["split_feature"])
                T[idx] = float(node["threshold"])
                L[idx] = left
                R[idx] = right
            return idx

        walk(tree["tree_structure"])

    payload = {"features": features, "roots": roots, "F": F, "T": T,
               "L": L, "R": R, "V": V}

    # Check the exported numbers really reproduce the model's own scores.
    X = prep.transform(df_train.head(200))
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    expected = booster.predict(X, raw_score=True)

    def walk_tree(x, root):
        i = root
        while F[i] != -1:
            i = L[i] if x[F[i]] <= T[i] else R[i]
        return V[i]

    got = np.array([sum(walk_tree(x, root) for root in roots) for x in X])
    if np.max(np.abs(got - expected)) > 1e-6:
        raise SystemExit("tree export does not match the model")

    defaults = {col: float(df_train[col].median()) for col in NUMERIC}
    defaults.update({col: str(df_train[col].mode()[0]) for col in CATEGORICAL})
    payload["defaults"] = defaults
    Path("trees.json").write_text(json.dumps(payload, separators=(",", ":")))

    template = Path("demo_template.html").read_text()
    Path("index.html").write_text(
        template.replace("__MODEL_JSON__", json.dumps(payload, separators=(",", ":"))))
    return payload


def profit_table(y_true, scores):
    n = len(y_true)
    prevalence = float(y_true.mean())
    n_top = int(n * TOP_FRACTION)
    order = np.argsort(-scores)
    model_hits = int(y_true.iloc[order[:n_top]].sum())
    random_hits = prevalence * n_top

    def value(conversions, calls):
        return conversions * VALUE_PER_CONVERSION - calls * COST_PER_CALL

    return {
        "assumptions": {"cost_per_call": COST_PER_CALL,
                        "value_per_conversion": VALUE_PER_CONVERSION},
        "budget_calls": n_top,
        "random": {"conversions": round(random_hits, 1),
                   "value": round(value(random_hits, n_top))},
        "model": {"conversions": model_hits,
                  "value": round(value(model_hits, n_top))},
        "extra_value": round(value(model_hits, n_top) - value(random_hits, n_top)),
        "note": ("calling everyone also pays off at these assumptions "
                 f"({round(value(int(y_true.sum()), n))} on {n} calls); the model "
                 "matters when there are more clients than agents"),
    }


def main():
    df, y = load()
    x_train, x_test, y_train, y_test = split_by_time(df, y)
    print(f"train {len(x_train):,} calls ({y_train.mean():.1%} yes), "
          f"test {len(x_test):,} calls ({y_test.mean():.1%} yes)")

    results = []

    # Baseline 0: no model at all. Ties are broken at random, which is what
    # dialling the list in no particular order does.
    rng = np.random.default_rng(0)
    results.append(evaluate("random dialling", y_test, rng.random(len(x_test))))

    # Baseline 1: logistic regression, the model a beginner would write.
    logit = logistic()
    logit.fit(x_train, y_train)
    results.append(evaluate("logistic regression", y_test,
                            logit.predict_proba(x_test)[:, 1]))

    # The strong model. Tuned inside the training period only.
    print("tuning LightGBM on a slice of the training period...")
    best_params, inner_score = tune_lightgbm(x_train, y_train)
    print("best settings", best_params,
          f"(inner precision@10% {inner_score:.1%})")
    strong = Pipeline([("prep", preprocessor()),
                       ("model", lgb.LGBMClassifier(verbose=-1, n_jobs=4,
                                                    random_state=0, bagging_freq=1,
                                                    **best_params))])
    strong.fit(x_train, y_train)
    strong_scores = strong.predict_proba(x_test)[:, 1]
    results.append(evaluate("LightGBM (tuned)", y_test, strong_scores))

    # The same logistic model on a random split, to show what a careless split
    # would have claimed.
    from sklearn.model_selection import train_test_split
    xr_tr, xr_te, yr_tr, yr_te = train_test_split(df, y, test_size=0.2,
                                                  stratify=y, random_state=0)
    logit_random = logistic()
    logit_random.fit(xr_tr, yr_tr)
    random_split = evaluate("logistic regression, random split", yr_te,
                            logit_random.predict_proba(xr_te)[:, 1])

    errors = error_analysis(x_test, y_test, strong_scores)
    metrics = {
        "rows": int(len(df)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "train_prevalence": float(y_train.mean()),
        "test_prevalence": float(y_test.mean()),
        "dropped_leaky_columns": LEAKY,
        "top_fraction": TOP_FRACTION,
        "lightgbm_params": best_params,
        "lightgbm_inner_precision_top10": float(inner_score),
        "results": results,
        "random_split_check": random_split,
        "error_analysis": errors,
        "profit": profit_table(y_test, strong_scores),
    }
    Path("metrics.json").write_text(json.dumps(metrics, indent=2))

    for r in results:
        print(f"{r['model']:<20} PR-AUC {r['pr_auc']:.3f}  ROC-AUC {r['roc_auc']:.3f}"
              f"  precision@10% {r['precision_top10']:.1%}  lift {r['lift_top10']:.2f}")
    print(f"same logistic model on a random split: PR-AUC "
          f"{random_split['pr_auc']:.3f} vs {results[1]['pr_auc']:.3f} on the time split")

    # Charts: precision-recall, cumulative gain, confusion matrix.
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for r, scores, style in [("logistic regression", logit.predict_proba(x_test)[:, 1], "--"),
                             ("LightGBM (tuned)", strong_scores, "-")]:
        p, rec, _ = precision_recall_curve(y_test, scores)
        ax.plot(rec, p, style, label=f"{r} (PR-AUC "
                                     f"{average_precision_score(y_test, scores):.3f})")
    ax.axhline(y_test.mean(), color="grey", lw=1,
               label=f"base rate {y_test.mean():.1%}")
    ax.set_xlabel("recall (share of all the yeses found)")
    ax.set_ylabel("precision (share of calls that convert)")
    ax.set_title("Term deposits, last 20% of calls")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig("pr-curve.png", dpi=150)

    order = np.argsort(-strong_scores)
    cum = np.cumsum(y_test.iloc[order].values) / y_test.sum()
    fractions = np.arange(1, len(cum) + 1) / len(cum)
    pd.DataFrame({"fraction_called": fractions, "share_of_yes": cum}).iloc[
        ::50].to_csv("lift.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(fractions * 100, cum * 100, label="LightGBM (tuned)")
    ax.plot([0, 100], [0, 100], color="grey", lw=1, label="random dialling")
    ax.set_xlabel("% of the list called, best first")
    ax.set_ylabel("% of all the yeses reached")
    ax.set_title("Cumulative gain")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig("lift-chart.png", dpi=150)

    op = results[-1]["operating_point"]
    cm = op["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow([[cm["true_negative"], cm["false_positive"]],
               [cm["false_negative"], cm["true_positive"]]], cmap="Blues")
    for (i, j, text) in [(0, 0, cm["true_negative"]), (0, 1, cm["false_positive"]),
                         (1, 0, cm["false_negative"]), (1, 1, cm["true_positive"])]:
        ax.text(j, i, f"{text:,}", ha="center", va="center", fontsize=11)
    ax.set_xticks([0, 1], ["said no", "said yes"])
    ax.set_yticks([0, 1], ["not called", "called"])
    ax.set_xlabel("what actually happened")
    ax.set_ylabel("what the model decided")
    ax.set_title(f"Top {TOP_FRACTION:.0%} of the list called")
    fig.tight_layout()
    fig.savefig("confusion-matrix.png", dpi=150)

    joblib.dump(strong, "model.joblib")
    export_browser_model(strong, x_train)
    print("wrote metrics.json, lift.csv, error_analysis.csv, three charts, "
          "model.joblib, trees.json and index.html")


if __name__ == "__main__":
    main()
