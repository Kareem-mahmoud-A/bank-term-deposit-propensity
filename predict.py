"""Score one client with the saved LightGBM model.

    python predict.py
    python predict.py --set age=61 --set job=retired --set month=oct

Fields you leave out keep their default (the median or most common value from
the training data), so you can change one thing at a time and watch the score
move. The last block is the model's own explanation: how much each field
pushed this particular client up or down (LightGBM's pred_contrib, in log-odds).
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", action="append", default=[], metavar="COLUMN=VALUE",
                        help="override a column, repeatable")
    args = parser.parse_args()

    model = joblib.load("model.joblib")
    prep = model.named_steps["prep"]
    columns = list(prep.feature_names_in_)
    defaults = json.loads(Path("trees.json").read_text())["defaults"]

    client = {col: defaults[col] for col in columns}
    for pair in args.set:
        col, value = pair.split("=", 1)
        if col not in columns:
            raise SystemExit(f"unknown column {col!r}")
        client[col] = float(value) if isinstance(defaults[col], float) else value

    row = pd.DataFrame([client])
    probability = model.predict_proba(row)[0, 1]
    print(f"probability of a term deposit: {probability:.1%}")

    # pred_contrib returns one number per encoded feature, plus a bias at the end.
    contrib = model.predict(row, pred_contrib=True)[0]
    names = list(prep.get_feature_names_out())
    pairs = sorted(zip(names, contrib[:-1]), key=lambda kv: -abs(kv[1]))[:6]
    print(f"bias {contrib[-1]:+.2f} (log-odds), then the biggest pushes:")
    for name, value in pairs:
        label = name.replace("num__", "").replace("cat__", "")
        print(f"  {label:<30} {value:+.2f} {'up' if value > 0 else 'down'}")


if __name__ == "__main__":
    main()
