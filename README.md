# Who should the bank call?

A Portuguese bank phoned 41,188 people between 2008 and 2010 to sell a term deposit.
11.3% of them said yes. This repo asks one question: **if you can only call 10% of a
list, which people do you call?**

![The live scorer: client fields on the left, the model score below.](https://kareem-mahmoud-a.github.io/shot-bank.png)

*The live scorer, running the model in the browser.*

**Live demo:** <https://kareem-mahmoud-a.github.io/bank-term-deposit-propensity/>
The page runs the trained LightGBM model in your browser - 500 trees, walked in
JavaScript. Change a client's age, job or the Euribor rate and the score moves.

## The answer, in one line

The tuned LightGBM model, calling its top 823 of 8,238 held-out clients, reached
**66.0% conversion against 31.8% for random dialling** - 543 deposits instead of 262
for the same 823 calls.

## The data

UCI Machine Learning Repository, *Bank Marketing* (`bank-additional-full.csv`,
5.8 MB, included here). One row per phone call: the client, the economic indicators
of that week, and whether the client subscribed.

Source: <https://archive.ics.uci.edu/dataset/222/bank+marketing>

## The split, and why it matters

The rows are in the order the calls were made, so the first 80% train and the last
20% test: **learn from the past, be judged on the future**. That is 32,950 calls to
learn from and 8,238 to be judged on.

The conversion rate is **6.4%** in the training period and **30.8%** in the test
period. The 2010 campaign was a different world from 2008, and this is the part most
notebooks hide. The same logistic model scores ROC-AUC **0.793** on a random split
and **0.748** on the honest time split; its Brier score looks far better than it is
(0.079 against 0.191). The random-split number is the one you would quote by
accident, and it is the one that falls apart in an interview.

## One column is dropped on purpose

`duration` is how long the call lasted. You only know it *after* the call, and it
nearly gives the answer away: keeping it lifts ROC-AUC from 0.748 to 0.821 and PR-AUC
from 0.527 to 0.598. Better numbers, useless model - nobody can know the call length
before deciding to call.

## Results

Test set: 8,238 calls, 30.8% of them converted. 823 calls is the campaign's budget.

| Approach | ROC-AUC | PR-AUC | Precision in the top 10% | Lift | Deposits from 823 calls |
| --- | --- | --- | --- | --- | --- |
| Random dialling | 0.515 | 0.319 | 31.8% | 1.03 | 262 |
| Logistic regression (baseline) | **0.748** | **0.527** | 57.0% | 1.85 | 469 |
| LightGBM, tuned (headline) | 0.695 | 0.511 | **66.0%** | **2.14** | **543** |

Precision is the number that matters: 69% of the test period said no, so a model
that always answers "no" is 69% accurate and worth nothing.

**The two models disagree, and both numbers are real.** LightGBM is better exactly
where the campaign spends its money - the top of the list, 66.0% against 57.0% - but
worse across the whole ranking (PR-AUC 0.511 against 0.527, ROC-AUC 0.695 against
0.748). If the bank could call everyone, the logistic model would win. It cannot.
The metric has to match the decision, and the decision is "823 calls, who gets them".

### How the strong model was tuned

Random search, 18 settings, scored on the last 15% of the **training** period by the
same measure the campaign uses (precision in the top 10% of that slice). The test
period is never touched while choosing. Best settings found:
`num_leaves=15, learning_rate=0.05, n_estimators=500, min_child_samples=200,
feature_fraction=0.6, bagging_fraction=1.0, lambda_l2=0`. The inner score was 20.6%,
which is low because that slice comes from the quiet 2009 period - a reminder that
this model's probabilities belong to the period they were learned from.

### Confusion matrix at the operating point

The model calls the top 823 clients of the 8,238:

|  | Actually said no | Actually said yes |
| --- | --- | --- |
| **Called** | 280 | 543 |
| **Not called** | 5,418 | 1,997 |

Per class: precision 66.0%, recall 21.4%, F1 0.32 on the "yes" class; 73.1% precision
and 95.1% recall on the "no" class. The model is deliberately bad at recall - it is
built to protect 823 phone calls, not to find every possible customer.

## Error analysis: what it gets wrong

`error_analysis.csv` holds every test row with its score and outcome. At the
operating point:

- **1,997 people who would have said yes were never called.** Their median score was
  0.074 - the model did not rank them near the top at all, so this is not a
  near-miss problem that a better threshold would fix.
- **280 calls were wasted on people who said no.** That is 34% of the budget, and it
  is the honest cost of 66% precision.
- The missed yeses cluster in **May (384), August (323) and June (298)**. Those are
  the months the model saw least often in training, and the 2010 campaign ran
  differently from 2008-2009. A model retrained each month would attack this; a
  model trained once would not.
- By previous outcome: 1,192 of the misses had `poutcome = nonexistent` - people the
  bank had never contacted before. They are the hardest group to rank, and they are
  also most of the list.

## What it is worth, in money

Two assumptions, both replaceable: a call costs 3 units of agent time, one conversion
is worth 60. Same 823-call budget:

| Strategy | Deposits | Value |
| --- | --- | --- |
| Random 823 calls | 253.8 | 12,756 |
| Model's top 823 | 543 | 30,111 |

The model is worth about **17,355 more** than spending the same money at random.
At these assumptions calling *everyone* also pays off (127,686 on 8,238 calls); the
model matters when there are more clients than agents, which is the normal case.

## What this does not do

- **The probabilities are not calibrated for a new campaign.** The model learned a
  6.4% world and was tested on a 30.8% one. Rank with it; do not promise a number.
- **It is not uplift modelling.** It says who is likely to say yes, not who says yes
  *because* you called. Some of those 543 would have walked in anyway.
- **One bank, one country, 2008-2010, with a financial crisis in the middle.** The
  economic indicators (Euribor, employment) carry much of the signal and they do not
  behave the same way twice.
- **No fairness audit.** Age and job are in the model; a real campaign would check
  what that does to who gets called.

## Files

| File | What it is |
| --- | --- |
| `train.py` | Loads, splits by time, tunes LightGBM, trains the baselines, writes every number here |
| `predict.py` | Scores one client and prints which fields pushed the score |
| `index.html` | The deployed demo: the LightGBM trees, running in the browser |
| `demo_template.html` | The page `train.py` fills in to build `index.html` |
| `trees.json` | The model as flat arrays of questions and leaves |
| `model.joblib` | The same model, loadable from Python |
| `metrics.json` | Every number quoted here, plus the confusion matrix and error summary |
| `error_analysis.csv` | Every test row: score, what happened, and whether it was called |
| `lift.csv`, `pr-curve.png`, `lift-chart.png`, `confusion-matrix.png` | The tables and charts |

## Run it

```
pip install -r requirements.txt
python train.py
```

About 80 seconds, most of it the hyperparameter search. It rewrites every artefact
above, including `index.html`. Then:

```
python predict.py --set age=61 --set job=retired --set month=oct
```

which prints the probability and the biggest pushes on it.

## What the code does, line by line

1. `load()` reads the CSV, drops `duration`, turns `y` into 0/1.
2. `split_by_time()` cuts the file at 80% instead of shuffling it.
3. `preprocessor()` scales the nine numeric columns and one-hot encodes the ten
   categorical ones.
4. `tune_lightgbm()` tries 18 settings on the last 15% of the training period, and
   picks the one with the best precision in the top 10% of that slice.
5. `evaluate()` and `operating_point()` compute the table above: the ranking metrics
   plus the confusion matrix where the campaign stops calling.
6. `error_analysis()` writes out who was missed and who was wasted, and groups them.
7. `export_browser_model()` flattens the trees into arrays, checks that walking them
   reproduces the model's own scores to 1e-6, and pastes them into `index.html`.
