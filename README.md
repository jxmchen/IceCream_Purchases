# Coupons and prices in Ben & Jerry's household purchase data

A 2020 class project, rebuilt in Python: who uses coupons, what they cost, which of the 2020 report's claims hold up, whether coupon use can be predicted, and how to test a coupon campaign properly.

- The original R scripts and report are kept in [`original-2020/`](original-2020/).
- The analysis plan was committed before any results: [`docs/analysis_plan.md`](docs/analysis_plan.md). Every deviation from it is listed at its end.
- Every number below is generated into [`docs/results.md`](docs/results.md). The shipped model has a [model card](docs/model_card.md).
- The full working, with more charts, is in the notebook: [`notebooks/icecream_report.ipynb`](notebooks/icecream_report.ipynb).

## The short version

1. **Coupons are a niche habit.** 10.7% of purchases use a coupon. 80.5% of households never use one, and the top 10% of households make 74% of all coupon purchases.
2. **Coupon purchases are no cheaper before the coupon** (taking the recorded price as the price before the coupon). The 2020 report read its coupon coefficient as "coupons lower the price." That coefficient is the gap at a $0 coupon, which never happens. At the median coupon a coupon purchase costs about the same per pint as one without (−0.9¢); at the mean coupon it costs a few cents more (+5.5¢ [+1.6, +9.3]), a gap that rests partly on near-free coupons. Within the same household it costs 8.4¢ more. Coupons go on pricier pints; they don't find cheaper ones.
3. **The 2020 model overstated its findings.** Treating each household's repeat purchases as independent gives 44 "discoveries"; accounting for households gives 31. The income claim reverses sign.
4. **A household's own coupon history predicts coupon use; demographics barely do.** AUC is 0.775 with history and 0.554 with demographics alone. Targeting the top-scored 10% of purchases finds 42% of coupon purchases, four times chance. For households with no history it is no better than a coin flip (0.528), and ranking whole households, as a mailing would, gives 0.682.
5. **A coupon test needs thousands of households.** Detecting a 50¢ change in net revenue per household (7.6% of the $6.61 mean) needs 4,636 households per arm.

## The question, and what changed since 2020

The 2020 report asked how coupons relate to the price paid for ice cream. It recommended giving premium-brand coupons to shoppers of non-premium brands, then running a difference-in-differences study.

Neither recommendation fits the data: it contains **one brand only** (Ben & Jerry's) and **no dates or stores**. There are no non-premium shoppers to target and no before and after to compare. The rebuild asks questions the data can answer:

| | Question | Method |
|---|---|---|
| Q1 | What do coupons cost, and who uses them? | Household-bootstrap intervals; a simulation for the price–coupon link |
| Q2 | Which 2020 claims survive? | The 2020 regression reproduced, then corrected (price per pint, income bands, household-clustered errors, false-discovery control) |
| Q3 | Can we predict who will use a coupon? | Five models, 5 × 5 cross-validation grouped by household |
| Q4 | Does a household buy differently when it uses a coupon? | Household fixed effects among households with both kinds of purchase |
| Q5 | How big must a coupon experiment be? | Stratified sample-size calculation, checked by simulation |

## Data

`ben-and-jerry-cleaned.csv`: 21,974 purchases by 6,385 households, 50 flavors, 17 columns, from a public course copy of a household purchase panel. It is downloaded on demand and checked against a pinned SHA-256; it is not committed to this repo.

- 98.3% of purchases are pints.
- 3,284 rows are exact copies of another row: several pints of one flavor bought together. They are kept as separate purchases. Validation keeps them on the same side of every split, and robustness check 7 collapses them.
- 45% of households appear on a single shopping trip.
- **Price is taken as the price before the coupon.** This isn't documented. The evidence: the coupon never exceeds the price, and 8.5% of coupon purchases have a coupon worth at least 95% of the price, which fits buy-one-get-one coupons recorded against a pre-coupon price. It is suggestive, not proof; robustness check 6 shows what depends on it.

## Finding 1: what coupons cost

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/concentration-dark.png"><img alt="Cumulative share of coupon purchases by household: the top 10% of households make 74% of coupon purchases, and 81% never use one" src="docs/figures/concentration.png"></picture>

| Measure | Estimate [95% interval] |
|---|---|
| Purchases with a coupon | 10.7% [9.9%, 11.4%] |
| Median coupon | $0.99, 25.7% of the price |
| Coupon purchases that are nearly free (coupon ≥ 95% of price) | 8.5% [6.8%, 10.5%] |
| Coupon dollars per 100 purchases | $12.56 [$11.33, $13.82] |
| Households that never use a coupon | 80.5% [79.5%, 81.5%] |
| Households that always use one | 8.3% [7.6%, 8.9%] |

Intervals resample households, not purchases, because one household's purchases aren't independent.

**Bigger coupons go with pricier pints.** A coupon worth a fixed share of the price would make the two move together through arithmetic alone. Re-drawing each coupon as a random share of its own price gives slopes of 0.196 to 0.268. The observed slope is 0.365, beyond that range.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/mechanical-dark.png"><img alt="Histogram of 1,000 simulated slopes, all below 0.29, with the observed slope at 0.365 well to the right" src="docs/figures/mechanical.png"></picture>

This rests on the near-free coupons. Without them the link is no stronger than the arithmetic (robustness check 3).

## Finding 2: the 2020 claims, re-tested

The 2020 model is reproduced first: same formula, same cutoff (0.0204), 44 discoveries. The 2020 report says 46; that count couldn't be matched exactly from the public file. Then the model is corrected:

- price per pint in cents, not log price per unit, so the effects are readable;
- income in four bands, not a linear term;
- coupon value per pint;
- errors clustered by household.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/discoveries-dark.png"><img alt="Discoveries: 2020 report 46, 2020 model reproduced 44, corrected model ignoring households 44, corrected model clustered 31" src="docs/figures/discoveries.png"></picture>

| 2020 claim | Corrected estimate, cents per pint [95% interval] | Verdict |
|---|---|---|
| Using a coupon lowers the price | −36.4 [−44.6, −28.2] at a $0 coupon; see below | survives (but misread; see below) |
| A bigger coupon goes with a higher price | +35.9 [+28.8, +42.9] per $1 of coupon per pint | survives; more than arithmetic |
| Bigger households pay less | −1.7 [−3.0, −0.4] per extra person | survives, but small |
| Higher income pays more | −8.8 [−12.4, −5.3] per $100k¹ | **reverses**² |
| Households with a microwave pay less | −15.4 [−27.2, −3.6] | survives (barely: p = 0.010 against a 0.012 cutoff) |
| Flavors change the price | 21 of 49 flavors differ from vanilla, −36.6 to +86.9 | survives |

¹ From the same model with income as one linear term, since the claim is about a slope; the main model uses income bands.
² Against the 2020 write-up, which said higher income pays more. The 2020 model's own coefficient was already negative.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/claims-dark.png"><img alt="Dot and whisker chart of the five 2020 claims in cents per pint, with verdicts; each row has its own unit" src="docs/figures/claims.png"></picture>

**The coupon claim, read correctly.** Coupon value is zero whenever no coupon is used. So the −36.4¢ coupon-use coefficient is the gap at a $0 coupon, which never happens. Adding the coupon-value slope at real coupon sizes gives the comparison that matters. The same household comparison (Finding 4) agrees.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/coupon_gap-dark.png"><img alt="A coupon purchase vs one without, cents per pint before the coupon: +5.5 at the mean coupon, −0.9 at the median, +3.9 without near-free coupons, +8.4 within the same household, +7.5 in a random-intercept model" src="docs/figures/coupon_gap.png"></picture>

## Finding 3: who will use a coupon?

The task: given some of a household's purchases (its history) and its demographics, will another of its purchases use a coupon? Validation holds out whole households. With no dates, each held-out household's trips are split at random: about half form the history, and the other half is predicted.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/auc-dark.png"><img alt="AUC by model: logistic with history 0.775, boosting with history 0.759, logistic demographics 0.554, boosting demographics 0.534, base rate 0.500" src="docs/figures/auc.png"></picture>

| Model | AUC [corrected 95% interval] | Lift, top 10% |
|---|---|---|
| Logistic, + own history | **0.775** [0.755, 0.796] | 4.12 |
| Boosting, + own history | 0.759 [0.735, 0.783] | 3.85 |
| Logistic, demographics | 0.554 [0.531, 0.578] | 1.15 |
| Boosting, demographics | 0.534 [0.505, 0.563] | 1.06 |
| Base rate | 0.500 | 1.00 |

The preferred model is the simplest one within 0.005 AUC of the best: **logistic regression with history**. Its interval clears 0.5, so it is shipped. Intervals use the Nadeau–Bengio correction for overlapping training sets. Almost all of its skill comes from one feature, the household's past coupon rate (permutation importance 0.243; the next is 0.015).

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/gains-dark.png"><img alt="Cumulative gains: the top 10% of purchases by the history model contain 42% of coupon purchases; by the demographics model, 11%" src="docs/figures/gains.png"></picture>

**It is only as good as the history.** The headline AUC mixes two groups:

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/auc_subgroups-dark.png"><img alt="AUC of the history model: 0.811 for households with a history half, 0.528 for households with none, 0.716 with each household weighted equally" src="docs/figures/auc_subgroups.png"></picture>

Calibration is good overall: predicted rates by score decile track the observed rates from 4% to 47%, though the lowest decile is overpredicted (3.1% predicted, 1.4% observed) ([notebook](notebooks/icecream_report.ipynb), [results](docs/results.md#calibration-by-score-decile-repeat-1-predicted--observed-coupon-rate)). Scoring new purchases:

```bash
uv run icecream score --input purchases.csv --output scores.csv
```

## Finding 4: the same household, with and without a coupon

717 households (11% of all) made purchases both with and without a coupon. Comparing each with itself removes everything fixed about the household, such as income, location and taste.

| Outcome | Coupon purchase vs none [95% interval] |
|---|---|
| Price per pint before the coupon | **+8.4¢** [+3.0, +13.8], about 2.6% of the 327¢ average |
| Bought a quart | −0.27 points [−1.20, +0.66] |

Coupon purchases are slightly pricier pints, not bigger containers. Caveats:

- These 717 households are selected for having both kinds of purchase.
- Without store-sale flags, a coupon may coincide with a promotion or a different store.
- This measures any coupon, not coupon size, so it isn't the same quantity as Finding 2's contrast.
- Only 1.4% of these households' purchases without a coupon are quarts, so the quart estimate can't rule much in or out.

## Finding 5: the experiment to run

Associations can't say what sending a coupon does. A randomized test can. The design:

- **Unit:** the household; send coupons to a random half.
- **Outcome:** net revenue per household (price after coupons) over the test window. Coupon costs are already subtracted.
- **Strata:** households that never, sometimes or always used a coupon before the test. Randomize within each.
- **Test:** stratified difference in means, two-sided, 5% level, 80% power.

The variance comes from the panel: each household's trips are split into a "before" half (for the strata) and a "window" half (for the outcome).

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/power-dark.png"><img alt="Power curves: 80% power needs 1,159 households per arm for $1.00, 4,636 for $0.50, 18,544 for $0.25" src="docs/figures/power.png"></picture>

| Change in net revenue per household | Share of the $6.61 mean | Households per arm | Simulated power |
|---|---|---|---|
| $0.25 | 3.8% | 18,544 | 0.791 |
| $0.50 | 7.6% | 4,636 | 0.794 |
| $1.00 | 15.1% | 1,159 | 0.793 |

The formula's sizes were checked by simulating the experiment 2,000 times on resampled households; simulated power lands just under the 80% target (0.791 to 0.794), within simulation error. Caveats:

- The "window" is half of each household's panel purchases, not a calendar period. A real test's variance depends on its length.
- The panel contains only buyers. A real target list includes non-buyers, which dilutes effects and changes the variance.
- Spending is very skewed; the "sometimes" stratum averages $20.36 against $6.11 for "never".
- Stratifying saves only about 10% of the sample (4,636 vs 5,163 per arm for 50¢).
- Half of the "never" households (2,874) are "never" only because they have no earlier purchase.

## Robustness

Each check re-runs the headline numbers on changed data ([full table](docs/results.md#robustness)).

| Check | What changes | Conclusions that change |
|---|---|---|
| 1 | Log price instead of cents | none |
| 2 | Pints only | none |
| 3 | Near-free coupons removed | Price–coupon link no longer beyond arithmetic; contrast at the mean coupon +3.92¢ [−0.01, +7.84], now touching zero |
| 4 | Random-intercept model | Coupon contrast +7.5¢ [+4.9, +10.2]; a different estimand, same story |
| 5 | Heaviest 1% of households removed (11% of rows) | Household size becomes noise |
| 6 | Price taken as after the coupon | Illustrative only: the coupon-value coefficient drops by exactly 100¢ by construction |
| 7 | Copies collapsed to one row per trip | none (33 discoveries instead of 31) |
| 8 | Coarser trips for validation | AUC 0.713 instead of 0.775; still far above demographics |

Check 3 removes rows based on coupon ÷ price, so part of its change is selection, not signal. Still, the "more than arithmetic" link should be read as driven by near-free coupons.

## Limitations

- **One brand, no dates, no stores, no store-sale flags.** The data is a cleaned course extract of a commercial panel, and panel households aren't a random sample of shoppers.
- **Associations, not effects.** Only the experiment in Finding 5 can say what a coupon causes.
- **Price before the coupon is an inference** (see Data). Check 6 shows what depends on it.
- **The targeting AUC is optimistic.** Without dates, history and target trips are split at random within each household, not past against future. Different flavors bought together can fall on both sides (check 8 shows the cost: 0.775 → 0.713).
- **Training and serving differ.** Validation scores from a history of about 40% of a household's purchases; served scores use all of them, so they are more extreme ([model card](docs/model_card.md)).
- **Some findings are fragile:** the microwave effect sits just inside its cutoff; household size disappears without the heaviest 1%; the "more than arithmetic" link needs the near-free coupons.

## Reproduce

You need [uv](https://docs.astral.sh/uv/). The whole pipeline runs on a laptop in about a minute.

```bash
uv sync                    # Python 3.13 and the exact package versions
uv run icecream all        # every stage below, in order
```

Or stage by stage:

```bash
uv run icecream fetch      # download the data once (checksum-pinned)
uv run icecream validate   # check it against the data contract
uv run icecream describe   # Q1
uv run icecream infer      # Q2
uv run icecream train      # Q3: cross-validation, then the shipped model
uv run icecream within     # Q4
uv run icecream design     # Q5
uv run icecream robust     # robustness checks
uv run icecream report     # charts, docs/results.md, docs/model_card.md
uv run pytest              # tests (offline, synthetic data)
uv run python scripts/run_notebook.py   # re-execute the notebook in place
```

`--repeats 2` before any stage (`uv run icecream --repeats 2 all`) runs a quick version; its report goes to `data/report/`, so only the default settings write the committed `docs/`. CI runs the checks and tests on every push, then the whole pipeline and the notebook on the real data with 2 repeats.

Settings live in [`configs/default.toml`](configs/default.toml). Each stage writes a JSON run record to `data/runs/` (config, data hash, package versions, git commit) and its tables to `data/results/`. A stage refuses results computed from different code or settings.

### Layout

```
src/icecream/      config, data (fetch + contract), schema, features, splits,
                   coupons (Q1), inference (Q2), targeting + registry (Q3),
                   within (Q4), experiment (Q5), robustness, store, tracking,
                   report/ (charts, results, model card), cli
configs/           default settings
docs/              analysis plan, generated results and model card, figures
notebooks/         the executed report notebook
scripts/           run_notebook.py
.github/workflows/ ci.yml: checks, tests, and an end-to-end run on the real data
original-2020/     the 2020 R scripts and report, unchanged apart from a note at the top
tests/             pytest suite
```

## Credit

A 2020 group project for a business analytics course, rebuilt in 2026. The data is the public course copy at [bcdanl.github.io/data](https://bcdanl.github.io/data/ben-and-jerry-cleaned.csv). `original-2020/fdr.R` is course-supplied code.

## License

[MIT](LICENSE)
