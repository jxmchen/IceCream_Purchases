# Analysis plan

*Written and committed before any result in this rebuild was computed. Every choice below is fixed in advance; anything changed later is listed under [Deviations](#deviations), with the reason.*

The numbers quoted in "Background" come from a first look at the data when writing the plan (row counts, shares, the 2020 model re-run). They motivated the questions; they are not results.

## Background

The 2020 project regressed `log(1 + price per unit)` on flavor, size, household demographics and two coupon variables, filtered the 67 coefficients with Benjamini–Hochberg at 5%, and recommended giving premium-brand coupons to generic-brand buyers. Re-run on this file, the 2020 model gives the same cutoff (0.02041) but 44 discoveries rather than the 46 the report states; the gap is reported, not explained away. The data is a cleaned extract of household purchase-panel data: 21,974 Ben & Jerry's purchases from 6,385 households, with no dates, stores, other brands or store-sale flags. So the rebuild restates the questions to ones this data can answer (below), and keeps the 2020 work unchanged in `original-2020/`.

## Data

- **Source:** `ben-and-jerry-cleaned.csv`, downloaded from a public course page, pinned by sha256 in `configs/default.toml`, never committed.
- **Contract:** `src/icecream/schema.py`, checked on every load. It fails on unknown columns, sizes, regions, races, flavors or income brackets; a missing base flavor (vanilla); negative prices; a coupon worth more than the price; a coupon flag that disagrees with the coupon value; or household attributes that change within a household.
- **Unit:** one row is one item bought. Households are the independent units: every interval, test and split is clustered or grouped by `household_id`.
- **Trips:** 3,284 rows (23% of rows sit in such groups) are exact copies of another row from the same household: very likely several identical pints bought together. Identical rows are kept as separate items (as in 2020), but a group of identical rows is treated as **one trip** wherever rows are split (the history split in Q3, the halves in Q5), so copies never land on both sides of a split.
- **Exclusions:**
  - The 2 purchases at $0 are left out of price models. They stay in the coupon-use counts.
  - The 34 purchases with missing cable TV are left out of the regression models (Models A and B, as R did in 2020). In the classifier (Q3), missing is its own category. They stay in everything else.
  - Nothing else is dropped. In particular, no outliers are trimmed except in the pre-registered robustness check.

### Definitions

| Name | Definition |
|---|---|
| `price` | `priceper1`, the price paid per item |
| `oz` | 16 or 32, from `size1_descr` |
| `price_per_pint` | `price / (oz / 16)`, dollars per 16 oz: the main price outcome |
| `coupon` | `couponper1`, coupon value per item (0 when none) |
| `coupon_per_pint` | `coupon / (oz / 16)`: the coupon term in Model B, on the same scale as the outcome |
| `net_price` | `price - coupon` |
| `discount_share` | `coupon / price`, for coupon purchases |
| `near_free` | a coupon purchase with `discount_share >= 0.95` (config `near_free_share`) |
| income bands | ≤ $60k, $70k–$100k, $110k–$190k, ≥ $210k (the 19 recorded brackets, grouped) |

**What `price` measures.** The 2020 script builds price as `(price_paid_deal + price_paid_non_deal) / quantity`, from columns not in the cleaned file, and keeps the coupon in a separate column. Whether `price` is before or after the coupon is not documented. The rebuild treats it as the **price before the coupon** (after any store sale). Evidence: in household panel data of this kind the coupon is usually recorded separately from the price paid; the coupon never exceeds the price (a contract check); and 8.5% of coupon purchases (200 of 2,345) have a coupon worth at least 95% of the price (8.1% exactly equal), which fits buy-one-get-one coupons on a pre-coupon price. This is suggestive, not proof. The README states the assumption, and robustness check 6 shows which results depend on it.

## Questions and methods

### Q1. What do coupons cost, and how is that spread across households?

Descriptive, all with 95% intervals from a **household bootstrap** (resample households with replacement, `bootstrap` = 2,000 resamples, percentile intervals):

- share of purchases with a coupon;
- among coupon purchases: mean and median coupon value, median `discount_share`, share `near_free`, mean `net_price`;
- coupon dollars per 100 purchases (all purchases);
- concentration across households: share of households that never, sometimes and always use a coupon; share of coupon purchases made by the top 10% of households (ranked by coupon purchases); the full cumulative curve.

**The mechanical link.** Among coupon purchases, coupon value is a share of the price. A regression of price on coupon value is therefore partly a regression of price on itself. To show how much, the plan fixes one simulation:

- **Observed slope:** simple OLS of `price_per_pint` on `coupon_per_pint` among coupon purchases (no other terms).
- **Simulated slopes:** keep each coupon purchase's `price_per_pint`, draw its `discount_share` at random (with replacement) from the observed shares, independent of price, set `coupon_per_pint = discount_share × price_per_pint`, and fit the same OLS. Repeat `mechanical_sims` = 1,000 times.
- **Verdict:** observed slope inside the simulated 2.5–97.5% range → *explained by arithmetic*; above → *more than arithmetic*; below → *less than arithmetic* (coupons go less with price than a fixed-share coupon would).

### Q2. Which 2020 findings survive a correct model?

**Model A, the 2020 model reproduced.** Ordinary least squares of `log(1 + price)` on flavor (vanilla as base), size, income (linear, as in 2020), household size, coupon used, coupon value, region (East as base), married, race (white as base), Hispanic origin, microwave, dishwasher, single-family home, internet and cable TV. Ordinary standard errors. Benjamini–Hochberg at `fdr_q` = 0.05 over all non-intercept p-values. Report the cutoff and the number of discoveries next to the 2020 figures (0.02041 and 46).

**Model B, corrected.** The same terms, with five changes:

1. outcome `price_per_pint` in dollars, so effects read as cents per pint;
2. standard errors **clustered by household**;
3. income as the four bands (lowest as base);
4. the two $0 rows excluded (as everywhere);
5. coupon value as `coupon_per_pint`, on the outcome's scale.

Benjamini–Hochberg at 0.05 over Model B's clustered p-values. Every effect reported in cents per pint with a 95% interval.

**The 2020 claims, judged.** Each claim the 2020 report made is checked against Model B with a rule fixed now:

| Claim (2020) | Term in Model B |
|---|---|
| Using a coupon lowers the price | coupon used |
| A bigger coupon goes with a higher price | coupon per pint (and the Q1 mechanical verdict) |
| Bigger households pay less | household size |
| Higher income pays more | income, linear per $100k: a separate fit of Model B with linear income instead of bands; its clustered p-value is judged on its own at 0.05 (one pre-specified test, not in the BH family) |
| Households with a microwave pay less | microwave |
| Flavors change the price, compared with vanilla | flavor terms: number of discoveries, and the spread of effects |

"Same sign" means the sign the 2020 README *states* (column 1), not the sign of the 2020 coefficient. Where the two differ (income: the README says positive, the 2020 model's own coefficient is negative), the README says 2020 misread its model.

- **Survives:** same sign as stated in 2020, and a Benjamini–Hochberg discovery in Model B.
- **Reverses:** opposite sign, and a discovery.
- **Noise:** not a discovery.
- **Survives, but small:** survives, yet the effect is under `small_effect_cents` = 5 cents per pint (about 1.5% of the median price). Units: binary terms as estimated; coupon per $1 of coupon per pint; household size per extra person; income per $100k.
- **For the coupon-value claim**, the Q1 mechanical verdict is attached to the label: e.g. "survives, explained by arithmetic" means the association is real but tells us nothing about shopper psychology.

For the flavor claim, "survives" means at least one flavor is a discovery; the README then reports how many and how far they spread.

**Diagnostics:** residuals against fitted values, a normal quantile plot, and the share of variance explained (in-sample R² and household-grouped cross-validated R²).

### Q3. Who uses coupons, and can a seller target them?

**Target:** a purchase used a coupon (`usecoup`).

**Validation:** `GroupKFold` by household, `folds` = 5, repeated `repeats` = 5 times with a different shuffle of households each time (seeded per repeat). A test asserts that no household is ever in both training and test data.

**Feature sets:**

- **Demographics:** income band, household size, region, married, race, Hispanic origin, microwave, dishwasher, single-family home, internet, cable TV (missing → its own category).
- **Demographics + history:** the above plus features from the household's *other* purchases:
  - number of history items;
  - coupon rate in history, shrunk toward a prior: `(coupons + a·p) / (n + a)` with `a` = `history_prior` = 2 and `p` the coupon rate over the *training* households' history halves;
  - mean coupon per pint in history (NaN when empty);
  - mean `price_per_pint` in history (NaN when empty);
  - share of quarts in history (NaN when empty);
  - an "empty history" indicator.

  NaNs are filled inside the pipeline (median of training rows) next to the indicator; gradient boosting takes them as they are.

**History without leakage.** There are no dates, so "history" can't mean "before". Instead, within every household (training and test alike), **trips** (groups of identical rows, see Data) are split at random into a history half and a target half:

- a household with `t` trips puts `floor(t / 2)` of them in history and the rest in target, so a single-trip household always has its trip in target and an empty history;
- the split is drawn once per repeat, seeded by the repeat, before the folds;
- history features come only from the history half; models are trained on the training households' target rows and scored on the test households' target rows;
- both feature sets (and all models) are scored on exactly the same target rows.

Because identical copies stay together, nothing from a target row ever enters a feature. The README states that a random within-household split is optimistic compared with predicting future purchases.

**Models**, each a scikit-learn `Pipeline` so all preprocessing is fit on training households only:

- **Base rate:** predicts the training coupon rate.
- **Logistic regression:** one-hot categories, scaled numbers, L2 with `C` = `logistic_c` = 1.0.
- **Gradient boosting:** `HistGradientBoostingClassifier`, learning rate `boosting_learning_rate` = 0.05, `boosting_iterations` = 300, no early stopping, otherwise defaults.

Both learned models are fit on both feature sets. No hyperparameter search: with these defaults fixed now, there is no tuning to leak.

**Metrics** on each test fold, then averaged: AUC (the headline), average precision, lift in the top 10% and 20% of scored purchases, Brier score, and a calibration curve (10 bins of predicted probability). A secondary AUC weights each target row by 1 / (the household's target rows), so heavy buyers (up to 82 purchases) don't dominate. Intervals for the mean AUC use the Nadeau–Bengio corrected repeated-CV *t* interval, with the test/train ratio counted in households (1 / (folds − 1)). The same CV both picks the preferred model and gives its interval, which makes the interval slightly optimistic; with three fixed models and no tuning, the effect is small, and the README notes it.

**Preferred model:** the highest mean AUC; if a simpler model is within `same_model_margin` = 0.005 of it, the simpler one (base rate < logistic < boosting, and demographics < demographics + history).

**Ship rule:** the preferred model is saved, with a model card and the `score` command, only if the lower end of its AUC interval is above `ship_auc_floor` = 0.5. Otherwise the model card is still written, and says why the model wasn't shipped. **Explanation:** permutation importance (AUC drop) on the test folds for the preferred model.

### Q4. When a household uses a coupon, does it buy differently?

Among households with both coupon and non-coupon purchases, linear models with **household fixed effects** (comparing each household with itself) and household-clustered standard errors:

- `price_per_pint` on coupon used (are coupons used on pricier items?);
- quart (yes/no) on coupon used (do coupons push people to the bigger size?).

Effects in cents per pint and percentage points, with 95% intervals. Associations, not causes: a household may save its coupons for its favourite (pricier) flavours.

### Q5. The experiment that would answer the causal question

A randomized test, designed from this data:

- **Unit:** household. **Arms:** a coupon vs no coupon, 1:1 within each stratum.
- **Pre-period and test window:** there are no dates, so each household's trips are split at random in half (seeded): the first half plays the pre-period, the second the test window. This keeps strata from being defined on the same purchases as the outcome.
- **Strata:** coupon use in the pre-period half: never / sometimes / always (a household with an empty pre-period half counts as "never").
- **Primary metric:** net revenue per household in the test-window half (sum of `net_price`), including households with zero purchases there.
- **Planned test:** the stratified difference in means (stratum differences weighted by stratum size), equivalent to OLS of the outcome on treatment and stratum dummies; two-sided at `alpha` = 0.05.
- **Sample size** per arm for each effect in `effects` (dollars per household over the window), at `power` = 0.8: `n = 2 (z_{1-α/2} + z_{power})² σ² / δ²`, with σ² the pooled within-stratum variance. Each effect is also shown as a percentage of mean net revenue per household.
- **Check by simulation:** draw households with replacement to the computed size, randomize within strata, add the effect to the treated arm, run the planned test; `power_sims` = 2,000 runs per effect. If the empirical power is outside 0.8 ± `power_tolerance` = 0.03 (skewed spending can do this), the README reports the simulation-based size instead, found by searching n.
- **Also reported:** a power curve, the unstratified size for comparison, and the guardrail metrics a real test would track (coupon cost per household, redemption rate).
- **Limits:** the panel only holds households that bought Ben & Jerry's at least once, so it says nothing about non-buyers, and the sizes it gives (likely tens of thousands of households per arm for small effects) are the scale of a retailer loyalty-programme test, not a small pilot.

### Robustness

Each re-runs Q1–Q2 headline numbers (and the Q3 preferred model's AUC where it applies):

1. `log(1 + price_per_pint)` instead of dollars (Model B);
2. pints only;
3. excluding `near_free` coupon purchases;
4. a household random-intercept model (statsmodels `MixedLM`) instead of clustered errors, for the Model B coupon terms;
5. dropping the top 1% of households by number of purchases;
6. price taken as *after* the coupon (`net_price`), to show which conclusions depend on the price assumption;
7. one row per trip (identical copies collapsed), for Q1 and Model B.

The README reports a table: headline number, each check, and whether the conclusion changes.

## Reporting rules

- Associations, not causes, everywhere except Q5, which is a design.
- No "significant" without the effect size and interval next to it.
- Every number in the README and notebook is generated from saved results.
- Runs are reproducible: seeds in config; each run writes a manifest (config, data hash, git commit, package versions, metrics).

## Deviations

Changes made after this plan was first committed, all before any result was computed:

1. **Clarifications from code review (step 2).**
   - Single-trip households are 45.0% of households (2,874 of 6,385); an earlier draft quoted 43.5%, which is the share with a single *row*. Because the split is by trips, history halves hold about 40% of rows, not 50%.
   - `hist_n` counts history *items* (rows), and the prior `p` is the coupon rate over the *items* in the training households' history halves, recomputed for every fold (`features.history_prior`).
   - Missing cable TV enters the classifier as an explicit "missing" category.
   - Shuffled `GroupKFold` gives folds with equal numbers of households; row counts per fold vary by about ±5%, which suits the Nadeau–Bengio ratio counted in households.
   - Code labels for the income bands use plain hyphens ("$70k-$100k"); the bands themselves are unchanged.
2. **Reading the coupon-use claim (step 3 review, before any result was written up).** In Model B, `coupon_per_pint` is 0 whenever no coupon is used, so the `usecoup` coefficient alone is the price gap at a $0 coupon, which never occurs. The pre-registered verdict for "using a coupon lowers the price" is still computed as planned, but it can't be read alone. Next to it, the README reports the contrast a reader actually means: a coupon purchase against one without, at the mean and the median coupon per pint among coupon purchases (`usecoup + b × c`, household-clustered). Model B's intervals are marginal (not adjusted for the false discovery rate) and normal-based (z), since clustered errors with 6,368 households make the difference from *t* negligible.
3. **Q3 details settled while building the models (step 4, before results were written up).**
   - *Simplicity order* for the preferred-model rule, written as one list: base rate < logistic (demographics) < boosting (demographics) < logistic (+ history) < boosting (+ history). The feature set counts first, because history features need purchase records a seller may not have.
   - *Calibration bins* are deciles of the predicted score (equal counts), not equal-width bins: coupon probabilities sit mostly below 0.3, so equal-width bins would be nearly empty.
   - *Extra reporting* (not a decision rule): AUC differences between models, paired by fold, with the same corrected interval.
   - *Logistic penalty:* scikit-learn 1.10 replaces `C` with `alpha = 1 / C`; `logistic_c` = 1.0 is passed as `alpha` = 1.0, the same penalty.
   - *Scoring contract:* files sent to `icecream score` pass the same data contract except the "vanilla must be present" check, which only matters for the regressions.
4. **From the step 4 review (after the first cross-validation results were seen).** These add reporting and one robustness check; no decision rule changes.
   - *Extra Q3 metrics:* AUC separately for target rows whose household has an empty history (new customers) and for the rest, and a household-level AUC (any coupon in the target half against the household's mean score).
   - *Robustness check 8 (added):* re-run the Q3 preferred model with trips defined more coarsely, as rows of one household with the same price, coupon and size, so purchases made together with one coupon can't straddle the split. This bounds how much same-occasion purchases flatter the AUC.
   - *Train/serve note:* the shipped model scores a household from all its purchases, while validation used about 40% of its trips as history. The model card records both history sizes and says served scores are more extreme than validated ones.
5. **From the step 5 review.** Reporting changes only; no rule is altered.
   - *Check 6 is illustrative.* Taking price as after the coupon subtracts `coupon_per_pint`, a regressor, from the outcome, so that coefficient falls by exactly 100 cents and nothing else moves. Its results are shown, but never counted as a changed conclusion.
   - *Check 3 selects on the outcome* (`near_free` is coupon / price), so its changes are partly an artefact of the selection; the README says so.
   - *Like-for-like contrasts:* every check evaluates the coupon-purchase contrast at the main analysis's mean coupon per pint, and the log check's contrast is labelled in log points ×100. The Q3 re-runs also report the AUC drop against the main analysis, because the "interval above 0.5" rule alone hides a fall from 0.78 to 0.71.
   - *Check 7 re-runs Q3 too*, beyond what the plan asked; harmless, listed for completeness.
   - *Check 4* reports the mixed model's variance components, warnings and its own contrast. A random intercept mixes within- and between-household variation, so it is a different estimand from Model B, not only different standard errors.
   - *Q4* is estimated by the within transformation (household-demeaned OLS) with household-clustered errors: the same estimate as dummy fixed effects, without counting the 717 dummies in the small-sample correction (dummies make the interval about 7% wider). It filters $0 prices directly; missing cable TV is irrelevant to Q4.
   - *Q5* reports the share of window purchases with a coupon (not a redemption rate of issued coupons), how many "never" households only look that way because their pre half is empty, and whether the fallback n-search converged; each effect gets its own random stream.

