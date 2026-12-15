# CS-272 Talk Script — EPL Match Outcome Prediction

**Speaker:** 1 person · **Length:** ~6 minutes (≈850 spoken words) · **Deck:** `presentation/EPL_Match_Prediction_CS272.pptx`
Numbers below are taken from `reports/final_report.md` (locked final test, 3,040 matches) and `reports/baseline_report.md` / `phase5a_report.md` (1,900 dev matches).

---

## 1. Data source — where the data comes from (0:00–0:45)
*(Slides 1–4)*

> Hi, I am presenting our project on probabilistic EPL match prediction.
>
> Every number in this project comes from one public site: **football-data.co.uk**. We downloaded the Premier League file for each season — the `E0.csv` file — from 2000/01 through 2025/26. That gives us **26 seasons, 380 matches per season, 9,880 matches, and 46 clubs** after reconciling naming variants such as "Man United" and "Man Utd" into one canonical club table.
>
> The raw files were never edited. We found and documented the real quirks — latin-1 encoding in one season, trailing commas in two, one empty row, mixed date formats — and we fixed them in an ingestion layer, not in the source.
>
> Crucially: **the bookmaker odds that ship in those same files are quarantined** into a separate table. They are used only as an external benchmark and never as a model input.

---

## 2. Approach — the pipeline (0:45–1:40)
*(Slide 5)*

> The approach is **strict chronological walk-forward evaluation**. For a match played on date *D*, every feature, every rating, every scaler and every sample weight is built from matches with date strictly earlier than *D*. Nothing from the future, ever — and we have a unit test that enforces it.
>
> We split time three ways: tuning on 2008/09 to 2012/13, development on 2013/14 to 2017/18, and a **locked final test on 2018/19 to 2025/26 — eight seasons, 3,040 matches** — touched once, behind a hash-verified manifest.
>
> We build **five base learners**: two statistical models — Dixon-Coles and Elo — and three machine-learning models: multinomial logistic regression, random forest and LightGBM. All five are combined with a **simple average of their probabilities**, which we chose by a pre-registered rule because weighted voting and stacking did not beat it with a 95% confidence interval.

---

## 3. Elo ratings (1:40–2:25)
*(Slide 3)*

> First, **Elo**. Every team starts at 1500. After each match the winner takes rating points from the loser, scaled by a K-factor and by how surprising the result was.
>
> Two details matter. One: we process fixtures **by date group**, so all matches on the same day are predicted before any result that day updates the ratings — that is how you avoid intra-day leakage. Two: the rating gap itself is not the answer. We map it to the three outcomes through an **ordered logit model**, with two thresholds: one separating home win from draw, one separating draw from away win. That gives us a proper `[pH, pD, pA]`.
>
> The K-factor, home advantage and the between-season rating regression were tuned only on the pre-development seasons. The tuned values are K = 10, home advantage 0, and a 0.2 pull back towards the mean each summer. On the final test, **Elo was our best single model at 0.2033 RPS** and 53.1% accuracy.

---

## 4. Poisson model — Dixon-Coles (2:25–3:20)
*(Slide 3)*

> Second, the **Poisson model**, Dixon-Coles from 1997.
>
> The idea: goals are rare events, so each team's goal count is Poisson. We give every club an **attack strength** and a **defence strength**, plus one league-wide **home advantage** term. The home team's scoring rate is the home advantage multiplied by the home attack and the away defence; the away rate is away attack times home defence.
>
> From those two rates we build a scoreline probability matrix — 0-0, 1-0, 0-1 up to 10 goals — and **sum it into three regions**: home win, draw, away win. That gives `[pH, pD, pA]` that sums to one.
>
> Dixon-Coles adds one honest correction: a **low-score dependence parameter, rho**, that biases the four scorelines 0-0, 1-0, 0-1 and 1-1, because plain independent Poissons misprice exactly those results.
>
> We also give recent seasons more weight. A pre-registered selection rule picked an **exponential decay with a one-season half-life** for this model: it moved development RPS from 0.2044 to 0.2000, and that decision was confirmed on the final test.

---

## 5. Shots and shots on target (3:20–4:05)
*(Slide 4)*

> Goals are noisy. A team can win 1-0 while being outplayed. So the raw files also give us, for every match, **shots, shots on target, and the same against** — for both home and away sides.
>
> We turn those into **pre-kickoff rolling features**: rolling averages over the last 5 and last 10 matches, **venue-specific** versions where a team's home form and away form are tracked separately, the against-versions so we capture defensive quality, and **differences** between home and away — 100 features in total.
>
> Important honesty point: **these shot features feed the machine-learning models only.** Logistic regression uses the 32 difference columns plus five missing-pattern flags; random forest and LightGBM use all 100. Elo and Dixon-Coles see only results and goal counts. And the shot features were the best machine-learning performer: **logistic regression at 0.2027 RPS**, ahead of Elo.
>
> Cold-start cases — promoted clubs, or a club returning after more than 200 days — are handled by a **hiatus reset** and train-window-only imputation, so a new club never inherits stale history.

---

## 6. The general probabilistic model (4:05–4:55)
*(Slides 5, 7)*

> So the general model is this: every method outputs a probability **vector of three numbers, home, draw, away, summing to one**. We average the vectors across the five models.
>
> From that vector, if you force a single answer, you **take the highest probability** — the argmax — and that is our predicted result. That is how we compute **accuracy**.
>
> On the held-out final test, the ensemble achieves **53.8% accuracy**, against 55.0% for the bookmaker benchmark and 44.0% for the historical-frequency baseline. That sounds modest — but football is genuinely uncertain, and the draw is the hard case: models rarely pick a draw, which is why our macro-F1 is only 0.39 even though accuracy is 54%.
>
> Because of that, our **primary metric is the Ranked Probability Score**, which rewards being honest about the probability spread rather than being right on one guess.
>
> Final test headline numbers: **RPS 0.2014**, log loss 0.9744, accuracy 53.78%. It beats every single base model — 0.2014 versus 0.2033 for the best one — with a confidence interval that excludes zero, in 7 of 8 seasons.

---

## 7. Benchmark — the market (4:55–5:35)
*(Slide 7)*

> The benchmark is **Bet365 pre-match odds**, converted into implied probabilities by removing the bookmaker's margin with proportional normalisation. They are complete for every development and every test season, and they are never features.
>
> On the final test, **Bet365 scores 0.1966 RPS**. Our ensemble scores 0.2014. The gap is **+0.0048, and the 95% interval excludes zero** — so we report it honestly: the market is still better than us, in 7 of 8 seasons. We also cross-check against **Pinnacle** as a secondary benchmark and closing/market-average odds from 2019/20 onward, comparing only on the matches every method covers.
>
> That gap is the result, not a failure: it quantifies exactly how much information odds carry that results and shots do not.

---

## 8. Close (5:35–6:05)

> To sum up: 26 seasons from football-data.co.uk, strict date-earlier-than-D features, five diverse models averaged into a probabilistic forecast, best-guess result by argmax, benchmarked against the market — all reproducible, 93 tests passing, a locked one-shot final test, and a live Streamlit dashboard tracking this season's predictions before kickoff.
>
> Thank you — happy to take questions.

---

## Cheat sheet — if asked

| Question | Answer |
|---|---|
| Which site? | football-data.co.uk, `E0.csv`, seasons 2000/01–2025/26 |
| Data size | 9,880 matches, 26 seasons, 46 canonical clubs, 0 nulls in core + shots |
| Splits | tune 2008/09–2012/13 · dev 2013/14–2017/18 (1,900) · final 2018/19–2025/26 (3,040) |
| Elo tuned | K = 10, home advantage 0, season regression 0.2, start 1500, ordered logit |
| Dixon-Coles | log λ_home = γ + a_home − d_away; log λ_away = a_away − d_home; rho corrects 0-0, 1-0, 0-1, 1-1; matrix up to 10 goals |
| Chosen kernel | Dixon-Coles `exp_h1` (1-season half-life); ML models `full_uniform` |
| Shots features | HS, AS, HST, AST → rolling 5/10, venue rolls, against, home−away diffs (100 features; ML only) |
| Pick a result | argmax of `[pH, pD, pA]` → accuracy 53.78%, macro-F1 0.3944 |
| Headline | simple_average ensemble, uncalibrated: RPS 0.2014, LogLoss 0.9744 |
| Benchmark | Bet365 implied: RPS 0.1966; gap +0.00480, 95% CI [+0.00324, +0.00638] |
| Baseline | expanding class frequency RPS 0.2350 |
| Best single model | Elo 0.2033 (statistical), Logistic Regression 0.2027 (ML) |
| Decay finding | frozen Dixon-Coles loses +0.00305 RPS for h ≥ 2; ML models show no parameter decay |
| Calibration | temperature scaling not retained (H6: +0.00013 log loss, CI spans zero) |
| Confidence | max_prob vs per-match RPS: Spearman −0.471 |
| Hypotheses | 13 pre-registered tests, 13 supported, 0 inconclusive, 0 contradicted |
| Reproducibility | seed 42 from `configs/seed.yaml`, 93 pytest tests, SHA-256 manifest |
