# Methodology

This document describes the technical methodology underlying the Optiqal Quality-Adjusted Life Year (QALY) framework for estimating health intervention impacts.

## Overview

Optiqal estimates the lifetime QALY gains from health interventions using a lifecycle simulation model with Monte Carlo uncertainty quantification. The framework incorporates:

1. CDC life tables adjusted for individual risk profiles
2. Pathway-specific hazard ratios (cardiovascular disease, cancer, other causes)
3. Evidence-calibrated confounding adjustment
4. Profile-specific intervention effect modifiers
5. Combination effects with overlap

## QALY Calculation Framework

### Lifecycle Integration

QALYs are calculated by integrating the discounted quality-weighted survival curve over the remaining lifetime:

$$
\text{QALY} = \sum_{t=0}^{T_{\max} - \text{age}_0} S(t) \times Q(t) \times D(t)
$$

where:
- $S(t)$ is the survival probability at time $t$ years from baseline
- $Q(t)$ is the quality-of-life weight at age $\text{age}_0 + t$
- $D(t) = (1 + r)^{-t}$ is the discount factor with rate $r$ (default 3% for QALYs)
- $T_{\max} = 99$ is the last age at which a year counts for an item. The web page's baseline
  goes on to 110, or ten years past today's age for someone older than 100

### Survival Probability

Survival at time $t$ is calculated recursively from age-specific mortality rates:

$$
S(t) = \prod_{i=0}^{t-1} \left(1 - q_{\text{age}_0 + i}\right)
$$

where $q_a$ is the person's chance of dying within a year at age $a$. It comes from the US
life table of 2024. [A person's own death rate](#a-persons-own-death-rate) explains
how weight, smoking, activity, diabetes, vascular history, blood pressure, non-HDL
cholesterol, kidney function, treatment and sleep change that chance.

### Quality-of-Life Weights

Age-specific quality weights $Q(t)$ come from the Medical Expenditure Panel Survey (MEPS), 2019
to 2022. The value at 95 has no survey behind it: it is our own choice. The [provenance
file](DATA_PROVENANCE.md#meps-quality-weights-sf-12--eq-5d) has the method.

| Age | Quality Weight |
|-----|----------------|
| 25  | 0.935          |
| 35  | 0.922          |
| 45  | 0.904          |
| 55  | 0.878          |
| 65  | 0.865          |
| 75  | 0.847          |
| 85  | 0.792          |
| 95  | 0.750          |

Values are linearly interpolated between age points. They stay the same below 25 and above 95.
The simulator draws one offset per person (standard deviation 0.117) and
keeps it across years, limiting quality to 0.1–1. The baseline page uses
the age curve and subtracts 0.092 for diabetes and 0.081 for hypertension.

### Discount Rate

Future QALYs are discounted at 3% annually in the default Optiqal configuration, matching the engine's reference-case default. Alternative rates from 0% to 10% are supported for sensitivity analysis.

## Pathway Decomposition

### The separate three-pathway calculator

`LifecycleModel.calculate` can combine three supplied hazard ratios using
these historical fractions. Their original label said CDC WONDER 2021, but
the [query and export are missing](DATA_PROVENANCE.md#cause-of-death-fractions).
Treat them as approximations. For example, the CVD fraction at 90 is 45%.
For survival, the [2024 death counts](DATA_PROVENANCE.md#vascular-death-counts)
put heart disease and stroke together at 35.28% of deaths for men at that age.

| Age | CVD  | Cancer | Other |
|-----|------|--------|-------|
| 40  | 0.20 | 0.25   | 0.55  |
| 50  | 0.25 | 0.35   | 0.40  |
| 60  | 0.30 | 0.35   | 0.35  |
| 70  | 0.35 | 0.30   | 0.35  |
| 80  | 0.40 | 0.20   | 0.40  |
| 90  | 0.45 | 0.12   | 0.43  |

The calculator weights the three hazard ratios by the fractions for that age,
multiplies the person's annual chance of dying by the result and caps it at 99%.

### Survival and attribution in the item simulator

For survival, the simulator applies an all-cause ratio to the whole death
rate. A vascular ratio changes only deaths from heart disease or stroke.
Both causes enter one survival curve, with the same 99% annual limit.
For a vascular ratio the reported CVD contribution uses the vascular deaths
prevented during treatment. Other causes include cancer.

For an all-cause ratio the simulator uses the older fractions only to
approximate how much of the effect to attribute to each pathway. It takes
the median adjusted hazard ratio $h$ (the first year for a changing stack)
and the mean fraction $\bar f$ for each pathway over the modeled ages.
The contributions are $\bar f(1-h^w)$ with assumed weights $w$ of 1.3 for
CVD, 0.8 for cancer and 0.6 for other deaths. When their sum is positive,
the simulator divides each by the sum. These shares have no effect on survival.

## Causal Inference: Confounding Adjustment

### Causal Fraction Model

Observational studies often overestimate causal effects due to healthy user bias and residual confounding. Optiqal adjusts hazard ratios using evidence-calibrated causal fractions:

$$
\log(\text{HR}_{\text{causal}}) = \theta \times \log(\text{HR}_{\text{obs}})
$$

where $\theta \in [0,1]$ is the causal fraction:
- $\theta = 1$: fully causal (no confounding)
- $\theta = 0$: fully spurious (entirely confounded)

### Beta Prior Distributions

The causal fraction $\theta$ is uncertain and varies by intervention category. Optiqal uses Beta distributions calibrated to RCT vs. observational discrepancies:

$$
\theta \sim \text{Beta}(\alpha, \beta)
$$

**Exercise interventions** (walking, moderate exercise):
- Prior: $\text{Beta}(1.2, 6.0)$
- Mean causal fraction: 17%
- 95% CI: [0.8%, 49.0%]
- **Rationale**: RCTs show minimal causal effect on mortality (Ballin et al., 2021, n=50,000). Finnish Twin Cohort study of identical twins discordant for physical activity found no mortality difference (2024). Mendelian randomization studies show null effects. Strong healthy user bias in observational studies.
- **Calibration sources**: Ballin et al. 2021 (RCT critical review, n=50,000); Finnish Twin Cohort 2024 (twin discordance); Mendelian randomization studies (null for mortality)

**Diet interventions** (Mediterranean diet):
- Prior: $\text{Beta}(3.0, 3.0)$
- Mean causal fraction: 50%
- 95% CI: [15%, 85%]
- **Rationale**: PREDIMED RCT confirms substantial causal effects on CVD (30% reduction, Estruch et al., 2018). Mendelian randomization supports causality (Larsson et al., 2020). Much stronger causal evidence than exercise.
- **Calibration sources**: PREDIMED Trial 2018 (RCT, n=7,447, 30% CVD reduction); Aune et al. 2016 (nut meta-analysis)

**Substance interventions** (smoking cessation, alcohol changes):
- Prior: $\text{Beta}(2.0, 4.0)$
- Mean causal fraction: 33%
- 95% CI: [6%, 68%]
- **Rationale**: Smoking cessation has strong RCT backing (~56% causal fraction, Taylor et al. 2014), but the alcohol J-curve is essentially entirely confounded (Mendelian randomization shows no benefit), so the pooled substance prior sits between them.
- **Calibration sources**: Taylor et al. 2014 (cessation RCTs); Stockwell et al. 2016 (alcohol J-curve as bias)

**Sleep interventions**:
- Prior: $\text{Beta}(1.5, 4.5)$
- Mean causal fraction: 25%
- 95% CI: [3%, 58%]
- **Rationale**: No RCTs for sleep duration and mortality. High reverse causation risk (illness affects sleep). CBT-I shows quality-of-life effects but mortality effects uncertain.
- **Calibration sources**: Cappuccio et al. 2010 (observational only); no mortality RCTs available

**Stress/meditation**:
- Prior: $\text{Beta}(1.2, 5.0)$
- Mean causal fraction: 19%
- 95% CI: [2%, 50%]
- **Rationale**: Meditation RCTs show much smaller effects than observational studies. Stress heavily confounded with SES and health behaviors.
- **Calibration sources**: Goyal et al. 2014 (meditation RCT meta-analysis); Khoury et al. 2015

**Medical interventions**:
- Prior: $\text{Beta}(2.5, 4.0)$
- Mean causal fraction: 38%
- 95% CI: [8%, 73%]
- **Rationale**: Even RCT-based drugs show observational inflation. Statins: HR 0.54 observational vs. 0.84 RCT (causal fraction ~28%, Danaei et al., 2012).
- **Calibration sources**: Danaei et al. 2012 (statin comparison); ARRIVE/ASPREE trials

**Social interventions**:
- Prior: $\text{Beta}(1.0, 5.5)$
- Mean causal fraction: 15%
- 95% CI: [1%, 42%]
- **Rationale**: Social relationships heavily confounded with SES, mental health, physical health. No RCT evidence possible for mortality.
- **Calibration sources**: Holt-Lunstad et al. 2010 (observational only)

**Other interventions**:
- Prior: $\text{Beta}(1.2, 4.8)$
- Mean causal fraction: 20%
- 95% CI: [2%, 50%]
- **Rationale**: Unknown intervention types use a conservative prior reflecting general observational bias in the calibration data.

### Monte Carlo Sampling

For each intervention, the framework samples from both the hazard ratio distribution and the causal fraction prior:

1. Sample $\text{HR}_{\text{obs}} \sim \text{LogNormal}(\mu, \sigma)$ from intervention definition
2. Sample $\theta \sim \text{Beta}(\alpha, \beta)$ from confounding prior
3. Calculate adjusted HR: $\text{HR}_{\text{causal}} = \exp(\theta \times \log(\text{HR}_{\text{obs}}))$
4. Integrate expected survival, quality and discounting with the adjusted HR, and the expected loss from any harms given that draw's harm parameters
5. Repeat 5,000-10,000 times to estimate median, mean, and credible intervals

This propagates both epistemic uncertainty (parameter uncertainty) and causal uncertainty (confounding) into final estimates. Each draw is an expectation given its parameters: it integrates the expected survival curve rather than sampling an age at death, and it carries the expected loss from a harmful event rather than a sampled occurrence (see [Harm events](#harm-events)). The draws therefore describe parameter uncertainty only, the convention of probabilistic sensitivity analysis. The benefit and harm probabilities and the intervals built from them do not mix in individual chance.

Note: the Beta parameters in this section are the live values in
`python/optiqal/data/priors.yaml`. That file is canonical; if the two ever
disagree, the registry wins and this document is stale.

### From randomized trials to an item's ratio of deaths

Where randomized trials have counted deaths, a catalog item takes its ratio from them by one
rule, with no threshold for significance. What the rule leaves out is listed below.

1. **The study's own ratio, with its interval.** The item takes the newest systematic review
   of randomized trials of the item that isn't limited to people with a disease, to an age
   group or to a product that the item isn't for, and that holds every trial of 10,000 people
   or more that counted deaths and was known when it searched. The newest is the one with the
   latest search, not the latest print. A review whose full text can't be read doesn't count,
   because nobody can check it. A review's other limits (size, length, language, outcomes) don't
   matter as long as it holds those trials, and the item's text names them. For the statin it must also give a ratio for each mmol/L less LDL. If the figure isn't
   in the abstract, it's taken from the paper, with its place (`POOLS_FROM_PAPERS` in
   `optiqal/study_differences.py`). An item without such a review takes its only large trial.
   The ratio counts on either side of 1, and whether or not the result is significant.

   **What counts as a systematic review:** one that searched more than one source and says how
   it chose its trials, or one by a collaboration that collects the data of every large trial,
   by methods agreed before the trials' results.
2. **The usual discount.** The corrections above apply to the log ratio, the same for more
   deaths as for fewer. The confounding prior stands for the study's own flaws. Aspirin's
   also stands for younger, healthy people.
3. **Other people or another dose.** Where the trials can't say whether their ratio holds for
   the item's people or dose, the log ratio is also multiplied by a share drawn evenly from 0
   to 1, one draw for each simulation. On average that's half. That's so if no large trial
   had people like them or a dose within a factor of 2, or if the pool mixed people in whom
   the effect should differ, by the way the item works, unless a comparison of them found no
   difference. A higher average age isn't a reason by itself: the model multiplies the person's
   own death rate, which goes by age and sex. The share is a judgment. It can't make an effect
   larger or turn it around.
4. **Only while it's taken.** The effect runs for the years in which the item is taken, like
   the risk of its harms and its cost, alone and next to other items. In the catalog finasteride is
   taken for 15 years, and the other items below for life. The 15 years are an assumption: the
   trial gives the ratio and not how long people take the drug.
5. **A single trial inside a pool changes no value.** The item's text gives its figures
   where they matter.

| Item | Study that carries the value | A share for other people or dose |
| --- | --- | --- |
| Finasteride 1.25 mg | The only large trial, PCPT: hazard ratio [1.02 (0.97 to 1.08)](https://pubmed.ncbi.nlm.nih.gov/23944298/) | Yes: the men were [55 or older and took 5 mg](https://pubmed.ncbi.nlm.nih.gov/12824459/) |
| Aspirin 81 mg | 14 pooled trials: risk ratio [0.97 (0.93 to 1.01)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10774080/), under "Other clinical events". Each trial had to report ischemic heart or vascular events, or major bleeding | No: the same dose in most trials, people without heart disease, and no difference by age, sex or diabetes was found |
| Omega-3, two items | 14 pooled trials: risk ratio [0.98 (0.95 to 1.02)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8850984/), in Figure 3A. Each had more than 1,000 people and had to count deaths, heart events, strokes or procedures to open arteries. Most of the people had heart disease or a high risk of it | No: the largest trial, VITAL, was in adults at usual risk, and [Cochrane](https://pmc.ncbi.nlm.nih.gov/articles/PMC7049091/) found no difference by heart disease or by dose |
| Vitamin D 2,000 IU | 15 pooled trials: risk ratio [0.96 (0.92 to 1.00)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11543226/), under "All-cause mortality". They ran for a year or more and looked at heart disease too. The largest, WHI, gave calcium as well | Yes: the effect may depend on the blood level, and the pool didn't compare by it. [Another review](https://pmc.ncbi.nlm.nih.gov/articles/PMC6689821/) found 0.95 (0.90 to 1.01) below 50 nmol/L and 1.04 (0.97 to 1.12) above |
| Rosuvastatin 5 mg | 28 pooled trials (CTT 2019): rate ratio [0.91 (0.88 to 0.93)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6429627/) for each mmol/L less LDL, after figure 4. Each had 1,000 people or more and was planned for two years or more. 5 mg takes off about 1.29 mmol/L, so 0.89 | No: the ratio was the same in people without vascular disease alone |

These are hazard, risk and rate ratios, each as its paper has it. The model multiplies the
yearly chance of dying by all of them alike. That's an approximation, most of all over many
years. The catalog holds the ratios and spreads to four decimals: rosuvastatin's are 0.8854 and
0.0182.

**The statin's pool holds more than the item's people.** It has trials in heart patients, in
heart failure and in dialysis. For people without vascular disease alone, the trialists' [pool of
2012](https://pubmed.ncbi.nlm.nih.gov/22607822/) has the same ratio with a wider interval, 0.91
(0.85 to 0.97). So the choice moves the spread and hardly the value: for a made-up healthy man
of 40 who never smoked it's 15.0 days with a standard deviation of 13.9, and with the older pool
15.2 with one of 26.5. The new pool tended to smaller reductions at higher ages, and less clearly so without
the trials in heart failure and dialysis.

**How far rosuvastatin 5 mg lowers LDL** has one figure for the public and the personal path:
39.1% (37.1 to 41.1), from the 9 placebo-controlled trials of that dose in the
[Cochrane review of 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC6463960/) (analysis 3.2, 762
people). The review's headline figure for the dose is 41.3% (40.7 to 42.0), and the model
doesn't use it: 16 of its 25 trials had no control group. An older review, [Law 2003](https://pmc.ncbi.nlm.nih.gov/articles/PMC162260/) (table 2),
has 38%. From an LDL of 3.3 mmol/L, 39.1% is 1.29 mmol/L.

**Two products, one effect.** Both omega-3 items have the one ratio of omega-3, and a
higher dose hasn't been shown to prevent more deaths. So they have one ratio and one prior,
and a stack with both counts the effect once.

**Large trials that point the other way.** Three pools hold one. For aspirin it's
[ASPREE](https://pubmed.ncbi.nlm.nih.gov/30221595/), in people of about 70 and older: 1.14
(1.01 to 1.29). Its authors didn't expect that and ask for caution, and over a [longer
follow-up](https://pubmed.ncbi.nlm.nih.gov/41043446/) it was 1.06 (0.99 to 1.14). For omega-3
it's [VITAL](https://pubmed.ncbi.nlm.nih.gov/30415637/): 1.02 (0.90 to 1.15). For vitamin D
it's [D-Health](https://pubmed.ncbi.nlm.nih.gov/35026158/), in Australians of 60 and older:
1.04 (0.93 to 1.18).

**Other recent reviews, and why the model doesn't take them:**

- **Omega-3.** An [overview of 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10334139/), 0.98
  (0.94 to 1.02), searched one database. One of
  [2022](https://pubmed.ncbi.nlm.nih.gov/36103100/) we couldn't read in full. One of
  [2023](https://pubmed.ncbi.nlm.nih.gov/39076869/) lacks VITAL, and one of
  [2024](https://pubmed.ncbi.nlm.nih.gov/39639295/) is of prescription products alone. Another of
  [2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9333496/), 0.97 (0.92 to 1.03), came out later
  than the one the model takes, but searched only up to September 2020. One of
  [2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8413259/), 0.97 (0.93 to 1.02), searched up to
  June 2021, and the model's up to October 2021. With that 0.97, a made-up healthy man of 40
  who never smoked would get 10.9 days from cod liver oil instead of 8.5.
- **Vitamin D.** Reviews of [2025](https://pubmed.ncbi.nlm.nih.gov/40685646/) and
  [2026](https://pubmed.ncbi.nlm.nih.gov/41183312/) give no ratio for deaths from any cause in
  their abstracts, and we couldn't read them in full.
- **Statins.** The [review for the US task force](https://pubmed.ncbi.nlm.nih.gov/35997724/) of
  2022, 0.92 (0.87 to 0.98), and [another](https://pmc.ncbi.nlm.nih.gov/articles/PMC8922205/) of
  2022, 0.91 (0.86 to 0.95), have ratios for statins as given and none for each mmol/L less LDL.
  So they can't say what 5 mg does. One of [2026](https://pubmed.ncbi.nlm.nih.gov/42068528/) we
  couldn't read in full, and its abstract has no deaths from any cause.
- **Aspirin.** A [Cochrane review of 2026](https://pubmed.ncbi.nlm.nih.gov/41919561/) is about
  bowel cancer and doesn't list deaths from any cause among its outcomes.
- **Finasteride.** [Two](https://pubmed.ncbi.nlm.nih.gov/32314009/)
  [reviews](https://pubmed.ncbi.nlm.nih.gov/32745485/) mix it with dutasteride, and trials with
  cohorts.

**What the rule leaves out:**

- **Three items** take a ratio of heart events as one of deaths: semaglutide, empagliflozin and
  cocoa flavanols.
- **53 items** claim an effect on deaths and cite no study of deaths (`NO_STUDY_OF_DEATHS`).
- **Two items** rest on a cohort: tadalafil and strength training (`CLAIMS_FROM_COHORTS`). They
  may claim less than it found, for example because the people who took the drug were
  healthier, and never more, or the other way.
- **Items with none of these** have no effect on deaths at all, whatever cohorts they cite. The
  cohorts of vitamin K2 and magnesium citrate are of food, where the item is a capsule.
- **Five exercise items** count their quality of life for 12 years, and their effect on deaths
  and their cost for life. A sixth, easy cardio (zone 2), has no effect on deaths.

Tests hold this. They fail if an item's ratio or spread isn't the one that its marked study
gives, and no written reason changes that. They also fail if an item outside these lists claims
an effect on deaths without a study of deaths from any cause. Every other ratio that an item
cites needs a reason for the difference, in `optiqal/study_differences.py`. The list
`optiqal/data/ratchets/known_judgment_atoms.yaml` shows both numbers with it. A reason that is
missing, empty or left over fails too.

The rule is for the catalog. A personal run scales the ratio of vitamin D to the person's
measured blood level, and that of omega-3 to the blood fats. Without a measured level, vitamin D
keeps the catalog's ratio and its share. A few other items have a personal ratio of their own.

**The statin's deaths still differ between the two paths.** The public path takes its ratio for
deaths from any cause, 0.89, with the usual discount. A personal run values its fall in LDL
instead, by a ratio for vascular deaths and one for heart attacks
([below](#cholesterol-and-blood-pressure-items)). The ratio for all deaths doesn't come on top of
that.

## Quality-of-Life Evidence Guarding

Mortality effects have always passed through the guard stack above, but most
of the modeled protocol value flows through quality-of-life overlays (symptom
relief, wellbeing, sleep quality). These claims now pass through a parallel
guard (`optiqal/qol_evidence.py`), composed on the claimed annual effect:

$$
\text{QALY}_{\text{effective}} = \text{QALY}_{\text{claimed}} \times (1 - s) \times \theta
$$

1. **Study-quality shrinkage** $s$: reporting/publication inflation for
   patient-reported endpoints, tiered from 10% (objective-endpoint RCTs) to
   70% (mechanistic or self-experiment only). Subjective endpoints get
   harsher weak-end tiers than the mortality table because they are easier to
   p-hack and selectively report.
2. **Transport prior** $\theta \sim \text{Beta}(\alpha, \beta)$: the fraction
   of the claimed benefit expected to survive placebo/expectancy stripping and
   transport to an already-healthy, already-treated user. Category priors are
   calibrated to published placebo-adjusted versus open-label discrepancies
   (e.g. placebo response averages roughly two-thirds of drug response for
   subjective insomnia outcomes, Winkler & Rief 2015; commercial adaptogen
   trials shrink in better designs, Speers 2021; sham-controlled CPAP trials
   show roughly halved subjective gains versus open-label, Jenkinson 1999).

Two anchor modes prevent double-shrinking:

- **authored_shaded**: the authored mean already embeds a private severity
  judgment, so only study-quality shrinkage plus a mild residual-optimism
  prior ($\text{Beta}(6, 2)$, mean 75%) applies. Re-anchoring such an item to
  a published placebo-adjusted delta requires a user severity input.
- **published_delta**: the claim is a published delta or is applied to a
  measured personal burden, so the full category transport prior applies.
  Sleep-relief fractions use this mode: personal severity is measured
  (wearables plus a home sleep study), making the relief fraction a pure
  evidence claim. Guarded relief feeds **both** the sleep-QoL leg and the
  sleep-derived mortality hazard multiplier, closing a previous bypass where
  relief-derived mortality benefit skipped every evidence adjustment.

**Harms** are labelled by where their size comes from, in
`optiqal/harm_annotations.py`. A harm whose size comes from a primary source
counts in full. One without such a source counts at 67.5% of its size: what an
authored benefit keeps when its evidence is the best kind (90% after
study-quality shrinkage, times the 75% mean of the authored_shaded prior). The
share is the same for every item and applies to direct harms, stack rules and
quality-of-life losses alike. The exception is a "registered" harm: how often it
happens has a source, and the size of its loss is a stated range that starts from zero.
Such a harm counts in full, and its draws come from that range. The two are the statin's
new diabetes and muscle symptoms on the personal path.

Any other harm without a source is a guess, and its draws show it. In each draw the loss
lies between nothing and twice the share that counts, any size as likely as any
other, whatever spread its author gave it. So the mean is 67.5% of what the author
wrote, while the harm may hardly exist or may cost up to 1.35 times as much. That
spread is a judgment too. Event probabilities keep their own values. One draw covers
one harm: a direct harm, a stack rule, or all of an item's quality-of-life losses
together. Its random numbers go by the harm's name, so they move no other draw, and
a stack rule has the same ones whichever item carries it.

Overlap between items and the cap on a stack's gains shrink gains only. A harm
that several items share is charged once for the stack, not once for each item.
Several doses of one exposure count at the highest dose alone.

Per-item annotations of gains, with study quality, category, and rationale, live
in `optiqal/qol_annotations.py`. Tests fail if a catalog item or a ground-up
spec claims a quality-of-life gain without an annotation, or a direct harm, a
stack rule or a quality-of-life loss without a label.

### Predeclared range freeze

Per-item predeclared total-QALY ranges are frozen in
`optiqal/data/predeclared_ranges_v1.json` (stamped 2026-08-07, pre-guard).
The pipeline reports items outside their frozen range and any ranges edited
since the freeze, and the ranges are deliberately **not** rewritten to match
guarded outputs — a claim landing below its pre-guard authored expectation is
information, not an error to be tuned away.

## Baseline Mortality Adjustments by Profile

### A person's own death rate

The US life table of 2024 gives the chance $q$ of dying this year for people
of the same sex and age. Heart disease and stroke account for a share $v$ of
those deaths. A person has two ratios, $y$ for vascular deaths and $x$ for
all others. Before sleep and the yearly limit, the two chances are

$$
q v \frac{y}{\bar y} \qquad\text{and}\qquad q(1-v) \frac{x}{\bar x}.
$$

Both averages start with the same [reference people](DATA_PROVENANCE.md#reference-people)
of the person's sex and starting age. Each year we weight them by their chance
of still being alive. A death from either cause removes someone from both averages.
If the chances add to more than 99%, we cut both in the same proportion. We
solve for the two divisors together so the others make up the shortfall for
each cause. Over the reference people, before sleep, both parts then average
the life table's in every year. We test both sexes from every starting age
25 through 95, through age 110.

### What goes into the ratios

At age $a$, write $t=(a-70)/10$ and $g=1-0.3(\min(90,\max(50,a))-65)/10$.
Let $C$ mean known vascular disease and $D$ diabetes, each 1 for yes and 0 for no.
The activity ratio $A$ is 1.40, 1.15, 1 or 0.90 from least to most active.
The score for vascular deaths is

$$
y=A\,M\,\exp\left[g\left(
0.833 I_{\rm current}+0.089 I_{\rm former}+0.850 D
+0.328 P+0.044 L+0.629 K\right)+C(1.027-0.183t)\right].
$$

- $P$ counts each 20 mm Hg of systolic pressure above 110.
- $L$ is non-HDL cholesterol in mmol/L minus 3.5. We take total minus HDL,
  or LDL plus a fifth of triglycerides if total or HDL is missing, in mg/dL, then
  multiply by 0.02586. If total is missing but HDL is known, we add HDL
  to that estimate and apply the same limits to total and HDL as for a
  measured panel. Without HDL the possible difference spans 30–300 mg/dL,
  so we limit the estimate to that range. With too little information the
  level is unknown.
  HDL has no separate term. It came out in the wrong direction and we refitted without it.
- $K$ counts each 15 units of kidney function (eGFR) below 60, down to 15.
- $M$ keeps the benefit of treatment in the reference people. We add 15 mm Hg
  to treated pressure, divide treated total cholesterol by 0.8, then multiply
  the score by $0.95^3$ and by 0.85 per mmol/L restored, respectively.
  Before restoration we limit systolic pressure to 90–200 mm Hg, total
  cholesterol to 130–320 mg/dL, HDL to 20–100 mg/dL and eGFR to 15–140.
  These are the limits used for the fit.

We start from the person without the items we are valuing. We add back
the estimated falls from items in use. With total and HDL but no measured
LDL, we estimate the fall at the same reference LDL as the item model.
With a known item list and no non-HDL measurement we borrow untreated
levels from the survey. The survey participants keep their treatment
benefit in the population average. The simple form asks for no item list
and averages over those treatments. When the Python analyzer or the frontier
knows of a current statin, it removes the average benefit before valuing the
current stack and each change to it. A proposed statin alone leaves the average
in place.

A prescribed pressure drug stays in use. We restore 15 mm Hg to measured
pressure and keep its factor of $0.95^3$ in the starting risk. When the
readings are normal, only treatment can explain hypertension under our
definition. For high readings without a medication answer we assume no
drug correction. We accept directly supplied levels without further
restoration. We accept declarations of 90–235 mm Hg, 0–600 mg/dL non-HDL
and 15–140 for eGFR. Adding back treatment can take a measured level above
the limit for a declaration. An item's benefit comes
from trials. The difference between two scores cannot tell us that benefit.

For other deaths $x$ is the product of the weight, smoking and activity ratios
below, times $1.33^D (1.48 \times 0.91^t)^C$. The two terms for disease history
continue to change outside ages 50 to 90.

### When answers are missing

With only age and sex we use the life table. Knowing the person's cholesterol
treatment counts as an answer even when every other answer is missing.
With any answer we take survey participants who share the known answers
and put the person's own levels in place of theirs. We average their chances each year among those still alive. With
everything known, all give the same rate. The personal path leaves vascular
history open unless told. The form and the frontier assume no previous
vascular disease. The form does not ask about it and advises people with
heart disease or a past stroke against using it. A no to current smoking includes
former smokers. The form gets levels of pressure, cholesterol and kidney
function from the people it matches.

We need an effective count of 100, the square of the sum of weights divided
by the sum of their squares. Below that we drop weight class from the match,
then activity, then smoking, stopping as soon as possible. We keep pressure
status, diabetes and history even if the count stays below 100. The person's
own answers always set the ratios.

Someone who doesn't smoke now never smoked or stopped. We count both, in the
proportions among the non-smokers who match, and match each part on all its
answers. That one match leaves out pressure status and diabetes. With them it
can rest on very few people, and the share of former smokers would jump between
a yes and a no. Without a sleep adjustment each worse answer on the form
(smoking, diabetes or high blood pressure) raises the chance of dying in the
first year, at every age from 20 to 95 and for every weight and activity. The
99% limit can turn that order around for the oldest people with several risks
and poor sleep. Later years can differ too, because those at higher risk die first.

We take the shares of missing clinical answers from one match on the
available answers. For several missing answers we count their combinations
together. Each combination gets the rates it would get if stated directly.
A rare combination may need more survey people to estimate those rates.
Widening that search leaves its original share unchanged. Each group then
loses its own deaths each year. A stated pressure probability takes precedence
over the survey shares for pressure. The personal protocol also uses a
national age and sex estimate when readings and answers leave status open,
conditioning it on normal readings or absence of medication when known.
Taking a pressure drug establishes hypertension. A conflicting declaration
raises an error. A declared probability of zero or one settles the question.
We classify readings before rounding them for display.

Here is how often we widened the match, weighted by survey prevalence in the
form's population. The last columns compare the form's first-year chances with
those of the same people without known disease using all their measurements.
This separates the error from excluding people with known disease.

| Age | Men widened | Women widened | Vascular ratio, men / women | Other ratio, men / women |
| --- | ---: | ---: | --- | --- |
| 25 | 78.8% | 78.9% | 1.0092 / 0.9940 | 0.9965 / 0.9983 |
| 40 | 100% | 100% | 0.9886 / 0.9981 | 0.9992 / 0.9995 |
| 60 | 100% | 100% | 1.0098 / 1.0017 | 0.9991 / 1.0011 |
| 80 | 100% | 100% | 0.9983 / 0.9975 | 0.9977 / 0.9996 |

At 80 the effective count still fell short of 100 for 43.5% of men and
32.4% of women after dropping all three answers. Following each of these
eight cohorts through age 110, the largest relative gap for vascular deaths
was 3.00% below the full survey rate (women starting at 80, at 110). For
other deaths it was 2.05% above (men starting at 80, at 109). These are
gaps for averages. They give no bound on the error for one person.

With a probability of hypertension we start with both groups in that proportion.
In the simulations that draw pressure status, the same draw chooses the person's
death rates, heart attack rate, risk group and the item's effect on pressure.
We restore pressure separately under each status, using the effect of each
item already in use at that status. When ordering gains and harms across
simulations, we keep each loss with its pressure group.

Semaglutide uses an approximation. We average the effects for the two
pressure groups, including the effect on the log hazard ratio, and apply
them to the mixed death rates. This can differ from averaging the two
groups' final gains because both starting risk and benefit depend on
pressure.

### How the score was checked

We fitted the score on NHANES 1999–2010, ages 30–84, with deaths linked
through 2019 (21,567 people and 1,592 vascular deaths). We chose the form by
leaving out one survey round at a time. The penalty was 50. The age slope
0.3 was the end of the grid tried. Below 50 no separate pattern is fitted to
deaths there. The common terms use the age-50 value. The data include younger
adults in the pooled fit.

The first three rules used NHANES III (1988–1994) and 2011–2016, ages
30–79. These samples had already been used to assess the previous model and
a comparator. No form was chosen on them. PREVENT is omitted because its
terms do not allow use here. The program for these checks will come in a
separate pull request.

These checks assessed relative risk in groups. The log scores used a
level fitted separately by sample and sex. The checks did not validate
an individual's absolute risk, the borrowing of missing measurements or
the value of any item.

1. The vascular log score had to improve in both samples and by more than two
   standard errors together. The gains per 1,000 people were 12.6 (SE 1.6)
   and 2.4 (0.9), together 7.4 (0.9).
2. The gain had to reach 80% of the comparator's gain. It reached 107%.
3. After setting the overall level, observed deaths divided by expected deaths
   had to move closer to 1 and lie between 0.8 and 1.25. For smokers this
   moved from 0.86 to 0.92 and for known disease from 2.33 to 1.07. These
   ratios measure group calibration. The checks did not measure how well
   the score ranks smokers against one another.
4. In a final check on NHANES 2017–2018 neither measure could be clearly
   worse. The ratio of observed to expected vascular deaths was 0.52
   against 0.54 and the score change was −0.9 (SE 1.3). This passed
   with only **10 vascular deaths**. That cannot confirm the score.

Against the historical US life tables used in the checks, the ratio of
observed to expected vascular deaths in NHANES was 0.81 in 2011–2016 and
0.52 in 2017–2018. For other deaths the ratios were 0.84 and 0.68.
NHANES leaves out people in institutions. The US life table sets the level
in the calculator. Cholesterol hardly changes the
score at 65 (ratio 1.05 per mmol/L, log coefficient SE 0.033). Among older
people low cholesterol can go with illness. This association says little
about lowering LDL. The trials give 0.85 per mmol/L lower LDL.

### Sleep and the end of the table

- Poor sleep raises the starting rates for the baseline page, single items,
  the overlap of sleep benefits and the combined simulation of cholesterol
  and pressure effects. Generic interaction penalties use survival without
  the sleep adjustment. For sex "other" the page mixes men and women while
  items use male rates.
- The ratio for poor sleep isn't divided by an average. For sleep hours alone the
  average in the survey is between 1.01 and 1.02 (the [provenance
  file](DATA_PROVENANCE.md#reference-people) says how we worked it out).
  For the other signs of poor sleep it isn't known. So people of whom we know only the hours
  are on average one or two percent above the table.
- From 100 on the table's chance stays the same: 0.40 for men and 0.36 for women. With it the
  years left at 100 are those of the table (2.02 and 2.28) if the year of death counts half.
  The web page counts in full every year that a person starts. So the years left that it shows
  are about half a year too high, at every age. Item mortality simulations stop
  after age 99, so a person starting at 100 can have years left on the page and
  no modeled survival gain from an item.

Multiplying the risks may give too high a rate to someone with several at once. For
other deaths that concerns the three lifestyle ratios. For vascular deaths several severe
conditions together give rates nobody should believe, above all under 60. An example
is a moderately active man of 45 of normal weight who smokes and has diabetes and known
vascular disease. He takes a pressure drug and has 175 mm Hg before treatment, 130 mg/dL
non-HDL cholesterol and an eGFR of 15. He gets a 43% chance of a vascular death in the
first year and 1.6 years left, counting half of the year of death. If he never smoked and
his eGFR is 30, it is 5% and about 10 years. Only
the personal path can reach such values.

### BMI Relative Risks

**Source**: Global BMI Mortality Collaboration, 2016 (Lancet)

| BMI Category       | BMI Range | Relative Risk | 95% CI        |
|--------------------|-----------|---------------|---------------|
| Normal             | under 25  | 1.00          | Reference     |
| Overweight         | 25-30     | 1.11          | 1.10-1.11     |
| Obese              | 30-35     | 1.44          | 1.41-1.47     |
| Severely obese     | 35+       | 2.06          | our own choice |

The reference of the source is 18.5 to 25. The model has no ratio for people under 18.5
and counts them as normal. The source has two groups above 35: 1.92 (1.86-1.98) from 35 to
40, and 2.71 (2.55-2.86) from 40 to 60. One value for both, 2.06, is our own choice.

### Smoking Relative Risks

**Source**: Jha et al. 2013 (NEJM) for smokers. Where the model's ratio for people who stopped
came from isn't recorded. It matches that of Gellert et al. 2012.

| Smoking Status | Relative Risk | Value in the study                                    |
|----------------|---------------|-------------------------------------------------------|
| Never          | 1.00          | Reference                                             |
| Former         | 1.34          | 1.34 (1.28-1.40), people of 60 and older              |
| Current        | 2.80          | men 2.8 (99% CI 2.4-3.1), women 3.0 (99% CI 2.7-3.3)  |

One ratio for both sexes and all ages is our own choice. So is using the ratio for people who
stopped at every age, and whenever they stopped.

### Physical Activity Relative Risks

**Source**: our own choice, with Lear et al. 2017 (PURE study) and Ekelund et al. 2016 in view

| Activity Level | Relative Risk | Minutes of activity a week     |
|----------------|---------------|--------------------------------|
| Sedentary      | 1.40          | None                           |
| Light          | 1.15          | Under 150                      |
| Moderate       | 1.00          | 150 to 300                     |
| Active         | 0.90          | 300 or more                    |

Neither study has these four groups. In Lear, people with 150 to 750 minutes had 0.80 times
(0.74-0.87) the death rate of those with fewer, and people with more than 750 minutes 0.65
times (0.60-0.71). In Ekelund, the least active had 1.27 times (1.22-1.31) the rate of the most
active if both sat under four hours a day, and 1.59 times (1.52-1.66) if they themselves sat
over eight. We don't ask how long someone sits. "Sedentary" only means no activity in leisure
or in getting about.

### Profile Grid

The precomputation system uses a factorial grid of profiles:

- **Ages**: 25, 30, 35, ..., 80 (12 points)
- **Sex**: male, female (2)
- **BMI categories**: normal, overweight, obese, severely_obese (4)
- **Smoking status**: never, former, current (3)
- **Diabetes**: no, yes (2)
- **Hypertension**: no, yes (2)
- **Activity level**: light (default; varies via effect modifiers)

Total: 12 × 2 × 4 × 3 × 2 × 2 = **1,152 profiles** per intervention.

## Intervention Effect Modifiers

Effect modifiers adjust intervention effectiveness based on baseline characteristics. The adjusted hazard ratio is:

$$
\log(\text{HR}_{\text{modified}}) = m(\text{profile}) \times \log(\text{HR}_{\text{base}})
$$

where $m(\text{profile})$ is a multiplicative modifier:
- $m > 1$: intervention more effective (HR moves further from 1)
- $m < 1$: diminishing returns (HR moves closer to 1)

### Exercise Interventions

**Activity level modifiers** (baseline dependency):

| Baseline Activity | Modifier | Rationale                                          |
|-------------------|----------|---------------------------------------------------|
| Sedentary         | 1.20     | Largest gains from starting exercise              |
| Light             | 1.00     | Baseline effect                                   |
| Moderate          | 0.60     | Already meeting guidelines, smaller marginal gain |
| Active            | 0.30     | Already exceeding guidelines, minimal benefit     |

**Source**: Ekelund et al. 2016; Kodama et al. 2009

**Obesity modifier**: +15% effect for obese/severely obese (larger metabolic improvements)

**Age modifier**: -10% effect for age >70 (smaller mortality effect, though functional benefits remain)

**Hypertension modifier**: +10% effect for hypertensive individuals (larger BP reduction from exercise)

### Diet Interventions

**Obesity modifier**: +20% effect for obese/severely obese (greater room for metabolic improvement)

**Diabetes modifier**: +15% effect for diabetics (larger metabolic improvements)

**Hypertension modifier**: +10% effect for hypertensives (DASH/Mediterranean patterns reduce BP)

**Source**: Estruch et al. 2018 (PREDIMED); Grosso et al. 2017

### Smoking Cessation

**Age-dependent effectiveness** (younger quitters benefit more):

| Quit Age | Modifier | Rationale                                |
|----------|----------|------------------------------------------|
| <35      | 1.30     | Nearly eliminate excess mortality risk   |
| 35-44    | 1.15     | Large benefit                            |
| 45-54    | 1.00     | Baseline                                 |
| 55-64    | 0.85     | Moderate benefit                         |
| 65+      | 0.70     | Still beneficial but reduced             |

**Source**: Doll et al. 2004 (British Doctors Study); Jha et al. 2013

### Supplement Interventions

**Modifier for poor baseline health**: +20% effect for sedentary + obese individuals (more likely to have nutritional deficiencies)

### Stress/Sleep Interventions

**Sedentary modifier**: +10-15% effect (worse baseline sleep/stress management)

## Cholesterol and Blood-Pressure Items

In the personal protocol the statin, garlic, cocoa, magnesium and green tea extract
(EGCG) are valued by what trials found they do to LDL cholesterol and systolic blood
pressure (`optiqal/cardiometabolic.py`). They have no hazard ratio of their own, and
no confounding prior, because four things come from randomized trials: the effects on
LDL, on pressure, on vascular deaths and on heart attacks. How many people die, get
diabetes or have a heart attack, and what a heart attack costs, come from death counts,
surveys and the control groups of the trials. The public catalog still gives these
items a ratio for deaths from any cause.

| Item | LDL cholesterol | Systolic pressure with hypertension | Without |
| --- | --- | --- | --- |
| Rosuvastatin 5 mg | −39.1% (SD 3 points) | | |
| Garlic, LDL above 130 mg/dL | −8.09 mg/dL (−14.29 to −1.88) | −8.7 mm Hg (−10.9 to −6.5) | −1.5 mm Hg (−3.4 to 0.4) |
| Garlic, LDL of 130 mg/dL or less | +0.48 mg/dL (−7.83 to 8.79) | the same | the same |
| Cocoa flavanols | −5.90 mg/dL (−10.47 to −1.32) | −4.00 mm Hg (−6.71 to −1.30) | −0.65 mm Hg (−2.13 to 0.84) |
| Magnesium, 365 mg or more | | −2.96 mm Hg (−5.53 to −0.38) | −0.59 mm Hg (−1.54 to 0.37) |
| EGCG | −4.55 mg/dL (−6.31 to −2.80) | | |

Where a paper prints the figure of a group, the model takes it with its interval,
whether it is significant or not and whichever way it points. Garlic's LDL figures are
corrected, below. There are two groups for pressure, with and without hypertension. For
cocoa the source has a third one in between, with a fall of 2.43 mm Hg (−0.17 to 5.02).
The model counts hypertension from 130/80, so those people get the 4.00 of the group
with it. A smaller magnesium dose gets its part of 365 mg, the median dose of the
trials. The doses of several magnesium items add up, and together they get the whole
fall at most.

**Garlic and pressure.** Of the reviews we found with a figure for each group the model takes
the newest, Ried 2016. Its table 3 prints a fall of 8.7 ± 2.2 mm Hg with hypertension (10
comparisons, 440 people) and of 1.5 ± 1.9 without it (11 comparisons, 468 people), which
isn't significant. The model takes the ± as half of a 95% interval, though the table's
footnote calls it a standard error. For all trials the table has 5.1 ± 2.2, and figure 1
prints the same result as 5.07 (2.85 to 7.30). For hypertension, figure 3 has 8.35 (6.11 to
10.58), with one more trial arm. The paper prints no interval for people without
hypertension, so that one, 1.5 (−0.4 to 3.4), is inferred. Pooling the trials that figure 1
lists gives 1.45 (−0.40 to 3.30). The same table has Ried 2008 as 2.3 ± 2.3 for this group,
and that review prints 2.28 (−0.05 to 4.61), from six small trials. Reinhart 2008 found no
significant fall in people without raised pressure.

**Garlic and LDL.** Ried 2013 (table 4A) splits its trials by the average LDL they
started from. It prints −9.05 mg/dL (−15.19 to −2.91) above 130 mg/dL and +3.51 (−2.57
to 9.59) at or below it. The table counts 17 trials in the upper group, but figure 4 has
18 beside the 8 of the lower one. Of all sets of 8 trials only one gives the lower
group's figures, so the groups are known, and the 18 give the printed −9.05. The lower
group holds one trial, Gardner 2007, that took only people with an LDL of 130 to 190. It
has 46% of that group's weight. So the model counts it in the upper group, and pools the
figures that the paper prints for each trial in the paper's way (random effects,
DerSimonian and Laird). For the paper's own groups that gives the paper's own numbers.
For ours it gives −8.09 with 19 trials and +0.48 with 7. We read the abstracts of 22 of
the other 25 trials. Few say what LDL people started from, and none of those is in the
wrong group. The paper prints +7.00 for Gardner's aged extract, and that trial's
abstract has +0.2 against −3.9 with placebo, which is +4.1. With that the upper group
has −8.24 (−14.30 to −2.17). The model keeps the paper's figure.

Gardner 2007 is also evidence against garlic: in six months none of raw garlic, garlic
powder and aged extract lowered LDL in its 192 people. They could enter with 130 to 190
mg/dL. On average those on aged extract started from 136 and those on placebo from 139.

The change at 130 mg/dL is a step, because Ried 2013 doesn't say what its two groups
started from on average. It is a limit between trials, and whether it holds for a person
isn't known.

**Where the person starts.** A measured LDL already holds the effect of the items in use,
so their middle effect is divided out first. That assumes that the person took them when
it was measured. For a statin user measured at 70 mg/dL the model starts from 70 / 0.609 =
115 mg/dL. A missing LDL takes the US average, 116 mg/dL, and the output says so.
Items whose effects depend on the need for lipid treatment use this same
starting LDL. Triglycerides stay at their measured level because none of
these items has a modeled effect on them. A missing triglyceride level takes
110 mg/dL.

When hypertension status is unknown, each simulation of cholesterol and
pressure effects draws it once for all items in that group.

**From a fall to fewer deaths.** With $\Delta L$ the fall in LDL in mmol/L (38.67
mg/dL each) and $\Delta P$ the fall in systolic pressure in mm Hg, vascular deaths
change by

$$
\text{RR} = 0.85^{\Delta L} \times 0.95^{\Delta P / 5}.
$$

Only vascular deaths change. With $v(a)$ the person's own vascular share at age $a$
after comparing both causes with the reference population, the
death rate of each year is multiplied by $1 + v(a)\,(\text{RR} - 1)$.

**Non-fatal heart attacks.** Their yearly rate is 0.90 times the vascular death rate:
1.33% against 1.47% a year in the control groups of the statin trials. Those are all
participants, with and without vascular disease. Each mmol/L less LDL multiplies the rate
by 0.60 (99% interval 0.49 to 0.74) up to a vascular death rate of 0.3% a year, and by
0.73 (0.65 to 0.83) above it. The trials sorted people by their risk of a major vascular
event in five years, so that limit stands in for their groups. The group with the lowest
risk had 0.46, from 117 heart attacks. The model doesn't use that, which is the more
careful choice. Each 5 mm Hg multiplies the rate by 0.92, the trials' ratio for ischaemic
heart disease. Everyone who had a heart attack loses 0.108 QALYs in that year and in every
later one. That is the difference between people with and without heart disease in MEPS,
not adjusted for age or other illness, so it isn't a measured effect of a heart attack.

**The statin's harms.** The personal path charges two. New diabetes: 1.10 times (1.04
to 1.16) the US rate of 6.0 per 1,000 adults a year. That rate is multiplied by 0.51
when HbA1c is below 5.7% and by 2.48 from 5.7% up. Here the model counts an HbA1c from
6.5% up as diabetes, and leaves the harm out then. The death rate goes by a reported
diagnosis alone, as in the fit. Its yearly loss is drawn from 0 up to
the average loss with diabetes. Muscle symptoms: 1.8% of users once, in the first
year, for a loss of 0 to 0.01 QALYs. A stack that holds the statin already isn't charged
for them again. How often each happens comes from a source. The size of each loss is a
judgment that starts from zero, so the 67.5% share for unsourced harms is not taken as
well.

**The pressure slopes** are those of all participants, because the source found the effect
similar in people with and without earlier cardiovascular disease. For those without it
the death ratio per 5 mm Hg falls from 0.95 to 0.93, while the ratio used
for heart attacks rises from 0.92 to 0.95. That gives more protection against
death and less against heart attacks. The net change depends on the person.

**Several items at once** are valued by their combined change, simulation by simulation,
and that value counts once. What each item does besides comes on top, its harms too.
Changes in LDL are shares of the level without any of these items, and the shares
multiply. Falls in pressure add. So the order of the items makes no difference, and an
item changes LDL by the same share beside any others: none turns another one's fall into a
rise. At the middle of every effect the statin, cocoa and EGCG lower LDL at any level,
garlic lowers it above 130 mg/dL and raises it by 0.5 up to there, and garlic, cocoa and
magnesium lower pressure. A single simulation can go either way. When items stop at
different times, each year takes those that are in use then. These items take no part in
the `cardiometabolic_support` overlap pool.

**Beside other heart drugs** they add up in full. Aspirin, metformin, empagliflozin,
semaglutide and omega-3 keep their ratios for all deaths, and nothing is taken off for risk
that both kinds of item lower. That can count too much. A separate rough calculation, in
which the other drug acts on vascular deaths alone, put it at about 0.3 days for aspirin
beside a statin at age 40 and 0.8 at 60, at about two thirds of that for omega-3, and at up to
about 3.5 days for semaglutide in a man of 65 at high risk. Those numbers used an older model of death rates.

**Uncertainty.** Ratios are drawn on the log scale, and falls on their own scale, so an
uncertain effect can go either way. Items on the same slope share its draw. So an item
that another one covers in full, in every simulation, adds nothing to a stack's spread. A
small gain on average can still be very uncertain. At a low LDL, for example, a statin's
gain and its harms can nearly cancel, and both vary a lot.

**One rule for all.** No item gets credit from an outcome trial of its own. COSMOS, a
trial of a cocoa extract, found a hazard ratio of 0.90 (0.78 to 1.02) for cardiovascular
events, which was its primary outcome and not significant, and of 0.73 (0.54 to 0.98) for
cardiovascular deaths, a secondary one. The item's text says so, and the model uses
neither.

**What is left out, and which way it points.** Each direction holds if the rest is right.
How far the total is off for one person, and which way, isn't known.

- Non-fatal strokes and stent or bypass operations are left out. That makes these items
  worth less here.
- A fall counts in full from the first day. That makes them worth more: in 58 trials 1
  mmol/L less LDL cut coronary events by 11% in the first year, 24% in the second and 33%
  in the next three (Law 2003).
- The slopes are those of statins and of blood-pressure drugs. Whether a fall from a
  supplement does the same has not been shown, nor that these products, at these doses,
  keep up their effect for the 10 to 15 years that the model counts.
- The garlic and cocoa trials mean 140 mm Hg and more by hypertension. The model counts
  it from 130/80, and in people under treatment. For someone in between the falls may
  be smaller.
- The [vascular score](#what-goes-into-the-ratios) gives little weight to
  cholesterol. Missing measurements are drawn from survey peers, and widening
  a match can hide differences between people with the same clinical answers.

**Judgments.** These are ours and not from a source: the spread of the statin's LDL share
(1.0 points come from the interval of the trials, the rest stands for differences between
people), the correction of the two garlic groups in a published table, the use of their
limit of 130 mg/dL for a person, the lower of two levels when a measured LDL on garlic
fits both (125 can be 124.5 or 133 without it), the magnesium dose rule (the trials showed
no effect of the dose), the limit of 0.3% for the two heart attack ratios, the 5.7% cut
for HbA1c, and the sizes of the two harms.

Sources: LDL slopes and rates of heart attacks,
[CTT 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3437972/) and its appendix
(webfigures 3 and 8); pressure slopes,
[BPLTTC 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8102467/), figure 3; statin,
[Cochrane 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC6463960/), analysis 3.2,
[CTT 2024](https://pubmed.ncbi.nlm.nih.gov/38554713/),
[Benoit 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6557467/) and the
[US label](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=325a5d0e-9a72-4015-9fcd-1655fb504cee);
garlic, [Ried 2016](https://pubmed.ncbi.nlm.nih.gov/26764326/), table 3 and figures 1 and 3,
[Ried 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC2442048/), figure 3, and
[Reinhart 2008](https://pubmed.ncbi.nlm.nih.gov/19017826/) for pressure, and
[Ried 2013](https://pubmed.ncbi.nlm.nih.gov/23590705/), table 4A and figure 4, and
[Gardner 2007](https://pubmed.ncbi.nlm.nih.gov/17325296/) for LDL; cocoa,
[Cochrane 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC6478304/), analysis 2.1,
[Tokede 2011](https://pubmed.ncbi.nlm.nih.gov/21559039/) and
[COSMOS 2022](https://pubmed.ncbi.nlm.nih.gov/35294962/); magnesium,
[a meta-analysis of 38 trials](https://pmc.ncbi.nlm.nih.gov/articles/PMC12529988/), figure
4; EGCG, [a meta-analysis of green tea](https://pubmed.ncbi.nlm.nih.gov/32434539/);
vascular deaths, [CDC](https://data.cdc.gov/resource/ezfr-g6hf).

## Combination Effects

### Overlap Matrix

When combining multiple interventions, some pairs share mechanisms and exhibit less-than-additive effects. The overlap factor represents the fraction of the weaker intervention's effect retained when the stronger one is already applied:

$$
\log(\text{HR}_{\text{combined}}) = \log(\text{HR}_1) + \sum_{i=2}^{n} O_{1...i-1,i} \times \log(\text{HR}_i)
$$

where $O_{1...i-1,i} \in [0,1]$ is the cumulative overlap factor. The interventions are taken from the strongest to the weakest, whatever order they are given in, and the factor covers the stronger ones that lower mortality. An intervention that raises mortality keeps its whole effect ($O = 1$).

**Key overlap relationships**:

| Intervention A           | Intervention B           | Overlap Factor | Rationale                              |
|--------------------------|--------------------------|----------------|----------------------------------------|
| Walking                  | Moderate exercise        | 0.40           | Walking is subset of moderate exercise |
| Walking                  | Strength training        | 0.80           | Different mechanisms (cardio vs. muscle)|
| Moderate exercise        | Strength training        | 0.70           | Some overlap in fitness benefits       |
| Mediterranean diet       | Fish oil supplement      | 0.50           | Mediterranean diet includes fish       |
| Meditation               | Sleep optimization       | 0.80           | Both affect stress, some overlap       |
| Exercise (moderate)      | Sleep optimization       | 0.85           | Exercise improves sleep                |

For pairs not in the matrix, the default overlap factor is 1.0 (fully additive).

The combined hazard ratio is capped at HR = 0.10 (maximum 90% mortality reduction).

Each member's effect on deaths and each risk of a harm last for the years in which that member
is taken. So finasteride's last for its 15 years, next to an item for life too. A lasting illness
that began in those years, such as atrial fibrillation, goes on costing health after them. Once a
member stops, overlap and the cap are those of the members who are left. A harm that several
members set off together lasts while they're all taken.

Two members that are products of one thing, such as the two omega-3 items, have one effect on
deaths, and a stack counts it once. It also counts one of their doses, the higher one. Both have
to be taken for the same years, and the model stops with an error if they aren't. Where the
model adds up items' own values instead, it takes the second one's part off again, whether it
is a gain or a loss.

In a personal run, a part that several items share has the same value in a simulation whichever
of them is taken. So cod liver oil changes no simulation beside the higher dose by more than
rounding, unless it sets off a rule such as the one on bleeding. For this, both omega-3 items use
the same random numbers. A simulation in which one has a high rhythm risk is then also one in
which the other has it.

**A chance of benefit or harm** is the share of simulations with a gain or a loss of more than a
billionth of a quality-adjusted year, which is 0.03 seconds. Less than that counts as no change,
be it the rounding of sums or an effect too small to matter. Every chance in the model goes by
this one rule (`chance_of_gain` in `optiqal/simulate.py`). So does the search for the best bedtime
stack: of two stacks that are worth the same by it, the cheaper one is better.

The order of the members changes nothing: a share for other people or another dose is drawn by
the item's name, and not by its place.

## Evidence Quality and Sources

### Intervention Definitions

Each intervention is defined in YAML format with:

1. **Mortality effect**: LogNormal distribution for hazard ratio
   - Example: `LogNormal(-0.18, 0.08)` for walking (median HR = 0.84, 95% CI: 0.72-0.97)

2. **Mechanism effects**: Changes in biomarkers/pathways
   - Blood pressure: `Normal(-4, 2)` mmHg
   - Insulin sensitivity: `Normal(15, 8)` %
   - Inflammation (CRP): `Normal(-15, 8)` %

3. **Evidence quality**: high, moderate, low, very-low

4. **Primary sources**: Citations to meta-analyses and RCTs

5. **Confounding prior**: Beta distribution for causal fraction

### Example: Mediterranean Diet

```yaml
mortality:
  hazard_ratio: LogNormal(-0.25, 0.10)
  # Median HR = 0.78, 95% CI: 0.64-0.95
  # Source: Sofi et al. 2014 (meta-analysis, n=1.5M)

confounding:
  prior:
    type: beta
    alpha: 3.0
    beta: 3.0
  # Mean causal fraction: 50%
  # Serves the diet category prior (PREDIMED 2018, Aune 2016)
```

### Example: Walking 30 Minutes Daily

```yaml
mortality:
  hazard_ratio: LogNormal(-0.18, 0.08)
  # Median HR = 0.84, 95% CI: 0.72-0.97
  # Source: Hamer & Chida 2008 (meta-analysis, n=460K)

confounding:
  prior:
    type: beta
    alpha: 1.2
    beta: 6.0
  # Mean causal fraction: 17%
  # Serves the exercise category prior (Ballin 2021, Finnish Twin Cohort 2024)
```

## Time Horizon and Temporal Effects

An intervention's declared mortality timing scales how much of its hazard-ratio effect applies at each time $\tau$ (years since starting). All three parameters default to 0, the full effect from the first day, so only declared timing changes results. Catalog items declare none; some packaged intervention definitions do.

### Onset delay

Some interventions have delayed benefits (e.g., smoking cessation takes years to fully reduce cancer risk). Before the onset delay $t_{\text{onset}}$ the hazard ratio is 1.

### Ramp-up period

After onset the effect grows linearly to its full size over the ramp-up period $t_{\text{ramp}}$. With effect fraction $f(\tau)$:

$$
f(\tau) = \begin{cases}
0 & \text{if } \tau < t_{\text{onset}} \\
\frac{\tau - t_{\text{onset}}}{t_{\text{ramp}}} & \text{if } t_{\text{onset}} \le \tau < t_{\text{onset}} + t_{\text{ramp}} \\
1 & \text{if } \tau \ge t_{\text{onset}} + t_{\text{ramp}}
\end{cases}
$$

### Decay rate

For interventions whose effect fades, the fraction is multiplied by $e^{-\lambda (\tau - t_{\text{onset}})}$ from onset on, where $\lambda$ is the decay rate. Most interventions assume $\lambda = 0$ (persistent effects).

### Annual integration

The model advances in whole years. In model year $t$ the hazard multiplier is

$$
1 + a_t \, \bar f_t \, (\text{HR} - 1), \qquad \bar f_t = \int_t^{t+1} f(\tau) \, d\tau,
$$

where $a_t$ is the adherence or active-duration exposure for that year and $\bar f_t$ is the exact average of the effect fraction over the year, from closed-form integrals. Costs, harms and quality-of-life effects follow $a_t$ alone. The intervention is paid for and taken from the start, whether or not its mortality effect has begun. An onset at or beyond the remaining horizon therefore gives no mortality benefit.

### Harm events

A harm can be an annual QALY loss while the intervention is active, a discrete event, or both. For an event with annual probability $p$ and QALY loss $L$, a person alive at the start of model year $t$ (survival $S_t$) has the event with chance $q_t = a_t \, p$, at most once per year. The loss is valued at the same start-of-year discount factor $d_t = (1+r)^{-t}$ that year-$t$ QALYs receive. When only the first event counts (the default), the expected loss is

$$
L \sum_t d_t \, S_t \, q_t \prod_{u<t} (1 - q_u),
$$

because a first event can only happen in a year that is still event-free. When the first $k$ events count, the product becomes the probability that fewer than $k$ events occurred in earlier years. Each Monte Carlo draw carries this expected loss given its sampled $p$, $L$ and survival curve. Stack-level interaction penalties use the same formula, evaluated once at each rule's mean $p$ and $L$ on the profile's baseline survival curve. In the draws of a stack, a rule that is a guess is spread around that value like any other guess (see [Quality-of-Life Evidence Guarding](#quality-of-life-evidence-guarding)).

A harm can also come with the start alone. Its event has one chance, in the first year, however long the item is taken, so the expected loss is $p \, L$. A person who already takes the item isn't charged for it. That is an assumption: that they have taken it for a while and don't have the harm. For one who started lately, or has the harm now, the value is too high. A stack that holds the item from the beginning therefore leaves it out. Dropping the item doesn't give it back, and starting again later costs it again. So for such an item a drop isn't the exact opposite of a later add. An item's value on its own is always that of a person who starts it. So is its part of the sum of the items' own values, and the report shows what a stack isn't charged as a line of its own.

The statin's muscle symptoms are such a harm on the personal path (see [Cholesterol and Blood-Pressure Items](#cholesterol-and-blood-pressure-items)). On the public path finasteride is the only item with one. Its [US label](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=6f904709-65aa-44ce-b144-b4c8a0416e36) reports a sexual side effect in the first year in 3.8% of men, against 2.1% on placebo. The model charges two losses, both at 0.11 a year, the gain that [Stolk 2000](https://pmc.ncbi.nlm.nih.gov/articles/PMC27357/) found from treating erectile dysfunction:

- **Side effects that go away**: a chance of 1.7% for a person who starts, lasting between 0 and 1 year. The label says that they went away in the men who stopped and in most of those who went on, but not when. The length is a judgment. The label's figure counts all sexual side effects of the first year, also those that will last. The model charges the lasting ones on top, so a few cases count twice in that year, for about 0.02 days.
- **Side effects that last**: a chance between 0 and 0.3%, for the years the drug is taken. That range is a chosen scenario, unsure in both directions. The label puts new cases of each of three side effects at 0.3% or less by the fifth year, among the men who were still in the study, and only 23 men on placebo entered that year. It doesn't say how many men have a side effect that goes on. It lists sexual dysfunction that went on after stopping, and depression, without a rate. With 0 to 0.9% instead, the item is worth about a day less over 15 years for a man of 40, and about two days less for life.

Neither harm has a source for every part of its size, so both count at 67.5%: on average 0.00063 QALYs once and 0.00011 QALYs a year. Nothing is charged for mood, or for side effects that go on after a person stops. The label is for 1 mg, and the item is 1.25 mg.

A harm can also be a lasting condition the intervention makes more likely, such as atrial fibrillation with omega-3. In each exposed year the relative risk multiplies the yearly onset rate for that age and sex, among people still free of the condition. Only the cases beyond the baseline rate are charged, and each costs a yearly QALY loss for the rest of life. Onset doesn't change survival. When a stack holds several items that are dose bands of one exposure, it is charged for the highest band it is in, not for their sum.

## Limitations

### Model Structure

1. **Multiplicative mortality assumption**: The model assumes risk factors combine multiplicatively, which may overestimate combined effects. Additive or intermediate models may be more accurate for some combinations.

2. **Attribution to causes**. The three-way breakdown of an all-cause effect depends on assumed weights and historical fractions. It gives only an approximate split.

3. **Life table limitations**. Age and sex set the population rates. The model divides deaths between people using lifestyle, clinical history, measurements and treatment, with an additional adjustment for sleep. Some lifestyle ratios exceed those seen in the survey's own follow-up. Several risks together may give too high a rate. Near the 99% limit, a large increase in other deaths can reduce the vascular share enough to lower the vascular death rate.

### Causal Inference

4. **Confounding priors**: Beta priors are calibrated to limited RCT vs. observational comparisons. Evidence continues to evolve (e.g., the Finnish Twin Cohort 2024 exercise study strengthens skepticism).

5. **Limits of personalization**. A factor that changes starting risk need not change an item's trial effect. Only some items adjust that effect for clinical answers or genetic findings. The model accounts for selected treatments and interactions. It lacks a full medication list, detailed medical history and socioeconomic factors.

6. **Selection effects**: Individuals who adopt interventions may differ from those who don't in unmeasured ways (motivation, health literacy, resources).

### Intervention Specifics

7. **Adherence**: The model assumes perfect, sustained adherence. Real-world adherence is typically 30-70% for lifestyle interventions, substantially reducing benefits.

8. **Intervention quality**: Effects assume high-quality implementation (e.g., "Mediterranean diet" assumes authentic adherence to the PREDIMED protocol, not just "eating more vegetables").

9. **Context dependency**: Benefits may vary by food environment, built environment, social support, and cultural context.

### Uncertainty

10. **Parameter uncertainty**: Hazard ratio distributions capture study uncertainty but may not fully reflect unknown unknowns or publication bias.

11. **Model uncertainty**: The functional form (exponential survival, log-linear hazard ratios) is conventional but not uniquely justified.

12. **Extrapolation**: Long-term effects (20+ years) are extrapolated from shorter studies. Benefits may diminish or accumulate differently than assumed.

### Combination Effects

13. **Overlap matrix subjectivity**: Overlap factors are informed estimates based on mechanistic reasoning, not direct empirical measurements of combined interventions.

14. **Limited RCT evidence**: Very few RCTs test combinations of 3+ interventions, so combination effects rely on modeling assumptions.

15. **Non-linear interactions**: Some intervention pairs may have synergistic (super-additive) or antagonistic (sub-additive) effects not captured by the overlap model.

### Quality of Life

16. **Quality weights**: Age-specific quality weights are population averages and do not account for individual variation in disability, pain, or functional status.

17. **Intervention-specific QoL**: Some items carry a yearly quality-of-life effect (`optiqal/catalog.py`). An item without one may still have an effect that the model leaves out.

### Generalizability

18. **Population differences**: Most evidence comes from high-income countries (US, Europe). Effects may differ in other populations.

19. **Secular trends**: Mortality rates and disease patterns are changing over time. Historical life tables may not perfectly predict future longevity.

20. **Competing risks**: The model does not explicitly model competing risks (e.g., someone who avoids CVD death may die of cancer instead), though pathway decomposition partially addresses this.

## References

Aune D, et al. Fruit and vegetable intake and the risk of cardiovascular disease, total cancer and all-cause mortality. Int J Epidemiol. 2017;46(3):1029-1056.

Ballin M, et al. Effects of interval training on visceral adipose tissue in centrally obese older adults. Int J Obes. 2021;45:1934-1943.

Cappuccio FP, et al. Sleep duration and all-cause mortality: a systematic review and meta-analysis. Sleep. 2010;33(5):585-592.

Danaei G, et al. Observational data and randomized trial estimates of statin effects. Circulation. 2012;125:2015-2026.

Doll R, et al. Mortality in relation to smoking: 50 years' observations on male British doctors. BMJ. 2004;328:1519.

Ekelund U, et al. Does physical activity attenuate, or even eliminate, the detrimental association of sitting time with mortality? Lancet. 2016;388:1389-1396.

Emerging Risk Factors Collaboration. Diabetes mellitus, fasting blood glucose concentration, and risk of vascular disease. NEJM. 2011;364:829-841.

Estruch R, et al. Primary prevention of cardiovascular disease with a Mediterranean diet supplemented with extra-virgin olive oil or nuts. NEJM. 2018;378:e34.

Gellert C, et al. Smoking and all-cause mortality in older people: systematic review and meta-analysis. Arch Intern Med. 2012;172(11):837-844.

Global BMI Mortality Collaboration. Body-mass index and all-cause mortality. Lancet. 2016;388:776-786.

Goyal M, et al. Meditation programs for psychological stress and well-being. JAMA Intern Med. 2014;174(3):357-368.

Grosso G, et al. A comprehensive meta-analysis on dietary flavonoid and lignan intake and cancer risk. Nutr Cancer. 2017;69(8):1119-1130.

Hamer M, Chida Y. Walking and primary prevention: a meta-analysis of prospective cohort studies. Br J Sports Med. 2008;42(4):238-243.

Holt-Lunstad J, et al. Social relationships and mortality risk: a meta-analytic review. PLoS Med. 2010;7(7):e1000316.

Jha P, et al. 21st-century hazards of smoking and benefits of cessation in the United States. NEJM. 2013;368:341-350.

Kodama S, et al. Effect of aerobic exercise training on serum levels of high-density lipoprotein cholesterol. Arch Intern Med. 2007;167(10):999-1008.

Larsson SC, et al. Modifiable pathways in Alzheimer's disease: Mendelian randomisation analysis. BMJ. 2020;368:l6820.

Lear SA, et al. The effect of physical activity on mortality and cardiovascular disease in 130,000 people from 17 high-income, middle-income, and low-income countries. Lancet. 2017;390:2643-2654.

Lewington S, et al. Age-specific relevance of usual blood pressure to vascular mortality. Lancet. 2002;360:1903-1913.

Sanders GD, et al. Recommendations for conduct, methodological practices, and reporting of cost-effectiveness analyses: Second Panel on Cost-Effectiveness in Health and Medicine. JAMA. 2016;316(10):1093-1103.

Sofi F, et al. Adherence to Mediterranean diet and health status: meta-analysis. BMJ. 2008;337:a1344.

Taylor FC, et al. Mortality reductions in patients receiving exercise-based cardiac rehabilitation: how much can be attributed to cardiovascular risk factor improvements? Eur J Cardiovasc Prev Rehabil. 2014;13(3):369-374.

VanderWeele TJ, Ding P. Sensitivity analysis in observational research: introducing the E-value. Ann Intern Med. 2017;167(4):268-274.
