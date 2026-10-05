# Subgroup (Fairness) Analysis

Generated: `2026-10-04T02:53:16+00:00` | model: `lightgbm` | policy threshold: `0.0970` | split: test

> **Subgroup measurement only. This is not a fairness certification, and no conclusion of legal compliance may be drawn from these statistics alone.**

Regenerate with `python scripts/explain_and_fairness.py` (or `make explain`).

## 1. What this is and is not

This page **measures** how the model and the simulated policy behave across groups. It does not conclude that the model is fair, and no artefact of this project will ever say so, for three reasons:

1. The dataset carries an incomplete, jurisdiction-specific set of protected attributes - ethnicity, disability and many others are simply absent.
2. Fairness criteria are **mathematically incompatible** in general: when base rates differ across groups, a model cannot satisfy equalised odds and calibration at the same time. Any single passing metric is therefore a choice of criterion, not a verdict.
3. Disparate-impact analysis requires business-necessity context this data lacks.

Groups smaller than 500 rows are reported but marked unreliable; a subgroup AUC computed on a few dozen applicants is noise.

## 2. Disparity summary

| Attribute | Groups | Flag-rate min | max | gap | Four-fifths ratio | Screen |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| age_band | 4 | 0.1076 | 0.4490 | 0.3414 | 0.240 | **FLAGGED** |
| region_rating | 3 | 0.1260 | 0.3776 | 0.2516 | 0.334 | **FLAGGED** |
| education | 4 | 0.1448 | 0.3229 | 0.1781 | 0.448 | **FLAGGED** |
| family_status | 5 | 0.1692 | 0.3208 | 0.1516 | 0.527 | **FLAGGED** |
| gender | 2 | 0.2272 | 0.3101 | 0.0829 | 0.733 | **FLAGGED** |
| income_band | 2 | 0.2377 | 0.2732 | 0.0355 | 0.870 | pass |

The **four-fifths ratio** is the least-flagged group's rate divided by the most-flagged group's. A value below 0.8 is the conventional screening trigger in US employment law. It is reported here as a *screen*, not a finding: whether it applies to credit in a given jurisdiction is a legal question, and a flagged screen is a prompt to investigate, not proof of discrimination.

### Attributes that trip the screen

- **age_band**: flag rates range 10.8% to 44.9% (ratio 0.240); underlying event rates differ by 5.8%, TPR gap 0.467, FPR gap 0.310.
- **region_rating**: flag rates range 12.6% to 37.8% (ratio 0.334); underlying event rates differ by 6.1%, TPR gap 0.276, FPR gap 0.225.
- **education**: flag rates range 14.5% to 32.3% (ratio 0.448); underlying event rates differ by 5.8%, TPR gap 0.241, FPR gap 0.148.
- **family_status**: flag rates range 16.9% to 32.1% (ratio 0.527); underlying event rates differ by 5.2%, TPR gap 0.184, FPR gap 0.128.
- **gender**: flag rates range 22.7% to 31.0% (ratio 0.733); underlying event rates differ by 3.3%, TPR gap 0.065, FPR gap 0.069.

A flag-rate gap is not automatically discrimination: where the observed event rate also differs, a calibrated model *will* flag the higher-risk group more often. The event-rate column is included precisely so that the two are not confused - and neither is a defence on its own.

## 3. Group detail

| Attribute | Group | n | Event rate | Mean risk | Flag rate | ROC-AUC | Calib. bias | TPR | FPR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gender | F | 30,325 | 0.0692 | 0.0740 | 0.2272 | 0.7810 | 0.0048 | 0.6133 | 0.1985 |
| gender | M | 15,800 | 0.1027 | 0.0926 | 0.3101 | 0.7717 | -0.0101 | 0.6784 | 0.2679 |
| gender | XNA ⚠ | 1 | 0.0000 | 0.2182 | 1.0000 | n/a | n/a | n/a | n/a |
| age_band | 30_to_45 | 18,660 | 0.0911 | 0.0856 | 0.2789 | 0.7864 | -0.0055 | 0.6741 | 0.2393 |
| age_band | 45_to_60 | 15,337 | 0.0654 | 0.0671 | 0.1938 | 0.7761 | 0.0017 | 0.5553 | 0.1686 |
| age_band | 60_plus | 5,372 | 0.0516 | 0.0473 | 0.1076 | 0.7320 | -0.0043 | 0.3321 | 0.0954 |
| age_band | under_30 | 6,757 | 0.1100 | 0.1224 | 0.4490 | 0.7623 | 0.0125 | 0.7995 | 0.4057 |
| education | Academic degree ⚠ | 17 | 0.0588 | 0.0474 | 0.1176 | n/a | n/a | n/a | n/a |
| education | Higher education | 11,219 | 0.0516 | 0.0541 | 0.1448 | 0.7617 | 0.0025 | 0.4732 | 0.1269 |
| education | Incomplete higher | 1,556 | 0.0746 | 0.0857 | 0.2841 | 0.7724 | 0.0112 | 0.6638 | 0.2535 |
| education | Lower secondary | 573 | 0.1099 | 0.1003 | 0.3229 | 0.7838 | -0.0096 | 0.7143 | 0.2745 |
| education | Secondary / secondary special | 32,761 | 0.0905 | 0.0888 | 0.2911 | 0.7779 | -0.0017 | 0.6721 | 0.2532 |
| family_status | Civil marriage | 4,573 | 0.0912 | 0.0904 | 0.3046 | 0.7765 | -0.0007 | 0.6787 | 0.2671 |
| family_status | Married | 29,297 | 0.0760 | 0.0774 | 0.2421 | 0.7814 | 0.0013 | 0.6315 | 0.2101 |
| family_status | Separated | 3,013 | 0.0886 | 0.0767 | 0.2330 | 0.7806 | -0.0119 | 0.6105 | 0.1963 |
| family_status | Single / not married | 6,843 | 0.1011 | 0.0950 | 0.3208 | 0.7706 | -0.0061 | 0.6879 | 0.2795 |
| family_status | Widow | 2,400 | 0.0496 | 0.0613 | 0.1692 | 0.7695 | 0.0118 | 0.5042 | 0.1517 |
| income_band | above_median | 22,866 | 0.0756 | 0.0757 | 0.2377 | 0.7791 | 0.0001 | 0.6229 | 0.2062 |
| income_band | at_or_below_median | 23,260 | 0.0857 | 0.0850 | 0.2732 | 0.7813 | -0.0008 | 0.6580 | 0.2371 |
| region_rating | 1 | 4,794 | 0.0471 | 0.0489 | 0.1260 | 0.7740 | 0.0018 | 0.4602 | 0.1095 |
| region_rating | 2 | 34,043 | 0.0797 | 0.0785 | 0.2477 | 0.7781 | -0.0012 | 0.6294 | 0.2147 |
| region_rating | 3 | 7,289 | 0.1077 | 0.1101 | 0.3776 | 0.7673 | 0.0024 | 0.7363 | 0.3343 |

⚠ = fewer than 500 rows or single-class; metrics omitted as unreliable.

## 4. Attributes analysed

| Attribute | Source column | Why it is here |
| --- | --- | --- |
| gender | `CODE_GENDER` | direct protected attribute in most jurisdictions |
| age_band | `AGE_YEARS` | age is protected in many jurisdictions |
| education | `NAME_EDUCATION_TYPE` | socio-economic proxy, often correlated with protected attributes |
| family_status | `NAME_FAMILY_STATUS` | protected in several jurisdictions |
| income_band | `AMT_INCOME_TOTAL` | not protected, but a standard disparate-impact proxy |
| region_rating | `REGION_RATING_CLIENT` | geography can proxy for ethnicity; a classic redlining vector |

## 5. Verdict

`REVIEW`. Measurable disparities exist and are published above. This project does not have the data, the jurisdiction-specific legal framework, or the business-necessity context required to turn those measurements into a compliance conclusion - and manufacturing one would be exactly the kind of unfounded claim this platform exists to avoid.
