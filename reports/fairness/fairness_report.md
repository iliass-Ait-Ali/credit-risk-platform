# Subgroup (Fairness) Analysis

Generated: `2026-08-19T19:11:03+00:00` | model: `lightgbm` | policy threshold: `0.0830` | split: test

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
| age_band | 4 | 0.1396 | 0.4881 | 0.3485 | 0.286 | **FLAGGED** |
| region_rating | 3 | 0.1544 | 0.4341 | 0.2797 | 0.356 | **FLAGGED** |
| education | 4 | 0.1782 | 0.3839 | 0.2058 | 0.464 | **FLAGGED** |
| family_status | 5 | 0.1929 | 0.3778 | 0.1848 | 0.511 | **FLAGGED** |
| gender | 2 | 0.2532 | 0.3926 | 0.1394 | 0.645 | **FLAGGED** |
| income_band | 2 | 0.2805 | 0.3211 | 0.0406 | 0.874 | pass |

The **four-fifths ratio** is the least-flagged group's rate divided by the most-flagged group's. A value below 0.8 is the conventional screening trigger in US employment law. It is reported here as a *screen*, not a finding: whether it applies to credit in a given jurisdiction is a legal question, and a flagged screen is a prompt to investigate, not proof of discrimination.

### Attributes that trip the screen

- **age_band**: flag rates range 14.0% to 48.8% (ratio 0.286); underlying event rates differ by 5.8%, TPR gap 0.397, FPR gap 0.322.
- **region_rating**: flag rates range 15.4% to 43.4% (ratio 0.356); underlying event rates differ by 6.1%, TPR gap 0.270, FPR gap 0.255.
- **education**: flag rates range 17.8% to 38.4% (ratio 0.464); underlying event rates differ by 5.8%, TPR gap 0.216, FPR gap 0.180.
- **family_status**: flag rates range 19.3% to 37.8% (ratio 0.511); underlying event rates differ by 5.2%, TPR gap 0.245, FPR gap 0.161.
- **gender**: flag rates range 25.3% to 39.3% (ratio 0.645); underlying event rates differ by 3.3%, TPR gap 0.096, FPR gap 0.128.

A flag-rate gap is not automatically discrimination: where the observed event rate also differs, a calibrated model *will* flag the higher-risk group more often. The event-rate column is included precisely so that the two are not confused - and neither is a defence on its own.

## 3. Group detail

| Attribute | Group | n | Event rate | Mean risk | Flag rate | ROC-AUC | Calib. bias | TPR | FPR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gender | F | 30,325 | 0.0692 | 0.0705 | 0.2532 | 0.7856 | 0.0012 | 0.6562 | 0.2232 |
| gender | M | 15,800 | 0.1027 | 0.0994 | 0.3926 | 0.7742 | -0.0034 | 0.7523 | 0.3514 |
| gender | XNA ⚠ | 1 | 0.0000 | 0.2813 | 1.0000 | n/a | n/a | n/a | n/a |
| age_band | 30_to_45 | 18,660 | 0.0911 | 0.0887 | 0.3408 | 0.7891 | -0.0024 | 0.7424 | 0.3006 |
| age_band | 45_to_60 | 15,337 | 0.0654 | 0.0657 | 0.2266 | 0.7826 | 0.0003 | 0.6022 | 0.2003 |
| age_band | 60_plus | 5,372 | 0.0516 | 0.0474 | 0.1396 | 0.7417 | -0.0041 | 0.4296 | 0.1238 |
| age_band | under_30 | 6,757 | 0.1100 | 0.1167 | 0.4881 | 0.7624 | 0.0067 | 0.8264 | 0.4463 |
| education | Academic degree ⚠ | 17 | 0.0588 | 0.0452 | 0.0588 | n/a | n/a | n/a | n/a |
| education | Higher education | 11,219 | 0.0516 | 0.0544 | 0.1782 | 0.7684 | 0.0028 | 0.5302 | 0.1590 |
| education | Incomplete higher | 1,556 | 0.0746 | 0.0856 | 0.3342 | 0.7810 | 0.0110 | 0.7241 | 0.3028 |
| education | Lower secondary | 573 | 0.1099 | 0.1017 | 0.3839 | 0.7697 | -0.0082 | 0.7460 | 0.3392 |
| education | Secondary / secondary special | 32,761 | 0.0905 | 0.0887 | 0.3401 | 0.7827 | -0.0018 | 0.7291 | 0.3014 |
| family_status | Civil marriage | 4,573 | 0.0912 | 0.0948 | 0.3750 | 0.7837 | 0.0036 | 0.7746 | 0.3349 |
| family_status | Married | 29,297 | 0.0760 | 0.0765 | 0.2830 | 0.7852 | 0.0004 | 0.6822 | 0.2501 |
| family_status | Separated | 3,013 | 0.0886 | 0.0782 | 0.2751 | 0.7916 | -0.0104 | 0.6704 | 0.2367 |
| family_status | Single / not married | 6,843 | 0.1011 | 0.0960 | 0.3778 | 0.7733 | -0.0051 | 0.7428 | 0.3367 |
| family_status | Widow | 2,400 | 0.0496 | 0.0590 | 0.1929 | 0.7737 | 0.0094 | 0.5294 | 0.1754 |
| income_band | above_median | 22,866 | 0.0756 | 0.0758 | 0.2805 | 0.7817 | 0.0002 | 0.6744 | 0.2483 |
| income_band | at_or_below_median | 23,260 | 0.0857 | 0.0848 | 0.3211 | 0.7880 | -0.0009 | 0.7187 | 0.2838 |
| region_rating | 1 | 4,794 | 0.0471 | 0.0487 | 0.1544 | 0.7761 | 0.0015 | 0.5133 | 0.1366 |
| region_rating | 2 | 34,043 | 0.0797 | 0.0784 | 0.2931 | 0.7830 | -0.0013 | 0.6888 | 0.2589 |
| region_rating | 3 | 7,289 | 0.1077 | 0.1106 | 0.4341 | 0.7735 | 0.0029 | 0.7834 | 0.3919 |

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
