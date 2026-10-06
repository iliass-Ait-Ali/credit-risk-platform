# Dashboard screenshots

Captured on 2026-10-05 from the single-container demo image (`Dockerfile.demo`) with a headless
browser. Everything shown is simulation-only and uses the synthetic demonstration applicants.

| File | Section |
| --- | --- |
| `01_overview.png` | Executive overview: champion, test ROC-AUC vs legacy V0, calibration bias, review threshold, simulated decision mix |
| `02_applicant_decision.png` | A synthetic applicant scored through the API (probability of payment difficulty, band, simulated decision) with deterministic reason codes |
| `03_model_evidence.png` | Model and data evidence, with calibration and threshold-economics panels |
| `04_responsible_ai.png` | Explainability, subgroup diagnostics and governance evidence |
| `05_operations.png` | Monitoring (drift simulation), registry, tuning record and the evidence analyst |

History: the legacy V0 project had no application, so this folder was deliberately empty when the
V0 audit (Part A of the report) was written. The V2 platform added the API and dashboard, and these
screenshots replace that finding for V2.
