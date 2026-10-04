# reports/screenshots/ — deliberately empty

This directory is part of the report deliverable structure requested by the audit brief,
which asks for real screenshots of every application screen, dashboard, API documentation
page or interactive visualisation interface.

**It is empty because this project contains no such component.**

That is a finding, not an omission. It was established by an exhaustive capability search
across every text-bearing file in the repository (`.py`, `.ipynb`, `.md`, `.txt`, `.bat`,
`.sh`, `.yml`, `.yaml`, `.cfg`, `.toml`), looking for:

    Flask · FastAPI · Django · Streamlit · Dash · Gradio
    @app.route · @router. · uvicorn · gunicorn
    sqlalchemy · psycopg2 · sqlite3 · pymysql · pymongo · CREATE TABLE
    pytest · unittest · def test_
    Dockerfile · github/workflows · gitlab-ci · jenkins
    mlflow · dvc · wandb

The only hits anywhere in the repository were:

  * `streamlit==1.29.0` in `requirements.txt`, under the comment
    "# Optional: Dashboard (if needed)" — a dependency declaration with no
    corresponding code anywhere;
  * two `joblib.load` calls, in `notebooks/04_SHAP_Interpretability.ipynb`
    (analysis) and `src/modeling.py` (`ModelSaver.load_model`, never called).

There are also no HTML, CSS, JavaScript, template, static-asset, `.env`, `Procfile`,
`serverless.yml`, `app.yaml` or Kubernetes manifest files in the repository.

Full evidence: `reports/tables/capability_search.csv`
Report chapters: 32 (There is no application — the evidence), 33 (The inference path
that exists, and the six pieces missing), Appendix D, Appendix J.

The only "screens" this project produces are Jupyter notebook cell outputs. Those are
figures rather than application screenshots; they are catalogued in Appendix H and
reproduced throughout the report.

Fabricating mock interface screenshots would have violated the brief's rule against
inventing project facts, so none were produced.
