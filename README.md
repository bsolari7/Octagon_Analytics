LIVE WEBSITE URL: https://octagonanalytics.streamlit.app/

# Octagon Analytics - DATA 3301 Final Project Website

This Streamlit website is the final project report. It includes the project introduction, data provenance and EDA, five predictive questions, chronological held-out model comparisons, a hypothetical matchup predictor, exploratory YOLO pose analysis, an in-fight pose feasibility study, decisions and reflection, limitations, and a submission checklist.

## Modeling scope

The primary pre-fight workflow uses only information available before a bout. `modeling.py` creates lagged fighter-history and biography features, then evaluates five questions with a chronological holdout:

1. Which fighter is more likely to win?
2. Will the bout end before a decision?
3. Will the bout end by KO/TKO?
4. Will the bout end by submission?
5. Will the bout last at least 10 minutes?

Each question compares a baseline, Logistic Regression, Gradient Boosting, and Random Forest model. The matchup predictor displays the three trained-model probabilities for all five questions.

The YOLO pose workflow is **not** an input to these five pre-fight models. It is an exploratory, separate in-fight feasibility study: reviewed pose measurements from short clips are combined with historical pre-fight features and evaluated on a small chronological clip split. It should not be interpreted as a validated production outcome model.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For Streamlit Community Cloud deployment, keep `requirements.txt`, `packages.txt`, and `model_artifacts.joblib` in the repository root. The prebuilt model artifact is optional for correctness but substantially reduces startup time. `pyarrow` is required to load the supplied artifact cache.

## Project files

| File or folder | Purpose |
| --- | --- |
| `app.py` | Streamlit entry point and report narrative. |
| `modeling.py` | Leakage-aware pre-fight feature engineering, chronological evaluation, and matchup predictions for all five questions. |
| `model_artifacts.joblib` | Prebuilt cache of the tabular-model artifacts; speeds the first app load. |
| `video_analysis.py` | YOLO pose extraction and exploratory 2D movement features. |
| `in_fight_model.py` | Feature joining, training, and prediction utilities for the separate in-fight feasibility study. |
| `in_fight_page.py` | Streamlit interface for reviewed clips, pose features, and held-out in-fight results. |
| `merged_stats_n_scorecards.csv` and `fighters_raw.csv` | Required source data for the pre-fight models. |
| `data/in_fight/` | Reviewed clip assignments and derived movement-feature data used by the in-fight study. |
| `assets/videos/` | Included case-study clips used by the footage and in-fight pages. |
| `requirements.txt` | Python dependencies. |
| `packages.txt` | Linux packages required by OpenCV/YOLO on Streamlit Community Cloud. |
| `*.ipynb` and remaining CSVs | Supporting exploratory analysis, source records, and project documentation. |

## Deployment notes

After changing `requirements.txt`, `packages.txt`, a source CSV, or `model_artifacts.joblib`, push the change and reboot the Streamlit Community Cloud app so it rebuilds from the updated repository. The first load without a usable model artifact can take longer because all tabular models must be trained again.

## Submission

Submit one outer ZIP containing the website folder and a `code_and_data/` folder with the notebooks, Python files, README files, requirements files, and data needed to reproduce the project. Keep the live deployment URL on the first line of this README. Exclude generated folders such as `__pycache__/` and macOS metadata folders such as `__MACOSX/` from the final ZIP.
