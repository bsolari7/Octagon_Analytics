"""Octagon Analytics: interactive final-project website for DATA 3301."""
from __future__ import annotations
import os
from pathlib import Path
import altair as alt
import joblib
import pandas as pd
import streamlit as st
from modeling import QUESTIONS, load_artifacts, predict_matchup
from video_analysis import analyze_fight_video, compute_pose_features, summarize_windows, FEATURE_GUIDE
from in_fight_page import render_in_fight_page

# Team details required in the report title section.
TEAM_MEMBERS = [
    {"name":"Cis Garcia","email":"cgarc283@calpoly.edu","focus":"YOLO feasibility study and website","sections":"Footage analysis, Limitations"},
    {"name":"Brandon Solari","email":"bsolari@calpoly.edu","focus":"Data Visualization","sections":"EDA, Matchup predictor"},
    {"name":"Noah Nayve","email":"nnayve@calpoly.edu","focus":"Data preparation and provenance","sections":"Data, Decisions"},
    {"name":"David Morfin","email":"dmorfi04@calpoly.edu","focus":"Classification","sections":"Predictive questions, Conclusions"},
]
PROJECT_TITLE = "Octagon Analytics: What Can Historical UFC Data Predict?"
TEAM_NAME = "Octagon Analytics"
ROOT = Path(__file__).resolve().parent
TRACK_FPS = 10
FEATURED_RESULT_DIRECTORY = ROOT / "data" / "derived" / "featured"
CASE_STUDIES = {
    "Kasanganay vs. Buckley — October 10, 2020": {
        "video_path": "assets/videos/kasanganay_vs_buckley_2020-10-10.mp4",
        "fighter_a": "Impa Kasanganay",
        "fighter_b": "Joaquin Buckley",
        "event_date": pd.Timestamp("2020-10-10").date(),
        "scheduled_rounds": 3,
        "actual_result": "Joaquin Buckley defeated Impa Kasanganay by KO/TKO in Round 2 (2:03).",
        "ground_truth": {
            "Winner": "Joaquin Buckley", "Finish before decision?": "Yes",
            "KO/TKO?": "Yes", "Submission?": "No", "Lasted 10+ minutes?": "No",
        },
    },
    "Adesanya vs. Pereira — November 12, 2022": {
        "video_path": "assets/videos/adesanya_vs_pereira_2022-11-12.mp4",
        "fighter_a": "Israel Adesanya",
        "fighter_b": "Alex Pereira",
        "event_date": pd.Timestamp("2022-11-12").date(),
        "scheduled_rounds": 5,
        "actual_result": "Alex Pereira defeated Israel Adesanya by KO/TKO in Round 5 (2:01).",
        "use_heldout_models": True,
        "ground_truth": {
            "Winner": "Alex Pereira", "Finish before decision?": "Yes",
            "KO/TKO?": "Yes", "Submission?": "No", "Lasted 10+ minutes?": "Yes — Round 5",
        },
    },
    "Maddalena vs. Holland - September 16 2023 (Clip 1)": { # clip that appears in beginning of fight (about 1:50 into original video)
        "video_path": "assets/videos/welterweight_clip1.mp4",
        "fighter_a": "Jack Della Maddalena",
        "fighter_b": "Kevin Holland",
        "event_date": pd.Timestamp("2023-09-16").date(),
        "scheduled_rounds": 3,
        "actual_result": "Jack Della Maddalena defeated Kevin Holland by decision.",
        "ground_truth": {
            "Winner": "Jack Della Maddalena", "Finish before decision": "No",
            "KO/TKO": "No", "Submission?": "No", "Lasted 10+ minutes?": "Yes - Round 3",
        },
    },
    "Maddalena vs. Holland - September 16 2023 (Clip 2)": { # clip that appears midway (about 4:00 into original video)
            "video_path": "assets/videos/welterweight_clip2.mp4",
            "fighter_a": "Jack Della Maddalena",
            "fighter_b": "Kevin Holland",
            "event_date": pd.Timestamp("2023-09-16").date(),
            "scheduled_rounds": 3,
            "actual_result": "Jack Della Maddalena defeated Kevin Holland by decision.",
            "ground_truth": {
                "Winner": "Jack Della Maddalena", "Finish before decision": "No",
                "KO/TKO": "No", "Submission?": "No", "Lasted 10+ minutes?": "Yes - Round 3",
            },
        },
    "Maddalena vs. Holland - September 16 2023 (Clip 3)": { # clip that appears midway (about 6:38 into original video)
            "video_path": "assets/videos/welterweight_clip3.mp4",
            "fighter_a": "Jack Della Maddalena",
            "fighter_b": "Kevin Holland",
            "event_date": pd.Timestamp("2023-09-16").date(),
            "scheduled_rounds": 3,
            "actual_result": "Jack Della Maddalena defeated Kevin Holland by decision.",
            "ground_truth": {
                "Winner": "Jack Della Maddalena", "Finish before decision": "No",
                "KO/TKO": "No", "Submission?": "No", "Lasted 10+ minutes?": "Yes - Round 3",
            },
        },
}
st.set_page_config(page_title="Octagon Analytics", page_icon="🥊", layout="wide")
st.markdown("""<style>.block-container{max-width:1200px;padding-top:2rem}.hero{background:linear-gradient(110deg,#121826,#9b111e);border-radius:20px;color:#fff;padding:2.2rem 2.5rem;margin-bottom:1.4rem}.hero h1{margin:0;font-size:2.35rem}.hero p{opacity:.9;margin:.55rem 0 0}</style>""",unsafe_allow_html=True)
@st.cache_resource(show_spinner="Preparing pre-fight features and evaluating all five questions...")
def artifacts(): return load_artifacts()
st.sidebar.title("Octagon Analytics")
page=st.sidebar.radio("Report navigation",["Overview","Data and EDA","Predictive questions","Footage analysis","In-fight prediction","Matchup predictor","Decisions and conclusion"])
st.sidebar.caption("DATA 3301 final project - website report")
# Video case studies do not depend on the tabular models, so they remain available
# immediately after a cold deployment.
data=None if page in ["Footage analysis", "In-fight prediction"] else artifacts()
def pct(x): return "Not available" if pd.isna(x) else f"{x:.1%}"

@st.cache_data(show_spinner=False)
def read_case_study_video(path):
    return Path(path).read_bytes()


@st.cache_data(show_spinner=False)
def load_precomputed_featured_result(path: str):
    """Restore a portable featured-video result created by precompute_footage.py."""
    stored = joblib.load(path)
    frame_keys = set(stored.get("_frames", []))
    return {
        key: pd.DataFrame(value) if key in frame_keys else value
        for key, value in stored.items()
        if key != "_frames"
    }


def featured_result_path(case_path: Path, sample: int, duration: int, confidence: float) -> Path:
    """Filename shared with precompute_footage.py; cached clips always start at 0."""
    return FEATURED_RESULT_DIRECTORY / (
        f"{case_path.stem}__s{sample}_d{duration}_c{confidence}_t{TRACK_FPS}.joblib"
    )


@st.cache_data(show_spinner=False, max_entries=256)
def cached_prediction(fighter_a, fighter_b, event_date, scheduled_rounds, use_heldout_models):
    """Avoid recalculating the same five probabilities when only a UI tab changes."""
    return predict_matchup(
        fighter_a, fighter_b, event_date, scheduled_rounds,
        use_heldout_models=use_heldout_models,
    )

def overview():
    st.markdown(f"<div class='hero'><h1>{PROJECT_TITLE}</h1><p>An interactive DATA 3301 report using historical UFC results, fighter biographies, and an exploratory pose-analysis workflow.</p></div>",unsafe_allow_html=True)
    st.header("Project team and focus areas")
    st.write(f"**Team name:** {TEAM_NAME}")
    st.subheader("Table 1. Team members, focus areas, and report sections")
    st.table(pd.DataFrame(TEAM_MEMBERS).rename(columns={"name":"Team member","email":"Email","focus":"Focus area","sections":"Report section(s)"}).style.hide(axis="index"))
    scores = data["scores"].query("Approach != 'Baseline'")
    strongest = scores.loc[scores["ROC AUC"].idxmax()]
    st.header("Introduction")
    st.markdown(f"""UFC outcomes are difficult to predict because opponents differ in style, experience, size, recent form, and context that is not directly observed in public records. This project asks what can be predicted from information that would have been available **before** a bout. We combine historical UFC bout statistics with fighter biography fields to create lagged, pre-fight features and evaluate models chronologically.

Our primary question is which fighter is more likely to win a hypothetical matchup. We also test four bout-level questions about finish type and duration. Logistic regression provides an interpretable benchmark, while gradient boosting and random forest capture nonlinear relationships in different ways. The interactive matchup tool applies all five trained questions to a selected matchup.

Across questions, the site emphasizes held-out performance and uncertainty rather than treating a probability as a guarantee. The strongest non-baseline held-out result is **{strongest['Question']}** with **{strongest['Approach']}** (ROC AUC {strongest['ROC AUC']:.3f}); this is useful ranking signal, not a certain individual prediction. The footage tab extracts 2D pose measurements. A dedicated five-clip in-fight experiment joins reviewed pre-cutoff pose measurements with pre-fight CSV statistics and compares historical, pose, and combined winner models. Its predictions and evaluation appear on the In-fight prediction page.""")
    st.header("Questions and headline results")
    results=data["scores"].copy(); best=results.loc[results.groupby("Question")["ROC AUC"].idxmax(),["Question","Approach","ROC AUC","Accuracy"]].copy()
    best["ROC AUC"]=best["ROC AUC"].map(lambda x:f"{x:.3f}");best["Accuracy"]=best["Accuracy"].map(lambda x:f"{x:.3f}")
    st.subheader("Table 2. Best held-out result for each predictive question")
    st.table(best.rename(columns={"Approach":"Best held-out approach"}).style.hide(axis="index"))
    st.info("Higher ROC AUC indicates better ranking of likely positive cases; accuracy alone can be misleading, particularly for rarer events such as submissions.")

def data_eda():
    st.title("Data and exploratory analysis"); d=data["diagnostics"]; a,b,c,e=st.columns(4)
    a.metric("Raw fight rows",f"{d['Raw fight rows']:,}");b.metric("Completed W/L fights",f"{d['Completed W/L fights retained']:,}");c.metric("Unique fighters",f"{d['Unique fighters']:,}");e.metric("Model cutoff",f"{d['Chronological cutoff']:%b %Y}")
    st.subheader("Provenance and structure")
    bio_note="Joined using stable fighter IDs built from cleaned name plus date of birth. Duplicate names are matched to the correct bio profile from their UFC division. Missing numeric biography values are imputed from the training data."
    if "Test bio missing %" in d and "Train bio missing %" in d:
        bio_note=("Joined using stable fighter IDs built from cleaned name plus date of birth; duplicate names are resolved from their UFC division. This biography file was scraped in Sep 2023, "
                  f"so height, reach, or age are missing for {d['Test bio missing %']:.1f}% of test-period rows "
                  f"versus {d['Train bio missing %']:.1f}% of training rows. Missing values are filled with training medians.")
    sources=pd.DataFrame([
        ["merged_stats_n_scorecards.csv", "8,737 rows x 62 columns", "One UFC bout", "Outcomes, red/blue fighter statistics, method, round, and time", "All five targets and lagged career features"],
        ["fighters_raw.csv", "4,106 rows x 17 columns", "One fighter profile", "Name, DOB, height, reach, weight, stance, and listed UFC statistics", bio_note],
        ["events_raw.csv / odds_raw.csv / SCORECARDS.csv", "7,340 x 15 / 4,452 x 9 / 2,251 x 1", "Event, market, and scorecard record", "Event context, odds, and scorecard source material", "Exploration only; odds excluded from primary prediction"],
    ],columns=["File","Size","Observational unit","Fields used or available","Role in report"])
    st.subheader("Table 3. Data provenance and structure")
    st.table(sources.style.hide(axis="index"))
    st.markdown("""**Exact source files.**

- [Merged bouts and scorecards](https://github.com/komaksym/UFC-DataLab/blob/main/data/merged_stats_n_scorecards/merged_stats_n_scorecards.csv)
- [Fighter biographies](https://github.com/jansen88/ufc-data/blob/master/data/fighters_raw.csv)
- [Event records](https://github.com/jansen88/ufc-data/blob/master/data/events_raw.csv) and [odds records](https://github.com/jansen88/ufc-data/blob/master/data/odds_raw.csv)
- `SCORECARDS.csv` is the project copy used for exploratory work; it is not an input to the primary models.
""")
    st.subheader("Data integration and preparation")
    debut_note="Excluded bouts where either fighter had no prior UFC bout before modeling."
    if "Debut fights excluded" in d and "Modeled fights" in d:
        debut_note=f"Excluded fights where either fighter was making their UFC debut ({d['Debut fights excluded']:,} fights), because pre-fight features are built from earlier UFC bouts and a debut has none. {d['Modeled fights']:,} fights remain for modeling."
    st.markdown(f"""1. Retained records with valid event dates and W/L outcomes; draws, no contests, and incomplete outcomes were excluded.
2. Converted each bout into red- and blue-fighter perspectives. Strings such as `12 of 30` became landed and attempted values; control time became seconds.
3. Sorted each fighter chronologically. Wins, recent form, and performance averages were shifted one bout backward so same-fight statistics cannot leak into prediction.
4. {debut_note}
5. Created stable fighter IDs from cleaned name plus date of birth. When a name belongs to multiple UFC fighters, their bout division resolves the correct bio profile. Missing numeric features are imputed using training-set medians and an indicator flag.
6. Used earliest 80% of event dates for training and newest 20% for testing. Both perspectives of a bout stay in the same period.""")
    join_audit_rows = [
        ["Outcome cleaning", f"{d['Raw fight rows']:,} raw rows", f"{d['Completed W/L fights retained']:,} completed W/L bouts", f"{d['Rows excluded before modeling']:,} missing, draw, no-contest, duplicate, or incomplete rows were excluded before target creation."],
        ["Model eligibility", f"{d['Completed W/L fights retained']:,} retained bouts", f"{d['Modeled fights']:,} modeled bouts", f"{d['Debut fights excluded']:,} debut bouts were excluded because neither fighter has a prior UFC-history profile."],
    ]
    identity_keys = [
        "Fighter perspectives before identity filtering", "Unique-name biography matches",
        "Duplicate-name perspectives resolved by division", "Perspectives without biography match",
        "Fights dropped for ambiguous duplicate identity",
    ]
    if all(key in d for key in identity_keys):
        join_audit_rows.insert(1, ["Fighter identity assignment", f"{d['Fighter perspectives before identity filtering']:,} fighter perspectives", f"{d['Unique-name biography matches']:,} unique-name matches; {d['Duplicate-name perspectives resolved by division']:,} division-resolved", f"{d['Perspectives without biography match']:,} perspectives remain without a biography match and therefore have imputed biography fields."])
        join_audit_rows.insert(2, ["Ambiguous duplicate names", "Potential duplicate-name records", f"{d['Fights dropped for ambiguous duplicate identity']:,} bouts dropped", "Dropping unresolved identities avoids mixing two fighters' careers, but may slightly underrepresent fighters with ambiguous public profiles."])
    else:
        join_audit_rows.insert(1, ["Fighter identity assignment", "Legacy model cache", "Detailed audit counts unavailable", "Stable fighter-ID matching is still active. This cache predates the additional audit-counter fields."])
    join_audit = pd.DataFrame(join_audit_rows, columns=["Step", "Input", "Output", "Effect on analysis"])
    st.subheader("Table 4. Integration, identity matching, and retained records")
    st.table(join_audit.style.hide(axis="index"))
    st.subheader("Figure 1. Completed UFC bouts by year")
    yearly=data["valid"].assign(year=lambda x:x.event_date.dt.year).groupby("year").size().rename_axis("Year").reset_index(name="Completed bouts")
    chart1=alt.Chart(yearly).mark_bar(color="#83c9ff").encode(x=alt.X("Year:O",title="Year"),y=alt.Y("Completed bouts:Q",title="Completed bouts",scale=alt.Scale(domain=[0,float(yearly["Completed bouts"].max()*1.08)])),tooltip=[alt.Tooltip("Year:O"),alt.Tooltip("Completed bouts:Q",format=",")]).properties(height=360)
    st.altair_chart(chart1,use_container_width=True)
    st.caption("**Takeaway.** The data volume rises sharply after the mid-2000s. A chronological holdout therefore better reflects the real task of predicting newer bouts from older records than a random split would.")
    st.subheader("Figure 2. Recorded method distribution")
    methods=data["valid"].method.fillna("Missing").str.replace(r"^Decision.*","Decision",regex=True).value_counts().rename_axis("Method").reset_index(name="Bouts")
    st.altair_chart(alt.Chart(methods).mark_bar(color="#83c9ff").encode(
        x=alt.X("Bouts:Q",title="Number of bouts"),
        y=alt.Y("Method:N",sort="-x",title=None,axis=alt.Axis(labelLimit=0,labelFontSize=13,labelOverlap=False)),
        tooltip=["Method","Bouts"]).properties(height=55*len(methods)),use_container_width=True)
    st.caption("Unanimous, split, and majority decisions are combined as Decision.")
    st.caption("**Takeaway.** Method outcomes are unevenly distributed, especially submission outcomes. This motivated reporting ROC AUC and Brier score alongside threshold-based accuracy.")
    st.subheader("Figure 3. Pre-fight win-rate advantage and observed win rate")
    fighter=data["fighter"].copy();fighter["bin"]=pd.cut(fighter.pre_win_pct_difference,bins=12);binned=fighter.groupby("bin",observed=True).agg(win_rate=("won_fight","mean")).reset_index();binned["Win-rate advantage"]=binned["bin"].map(lambda x:round(float(x.mid),2))
    chart3=alt.Chart(binned).mark_line(color="#83c9ff",point=True).encode(x=alt.X("Win-rate advantage:Q",title="Pre-fight win-rate advantage"),y=alt.Y("win_rate:Q",title="Observed win rate",axis=alt.Axis(format="%"),scale=alt.Scale(domain=[0,1])),tooltip=[alt.Tooltip("Win-rate advantage:Q",format=".2f"),alt.Tooltip("win_rate:Q",title="Observed win rate",format=".1%")]).properties(height=360)
    st.altair_chart(chart3,use_container_width=True)
    st.caption("The pattern is descriptive, not causal: record advantage is related to many other differences between fighters.")
    st.caption("**Takeaway.** Prior win-rate advantage is associated with observed winning, supporting its inclusion as a pre-fight feature while not establishing that record alone causes a win.")
    st.subheader("Missingness and data-quality notes")
    st.markdown("**Model features with missing values.** Height, reach, and age come from the biography file, while takedown defense is missing when earlier opponents never attempted a takedown.")
    missing=data["missing"].copy();missing_columns=[c for c in ["Training missing %","Test missing %","Missing %"] if c in missing.columns]
    if missing_columns:missing=missing.loc[missing[missing_columns].gt(0).any(axis=1)].copy()
    st.dataframe(missing,hide_index=True,use_container_width=True,column_config={c:st.column_config.NumberColumn(format="%.1f") for c in missing_columns});st.markdown("Key limitations include incomplete biography fields, inconsistent name spellings, missing in-fight values, public-record coverage, and unobserved camp, injury, weigh-in, or strategy context.")

METRICS = {
    "Accuracy": "Share of held-out bouts predicted correctly at a 0.50 threshold. Higher is better.",
    "ROC AUC": "How well the model ranks positive cases above negative cases (0.500 is chance-level ranking). Higher is better.",
    "Brier score": "Mean squared probability error. Lower is better, including for overconfident wrong predictions.",
}
APPROACH_COLORS = {
    "Baseline": "#9c9c9c", "Logistic regression": "#257de0",
    "Gradient boosting": "#f47230", "Random forest": "#00b894",
}
SHORT_QUESTION_LABELS = ["1. Winner", "2. Finish", "3. KO/TKO", "4. Submission", "5. Duration"]


def metric_chart(scores, metric):
    """Grouped held-out comparison chart: every approach uses identical test rows."""
    order = list(APPROACH_COLORS)
    chart_data = scores.copy()
    questions = list(chart_data["Question"].drop_duplicates())
    chart_data["Short question"] = chart_data["Question"].map(
        dict(zip(questions, SHORT_QUESTION_LABELS))
    )
    return alt.Chart(chart_data).mark_bar(
        cornerRadiusTopLeft=3, cornerRadiusTopRight=3, width={"band": 0.9}
    ).encode(
        x=alt.X("Short question:N", title=None, sort=SHORT_QUESTION_LABELS,
                scale=alt.Scale(paddingInner=0.25),
                axis=alt.Axis(labelAngle=0, labelFontSize=12, domain=False, ticks=False)),
        xOffset=alt.XOffset("Approach:N", sort=order),
        y=alt.Y(f"{metric}:Q", title=metric,
                axis=alt.Axis(tickCount=5, gridOpacity=0.4, domain=False)),
        color=alt.Color("Approach:N", sort=order,
                        scale=alt.Scale(domain=order, range=list(APPROACH_COLORS.values())),
                        legend=alt.Legend(orient="top", title=None, columns=2, labelLimit=0)),
        tooltip=[alt.Tooltip("Question:N"), alt.Tooltip("Approach:N"),
                 alt.Tooltip(f"{metric}:Q", format=".3f")],
    ).properties(height=280).configure_view(stroke=None)


def predictive_questions():
    st.title("Predictive questions: design, implementation, and results")
    st.write("All approaches use the same chronological holdout. Each question compares a constant-probability baseline, Logistic Regression, Gradient Boosting, and Random Forest on held-out data.")
    st.subheader("Shared evaluation plan, metrics, and model settings")
    st.markdown("""The earliest 80% of event dates are training data and the newest 20% are held-out test data. This mimics the actual use case: predicting later UFC bouts from information already available. Every approach is evaluated on exactly the same test rows within a question.

**Accuracy** reports the share of predictions correct at a 0.50 threshold, but can look high for a rare outcome. **ROC AUC** measures how well predicted probabilities rank positive cases above negative cases across all thresholds; 0.50 is no better than random ranking. **Brier score** measures probability error, so lower is better and a confident incorrect prediction is penalized more heavily.
""")
    settings = pd.DataFrame([
        ["Baseline", "Training-set positive rate", "Reference performance when no fighter information is used."],
        ["Logistic regression", "C = 0.4; max_iter = 3,000", "Regularization limits overfitting while the larger iteration limit ensures convergence."],
        ["Gradient boosting", "120 trees; learning_rate = 0.035; depth = 2; min leaf = 18; subsample = 0.8", "Shallow, slowly added trees model modest nonlinearities while limiting variance."],
        ["Random forest", "300 trees; max_depth = 8; min leaf = 20; max_features = sqrt", "Averaging constrained trees provides a second nonlinear check without allowing very small leaves to memorize bouts."],
    ], columns=["Approach", "Settings", "Reason retained"])
    st.subheader("Table 5. Approaches and checked settings")
    st.table(settings.style.hide(axis="index"))
    raw_results=data["scores"].copy()
    results=raw_results.copy()
    for column in ["Accuracy","ROC AUC","Brier score"]:results[column]=results[column].map(lambda x:f"{x:.3f}")
    results["Positive rate"]=results["Positive rate"].map(lambda x:f"{x:.1%}")
    st.subheader("Figure 4. Held-out model comparison by metric")
    st.caption("All bars use the same chronological held-out rows within a question. Hover for exact values; lower Brier score is better.")
    for tab, metric in zip(st.tabs(list(METRICS)), METRICS):
        with tab:
            st.markdown(f"**{metric}:** {METRICS[metric]}")
            st.altair_chart(metric_chart(raw_results, metric), use_container_width=True)
    with st.expander("Show complete held-out results table"):
        st.table(results.style.hide(axis="index"))
    why = {
        "win": "Winner prediction is the website's central matchup question and tests whether pre-fight differences distinguish the two fighters.",
        "finish": "Finish prediction distinguishes bouts likely to need a judges' decision from bouts likely to end early.",
        "ko": "KO/TKO prediction separates a common finish type from all other outcomes without claiming to identify a particular strike or strategy.",
        "submission": "Submission prediction is a deliberately difficult, lower-frequency outcome that tests whether the same public history contains grappling-related signal.",
        "long": "Duration prediction asks whether pre-fight information can distinguish shorter bouts from fights that last at least two full rounds.",
    }
    assumptions = {
        "win": "Initial assumption: a fighter's prior record, recent form, and size/experience differences would provide some held-out winner-ranking signal.",
        "finish": "Initial assumption: historical style and performance averages would provide modest signal about whether a bout reaches a decision.",
        "ko": "Initial assumption: pre-fight striking and prior-outcome history would rank KO/TKO likelihood above chance, but would not identify a specific finish sequence.",
        "submission": "Initial assumption: historical grappling summaries may help, but the low positive rate makes a stable submission model difficult.",
        "long": "Initial assumption: records, prior performance, and scheduled rounds would provide modest duration signal.",
    }
    for key,detail in QUESTIONS.items():
        st.subheader(detail["title"])
        st.markdown(f"**Why this question matters.** {why[key]}")
        st.markdown(f"**Question and target.** {detail['description']} The positive class is **{detail['target']}**. This definition did not change from the project plan.")
        st.markdown("**Features.** " + ("Fighter-minus-opponent differences in prior UFC bouts, smoothed win rate, recent form, age, size, and lagged striking/grappling/control averages." if key=="win" else "Pre-fight red/blue values plus their differences for the same record, form, size, and lagged performance variables. No same-fight statistic is used as a predictor."))
        st.markdown("**Design and implementation.** Time-based splitting simulates predicting later bouts from earlier data. Median imputation, missingness flags, one-hot stance encoding, and logistic-regression scaling occur inside the training pipeline after splitting to prevent test-data leakage.")
        st.markdown(f"**Assumption assessed.** {assumptions[key]}")
        st.markdown(f"**Table {6 + list(QUESTIONS).index(key)}. Held-out comparison for Question {list(QUESTIONS).index(key) + 1}.**")
        st.table(results.loc[results.Question.eq(detail["title"])].style.hide(axis="index"))
        numeric = data["scores"].loc[data["scores"].Question.eq(detail["title"])].copy()
        best = numeric.loc[numeric["Approach"].ne("Baseline")].sort_values("ROC AUC", ascending=False).iloc[0]
        st.markdown(f"**Interpretation and limits.** The best held-out ranking result is {best['Approach']} (ROC AUC {best['ROC AUC']:.3f}; Brier {best['Brier score']:.3f}), compared with the baseline ROC AUC of 0.500. This supports the assumption only to the extent that its ROC AUC exceeds 0.500; it does not establish causal effects or guarantee a result for an individual fight. Public records cannot observe camp, injury, weight cut, matchup-specific strategy, or changes in ability over time.")
    st.subheader("Approaches tried, dropped, and retained")
    st.markdown("The baseline tests whether models learn beyond a historical rate. Logistic Regression is the interpretable linear benchmark. Gradient Boosting captures modest nonlinear effects through shallow sequential trees, while Random Forest averages constrained trees trained on bootstrap samples. Betting odds were examined as a possible extra source but excluded from the primary model: they are unavailable for much of the historical period and would answer a different question - reproducing market information rather than evaluating public fighter-history information. The retained models are deliberately limited to approaches the team can explain and evaluate on the same holdout.")
    st.subheader("Ground-truth check: Adesanya vs. Pereira")
    st.markdown("This November 12, 2022 bout falls in the chronological holdout. The observed outcome is always shown below; the pre-cutoff probability comparison appears whenever the held-out model cache is available.")
    observed = pd.DataFrame([
        ["Winner", "Alex Pereira"], ["Finish before decision", "Yes"],
        ["KO/TKO", "Yes"], ["Submission", "No"],
        ["Lasted 10+ minutes", "Yes - Round 5"],
    ], columns=["Question", "Observed outcome"])
    st.subheader("Table 11. Observed ground truth")
    st.table(observed.style.hide(axis="index"))
    try:
        case = CASE_STUDIES["Adesanya vs. Pereira — November 12, 2022"]
        checked = cached_prediction(case["fighter_a"], case["fighter_b"], case["event_date"], case["scheduled_rounds"], True)
        random_forest = checked["winner"]["Random forest"]
        comparison = pd.DataFrame([
            ["Winner", f"{1 - random_forest:.1%} P(Alex Pereira wins)"],
            ["Finish before decision", f"{checked['bout']['finish']['Random forest']:.1%} P(finish)"],
            ["KO/TKO", f"{checked['bout']['ko']['Random forest']:.1%} P(KO/TKO)"],
            ["Submission", f"{1 - checked['bout']['submission']['Random forest']:.1%} P(no submission)"],
            ["Lasted 10+ minutes", f"{checked['bout']['long']['Random forest']:.1%} P(10+ minutes)"],
        ], columns=["Question", "Pre-cutoff Random Forest comparison"])
        st.subheader("Table 12. Pre-cutoff model comparison")
        st.table(comparison.style.hide(axis="index"))
    except Exception:
        st.info("The observed result is available above. The probability comparison will appear when the held-out model cache is ready; the same case remains available in the Matchup Predictor.")

def matchup_predictor():
    st.title("Interactive matchup predictor");st.caption("All five questions use the selected fighters and only data from before the selected date.")
    names=data["names"].name.tolist();ia=names.index("Islam Makhachev") if "Islam Makhachev" in names else 0;ib=names.index("Charles Oliveira") if "Charles Oliveira" in names else 1
    selected_case=st.selectbox("Load a verified footage case study",["Custom matchup",*CASE_STUDIES],help="Loads the fighters, date, and scheduled rounds for a featured historical fight.")
    case=CASE_STUDIES.get(selected_case)
    if case:
        ia=names.index(case["fighter_a"]);ib=names.index(case["fighter_b"])
    with st.form("matchup"):
        left,right,date=st.columns([1,1,.75]);a=left.selectbox("Fighter A",names,index=ia);b=right.selectbox("Fighter B",names,index=ib);event_date=date.date_input("Hypothetical fight date",value=case["event_date"] if case else pd.Timestamp.today().date());scheduled_rounds=st.selectbox("Scheduled rounds",[3,5],index=[3,5].index(case["scheduled_rounds"]) if case else 0);st.form_submit_button("Predict matchup",type="primary",use_container_width=True)
    if a==b:st.warning("Choose two different fighters.");return
    prediction=cached_prediction(a,b,event_date,scheduled_rounds,bool(case and case.get("use_heldout_models")));st.subheader(f"{a} vs. {b}")
    if case:
        evaluation_note=f"The probabilities below use models trained only before the {data['cutoff']:%B %d, %Y} cutoff, so this is a genuine held-out evaluation case." if case.get("use_heldout_models") else "The model is shown for exploration only; it was fit using the full supplied history, including this historical event."
        st.info(f"**Historical case-study result:** {case['actual_result']} {evaluation_note}")
        st.dataframe(pd.DataFrame({"Question":case["ground_truth"].keys(),"Ground truth":case["ground_truth"].values()}),hide_index=True,use_container_width=True)
    model_choice=st.radio("Prediction model",["Logistic regression","Gradient boosting","Random forest"],horizontal=True,help="The report compares all three approaches on a chronological held-out test set. Choose one to see all five live probabilities.")
    winner,finish,ko,submission,long=st.tabs(["1. Winner","2. Finish","3. KO/TKO","4. Submission","5. Duration"])
    with winner:
        p=prediction["winner"][model_choice];x,y,z=st.columns([1,.4,1]);x.metric(a,pct(p),"estimated win probability");y.markdown("### vs.");z.metric(b,pct(1-p),"estimated win probability");st.progress(int(p*100),text=f"{a}: {p:.1%}   |   {b}: {1-p:.1%}");st.caption("Positive outcome: Fighter A wins the bout.")
    for tab,key,positive,negative in [(finish,"finish","Bout ends before a decision","Bout goes to a decision"),(ko,"ko","Bout ends by KO/TKO","Bout does not end by KO/TKO"),(submission,"submission","Bout ends by submission","Bout does not end by submission"),(long,"long","Bout lasts at least 10 minutes","Bout lasts under 10 minutes")]:
        with tab:
            p=prediction["bout"][key][model_choice];left,right=st.columns(2);left.metric(positive,pct(p));right.metric(negative,pct(1-p));st.progress(int(p*100),text=f"{positive}: {p:.1%}   |   {negative}: {1-p:.1%}");st.caption(f"Question {QUESTIONS[key]['title'].split('.')[0]}. These are bout-level probabilities, not fighter-specific outcome probabilities.")
    st.write("Stance matchup:",prediction["a"]["stance"],"vs",prediction["b"]["stance"]);st.write("Scheduled rounds:",scheduled_rounds)
    labels={"pre_bouts":"UFC bouts","pre_win_pct":"Smoothed win rate","last_3_win_pct":"Last 3 fight win rate","age":"Age","height_inches":"Height (in.)","reach_inches":"Reach (in.)","pre_sig_str_landed_avg":"Avg. significant strikes landed","pre_td_landed_avg":"Avg. takedowns landed","pre_knockdowns_avg":"Avg. knockdowns","pre_sub_att_avg":"Avg. submission attempts","pre_ctrl_seconds_avg":"Avg. control time (sec.)","days_since_last_fight":"Days since last fight","strikes_absorbed_per_minute":"Significant strikes absorbed per minute","takedown_defense_pct":"Takedown defense"}
    profile=pd.DataFrame({"Feature":labels.values(),a:[prediction["a"].get(x) for x in labels],b:[prediction["b"].get(x) for x in labels]})
    for col in [a,b]:profile[col]=["Not available" if pd.isna(value) else f"{value:.1%}" if feature in ["pre_win_pct","last_3_win_pct"] else f"{value:.1f}%" if feature=="takedown_defense_pct" else f"{value:.0f}" if feature=="pre_bouts" else f"{value:.2f}" for value,feature in zip(profile[col],labels)]
    st.subheader("Pre-fight profile used by the models");st.table(profile.style.hide(axis="index"));st.warning("Educational estimate from historical patterns, not betting advice or a guaranteed outcome.")

def footage_analysis():
    st.title("YOLO pose and movement analysis")
    st.write("Extract joint positions and compare arm, leg, and torso movement across reviewed video segments.")
    selected_case = st.selectbox("Choose a featured case", list(CASE_STUDIES), key="footage_case")
    case = CASE_STUDIES[selected_case]
    case_path = ROOT / case["video_path"]
    featured_video = read_case_study_video(case_path) if case_path.exists() else None
    if featured_video is not None:
        st.video(featured_video)
        st.caption(f"{case['fighter_a']} vs. {case['fighter_b']} — {case['event_date']}. {case['actual_result']}")
    else:
        st.info(f"Add {case['video_path']} to display this case study.")
    clip = st.file_uploader("Or upload a fight clip", type=["mp4", "mov", "avi", "mkv"])
    left, right = st.columns(2)
    start_seconds = left.number_input("Start time in input video (seconds)", min_value=0.0, value=0.0)
    duration = right.select_slider("Maximum seconds to analyze", options=[5, 10, 15, 30, 60, 120], value=60)
    sample = left.select_slider("Saved pose samples per second", options=[2, 5, 10], value=2)
    confidence = right.select_slider("Person detection confidence", options=[.3, .4, .5, .6], value=.5)
    st.caption("Featured cases at the default settings load precomputed results immediately. Other settings and uploads run YOLO at 10 frames per second and return a full annotated clip.")
    featured = st.button("Analyze featured case", disabled=featured_video is None)
    uploaded = st.button("Analyze uploaded clip", disabled=clip is None)
    if featured or uploaded:
        video_bytes = featured_video if featured else clip.getvalue()
        video_id = case_path.stem if featured else Path(clip.name).stem
        suffix = case_path.suffix if featured else Path(clip.name).suffix
        st.session_state.pop("pose", None)
        try:
            cache_path = featured_result_path(case_path, sample, duration, confidence)
            can_use_precompute = featured and start_seconds == 0 and cache_path.exists()
            if can_use_precompute:
                st.session_state["pose"] = dict(load_precomputed_featured_result(str(cache_path)))
                st.session_state["pose"]["video_id"] = video_id
                st.success("Loaded precomputed pose analysis for this featured case.")
            else:
                with st.spinner("Tracking poses and creating the excerpt..."):
                    st.session_state["pose"] = analyze_fight_video(
                        video_bytes, suffix, sample, duration, confidence,
                        start_seconds=start_seconds, video_id=video_id, track_fps=TRACK_FPS,
                    )
            st.session_state.setdefault("in_fight_analyses", {})[video_id] = st.session_state["pose"]
        except Exception as error:
            st.error(f"Video analysis could not run: {error}")
    result = st.session_state.get("pose")
    if result is None:
        return
    if result.get("video_encoding") != "h264-yuv420p-faststart-v1":
        st.info("Run the analysis again to create the H.264 video and updated feature tables.")
        return
    st.subheader(f"Analysis of {result['video_id']} from {result['start_seconds']:.2f}s")
    a, b, c = st.columns(3)
    a.metric("Seconds analyzed", f"{result['duration']:.1f}")
    b.metric("Saved frames", result["sampled"])
    c.metric("Detection rate", f"{result['detection_rate']:.0%}")
    st.video(result["video"], format="video/mp4")
    st.download_button("Download annotated excerpt", result["video"], f"{result['video_id']}_pose_overlay.mp4", "video/mp4")
    with st.expander("How to read the results", expanded=True):
        st.write("Each pose row represents one detected person in one saved frame. Each feature row describes one tracked person at that time. Each window row summarizes up to one second of that track within a reviewed segment.")
        st.markdown("#### Measurement guide")
        for number, guide in enumerate(pd.DataFrame(FEATURE_GUIDE).to_dict("records"), start=1):
            st.markdown(f"**{number}. {guide['Measurement']}**")
            calculation, meaning = st.columns([1.45, 1])
            with calculation:
                st.markdown(f"**Calculation.** {guide['Calculation']}")
            with meaning:
                st.markdown(f"**Units.** {guide['Units']}")
                st.markdown(f"**Interpretation.** {guide['Interpretation']}")
            if number < len(FEATURE_GUIDE):
                st.divider()
        st.markdown("""
- **Scale.** One torso length is the image distance between the midpoint of both shoulders and the midpoint of both hips. A relative limb speed of 2 means the normalized limb vector changes at 2 torso lengths per input-video second. Camera perspective and pose-estimation noise affect these values.
- **Sides.** Left/right refer to the person's anatomy. Reviewed orthodox segments map left to lead and right to rear. Southpaw segments reverse that mapping. Unknown stance leaves lead/rear columns empty.
- **Confidence and missing values.** Joints below 0.35 confidence are excluded. A blank means the measurement could not be calculated, including at the start of a track or segment. Zero means a valid calculation found zero movement. Confidence measures the pose model's certainty about a joint.
- **Window summaries.** A column ending in `_median` is the middle valid value in that window. `_p90` is its 90th percentile and emphasizes higher values. `_valid_samples` counts the values supporting that statistic. Windows with few observations need review.
- **Quality.** `valid_joint_fraction` is the fraction of the 17 joints meeting the confidence threshold. Detection rate is the fraction of saved frames containing any detected person, including referees or spectators. It does not measure correct fighter identity. The track table's pose samples count observations of each anonymous ID.
- **Timing.** Use `sample_start_s` and `sample_end_s` to locate the actual observations. Window boundaries are nominal one-second bins, so a segment can occupy only part of a window. Check playback speed and split reviewed segments at every camera cut, identity error, or stance change before interpreting movement.
- **Prediction.** These tables describe observed 2D movement. Establishing punch counts, successful defense, reaction time, or winner-prediction accuracy requires reviewed labels and evaluation. The matchup predictor uses historical statistics. The In-fight prediction page trains separate Random Forest and gradient boosting models on reviewed pose features.
""")
    st.dataframe(result["subjects"], hide_index=True, use_container_width=True)
    st.download_button("Download all joints and confidence", result["poses"].to_csv(index=False), f"{result['video_id']}_poses.csv", "text/csv")
    st.write("Review the overlay to identify fighters and stance. Split a segment at every camera cut, identity error, or stance change. Unlisted tracks and times are excluded when a review CSV is provided.")
    st.caption("Review CSV columns: video_id, track_id, start_s, end_s, fighter, stance. Use source-video seconds, an exclusive end time, and orthodox, southpaw, or unknown for stance.")
    segment_file = st.file_uploader("Reviewed fighter segments (CSV)", type=["csv"], key=f"segments_{result['video_id']}")
    segments = None
    if segment_file is not None:
        try:
            segments = pd.read_csv(segment_file)
            if not segments.video_id.eq(result["video_id"]).all():
                raise ValueError("Every review row must match the analyzed video_id.")
        except Exception as error:
            st.error(f"Review CSV could not be read: {error}")
            return
    else:
        st.info("Showing anonymous left/right features. Reviewed segments enable fighter names and lead/rear features. Review camera cuts before interpreting movement speeds.")
    try:
        features = compute_pose_features(result["poses"], segments, max_gap_s=1.5 / result["sample_fps"])
        windows = summarize_windows(features)
    except ValueError as error:
        st.error(str(error))
        return
    st.subheader("Movement features in one-second windows")
    st.caption("Speeds use torso lengths per input-video second, angles use degrees, and hand-to-head distance uses torso lengths. Check edited playback speed and camera cuts before comparing clips.")
    if windows.empty:
        st.info("No tracked poses match the reviewed segments.")
    st.dataframe(windows, hide_index=True, use_container_width=True)
    st.download_button("Download per-sample features", features.to_csv(index=False), f"{result['video_id']}_features.csv", "text/csv")
    st.download_button("Download window features", windows.to_csv(index=False), f"{result['video_id']}_windows.csv", "text/csv")
    st.caption("Open In-fight prediction to review this clip, choose a pre-outcome cutoff, and add its features to the dedicated video-model dataset.")
def decisions_conclusion():
    st.title("Decisions, Reflection, and Conclusions")
    st.header("Decisions and Reflection")
    decisions = [
        ("Data sources", "Combined detailed UFC bout statistics with fighter biographies; excluded odds from the primary models.", "This adds historical performance and pre-fight size context without recreating market expectations.", "Use one source, use betting odds, or collect a video dataset first.", "AI suggested combining sources; we checked normalized joins and missing values.", "Yes for the primary analysis. We would add a separately evaluated odds model only if the question changed to market prediction."),
        ("Join key and preparation", "Created stable fighter IDs from cleaned names, date of birth, and UFC division when duplicate names occur.", "Raw names vary across sources, so stable IDs retain more records and resolve duplicate-name profiles.", "Use raw names, manually match every name, or drop incomplete biography rows.", "AI suggested name normalization; we inspected unmatched records and post-join missingness.", "Yes, but we would preserve a manually audited crosswalk for ambiguous names in a larger follow-up study."),
        ("Prediction targets", "Defined five classification targets: winner, finish, KO/TKO, submission, and at least 10 minutes.", "They share a pre-fight prediction theme and are consistently recoverable from the data.", "Predict winner only, exact method, or continuous fight duration.", "AI suggested target definitions; we verified no target uses future information.", "Yes. We would add continuous duration only after validating a regression-specific evaluation plan."),
        ("Leakage prevention", "Built record, recent-form, and performance variables only from bouts before the event being predicted.", "Same-fight statistics would be unavailable before the outcome and produce unrealistic performance.", "Use current-fight statistics, career averages including the bout, or lagged averages.", "AI suggested shifting statistics by one fight; we checked the chronological calculation.", "Yes. This restriction is essential for a credible pre-fight claim."),
        ("Train/test split", "Trained on the earliest 80% of event dates and tested on the newest 20%.", "This simulates using past information to predict later bouts while keeping both sides of a fight together.", "Random split or cross-validation without a time split.", "AI suggested time-based evaluation; we verified that every test event occurs on or after the cutoff.", "Mostly yes. With more time, we would add rolling time-based cross-validation to check sensitivity to one cutoff date."),
        ("Models and baseline", "Compared a constant-probability baseline, Logistic Regression, Gradient Boosting, and Random Forest.", "The baseline tests whether models learn beyond historical rates; linear and tree models offer complementary checks.", "Use one model or move immediately to deep learning.", "AI suggested the models and metrics; the team retained approaches it can explain and evaluate on the same holdout.", "Yes. The models are complementary and interpretable enough for this dataset; we would tune them only through time-respecting validation."),
        ("YOLO pose analysis", "Kept pose analysis separate from the pre-fight models and added a clearly labeled in-fight feasibility study.", "Pose observations are captured during a bout and the video dataset is too small for a validated general model.", "Add pose features directly to the pre-fight model or omit video entirely.", "AI assisted the pose workflow; identities, timing, and cutoffs are reviewed and results are presented as exploratory.", "Yes. We would collect many more consistently reviewed clips before making general performance claims."),
    ]
    for number, (title, choice, why, alternatives, ai_check, revisit) in enumerate(decisions, start=1):
        st.subheader(f"{number}. {title}")
        choice_column, rationale_column = st.columns(2)
        choice_column.markdown(f"**Choice**  \n{choice}")
        rationale_column.markdown(f"**Why**  \n{why}")
        st.markdown(f"**Alternatives considered.** {alternatives}")
        st.markdown(f"**AI suggestion and check.** {ai_check}")
        st.markdown(f"**Would we make this choice again?** {revisit}")
        if number < len(decisions):
            st.divider()

    st.header("Discussion and Conclusions")
    st.subheader("What the Five Questions Say Together")
    st.write("All five questions examine how much publicly available pre-fight UFC information can tell us about a future bout. Our starting assumption was that historical record, recent form, physical characteristics, and prior performance would provide useful but limited signal. The held-out results support the limited-signal part of that assumption when ROC AUC exceeds the 0.500 baseline, but they do not support treating any individual probability as certain.")
    st.subheader("What We Would Tell a Potential User")
    st.write("This website is an exploratory matchup tool, not betting advice or a guarantee. It cannot observe injuries, training camp, weight cuts, game plans, late opponent changes, judging, or changing skill over time.")
    st.subheader("What We Learned About Predictive Data Science")
    st.write("Lagged pre-fight features and a chronological holdout make evaluation more credible by preventing future information from leaking into training. Baselines matter, accuracy can mislead for rare outcomes, and pose technology needs a consistently labeled dataset before it becomes a validated model feature.")
    st.subheader("Next Steps")
    st.markdown("""
    - Add verified rankings, weigh-in information, and injury context.
    - Use rolling time-based cross-validation.
    - Continue auditing fighter identities and biography matches.
    - Build a larger reviewed fight-video dataset before validating pose features.
    - Compare pre-cutoff predictions with actual outcomes on a dedicated ground-truth page.
    """)

if page=="Overview":overview()
elif page=="Data and EDA":data_eda()
elif page=="Predictive questions":predictive_questions()
elif page=="Footage analysis":footage_analysis()
elif page=="In-fight prediction":render_in_fight_page(CASE_STUDIES, ROOT, historical_loader=artifacts)
elif page=="Matchup predictor":matchup_predictor()
else:decisions_conclusion()
