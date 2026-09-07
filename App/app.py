import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from huggingface_hub import hf_hub_download

# ──────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Home Credit Default Risk",
    page_icon="💳",
    layout="wide",
)
# ──────────────────────────────────────────────────────────────────────────
# Cached loaders
# ──────────────────────────────────────────────────────────────────────────

ARTIFACTS_DIR = "artifacts"

os.makedirs(
    ARTIFACTS_DIR,
    exist_ok=True
)

REPO_ID = "Mariam1095/home-credit-default-risk"

HF_TOKEN = st.secrets.get("HF_TOKEN", None)

MODEL_FILES = [

    "best_ensemble_weights.pkl",

    "cat_final.pkl",
    "lgb_final.pkl",
    "xgb_final.pkl",

    "oof_cat.pkl",
    "oof_lgb.pkl",
    "oof_xgb.pkl",

    "final_features.pkl",
    "drop_cols.pkl",
    "categorical_columns.pkl",

    "feature_metadata.csv",
    "feature_schema.csv",

    "final_train.parquet",
    "final_test.parquet",

    "train_fs.parquet",
    "test_fs.parquet",

    "shap_background.parquet"
]

for file_name in MODEL_FILES:

    local_file = os.path.join(
        ARTIFACTS_DIR,
        file_name
    )

    if not os.path.exists(local_file):

        with st.spinner(
            f"Downloading {file_name}..."
        ):

            hf_hub_download(
                repo_id=REPO_ID,
                filename=f"artifacts/{file_name}",
                repo_type="model",
                local_dir=".",
                token=HF_TOKEN
            )

@st.cache_data(show_spinner="Loading datasets...")
def load_frames():
    train = pd.read_parquet(
    os.path.join(
        ARTIFACTS_DIR,
        "final_train.parquet"
        )
    )
    test = pd.read_parquet(
        os.path.join(
            ARTIFACTS_DIR,
            "final_test.parquet"
        )
    )
    train_fs = pd.read_parquet(
        os.path.join(
            ARTIFACTS_DIR,
            "train_fs.parquet"
        )
    )
    test_fs = pd.read_parquet(
        os.path.join(
            ARTIFACTS_DIR,
            "test_fs.parquet"
        )
    )
    return train, test, train_fs, test_fs


@st.cache_data(show_spinner="Loading metadata...")
def load_metadata():
    features = joblib.load(os.path.join(ARTIFACTS_DIR, "final_features.pkl"))
    drop_cols = joblib.load(os.path.join(ARTIFACTS_DIR, "drop_cols.pkl"))

    try:
        cat_cols = joblib.load(os.path.join(ARTIFACTS_DIR, "categorical_columns.pkl"))
    except Exception:
        cat_cols = []

    try:
        feat_meta = pd.read_csv(os.path.join(ARTIFACTS_DIR, "feature_metadata.csv"))
    except Exception:
        feat_meta = pd.DataFrame(columns=["feature", "missing_pct"])

    try:
        feat_schema = pd.read_csv(os.path.join(ARTIFACTS_DIR, "feature_schema.csv"))
    except Exception:
        feat_schema = pd.DataFrame(columns=["feature", "dtype"])

    return features, drop_cols, cat_cols, feat_meta, feat_schema


@st.cache_data(show_spinner="Loading OOF / test predictions...")
def load_predictions():
    oof = {
        "LightGBM": joblib.load(os.path.join(ARTIFACTS_DIR, "oof_lgb.pkl")),
        "XGBoost": joblib.load(os.path.join(ARTIFACTS_DIR, "oof_xgb.pkl")),
        "CatBoost": joblib.load(os.path.join(ARTIFACTS_DIR, "oof_cat.pkl")),
    }
    try:
        weights = joblib.load(os.path.join(ARTIFACTS_DIR, "best_ensemble_weights.pkl"))
        weights = np.asarray(weights, dtype=float)
        weights = weights / weights.sum()
    except Exception:
        weights = np.array([1 / 3, 1 / 3, 1 / 3])

    return oof, weights


@st.cache_resource(show_spinner="Loading trained models...")
def load_models():
    models = {}
    for name, fname in [
        ("LightGBM", "lgb_final.pkl"),
        ("XGBoost", "xgb_final.pkl"),
        ("CatBoost", "cat_final.pkl"),
    ]:
        path = os.path.join(ARTIFACTS_DIR, fname)
        models[name] = joblib.load(path) if os.path.exists(path) else None
    return models


@st.cache_data(show_spinner="Loading SHAP background sample...")
def load_shap_background():
    path = os.path.join(ARTIFACTS_DIR, "shap_background.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    return None


@st.cache_resource(show_spinner="Building SHAP explainer...")
def get_shap_explainer(_model):
    import shap
    return shap.TreeExplainer(_model)


# ──────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────

def ensemble_predict(models, weights, X_row: pd.DataFrame):
    """Returns (blend, {model_name: proba}) for a single-row or multi-row X."""
    probs = {}
    parts = []
    for w, (name, m) in zip(weights, models.items()):
        if m is None:
            continue
        proba = m.predict_proba(X_row)[:, 1]
        probs[name] = proba
        parts.append(w * proba)
    blend = np.sum(parts, axis=0) if parts else np.zeros(len(X_row))
    return blend, probs


def risk_band(score: float) -> tuple[str, str]:
    if score < 0.10:
        return "Low risk", "green"
    elif score < 0.25:
        return "Medium risk", "orange"
    else:
        return "High risk", "red"


# ──────────────────────────────────────────────────────────────────────────
# Sidebar navigation
# ──────────────────────────────────────────────────────────────────────────

st.sidebar.title("💳 Home Credit Default Risk")

page = st.sidebar.radio(
    "Navigate",
    [
        "Overview",
        "Data Exploration",
        "Model Performance",
        "Applicant Risk Explorer",
        "New Application",
    ],
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Predicts the probability that an applicant will have "
    "payment difficulties (TARGET = 1)."
)

# ──────────────────────────────────────────────────────────────────────────
# Load everything (cached — fast after first run)
# ──────────────────────────────────────────────────────────────────────────

try:
    train, test, train_fs, test_fs = load_frames()
    features, drop_cols, cat_cols, feat_meta, feat_schema = load_metadata()
    oof, weights = load_predictions()
    models = load_models()
    shap_bg = load_shap_background()
except FileNotFoundError as e:
    st.error(
        f"Couldn't find a required file: `{e}`.\n\n"
        f"Make sure all artifacts listed at the top of `app.py` exist inside "
        f"elsewhere if needed)."
    )
    st.stop()

y_train = train["TARGET"]


# ════════════════════════════════════════════════════════════════════════
# PAGE 1 — Overview
# ════════════════════════════════════════════════════════════════════════

if page == "Overview":
    st.title("Home Credit Default Risk")
    st.markdown(
        "An end-to-end credit risk model that estimates the probability "
        "an applicant will struggle to repay a loan, based on application "
        "data plus aggregated bureau, previous-loan, and repayment history."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Training applicants", f"{len(train):,}")
    col2.metric("Test applicants", f"{len(test):,}")
    col3.metric("Features used", f"{len(features):,}")
    col4.metric("Features dropped (zero importance)", f"{len(drop_cols):,}")

    st.subheader("Cross-validated model performance (OOF AUC)")

    auc_rows = []
    for name, preds in oof.items():
        auc_rows.append({"Model": name, "OOF AUC": roc_auc_score(y_train, preds)})

    weighted_oof = sum(w * oof[name] for w, name in zip(weights, oof.keys()))
    auc_rows.append({"Model": "Ensemble (blend)", "OOF AUC": roc_auc_score(y_train, weighted_oof)})

    auc_df = pd.DataFrame(auc_rows).sort_values("OOF AUC", ascending=False)

    c1, c2 = st.columns([1, 1.4])
    with c1:
        st.dataframe(
            auc_df.style.format({"OOF AUC": "{:.4f}"}),
            hide_index=True,
            use_container_width=True,
        )
    with c2:
        fig = px.bar(
            auc_df, x="Model", y="OOF AUC", text_auto=".4f",
            range_y=[0.75, 0.82], color="Model",
        )
        fig.update_layout(showlegend=False, yaxis_title="ROC-AUC")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Target distribution")
    target_counts = y_train.value_counts(normalize=True).rename(
        {0: "Repaid (0)", 1: "Payment difficulty (1)"}
    )
    fig = px.pie(
        values=target_counts.values,
        names=target_counts.index,
        hole=0.5,
        color_discrete_sequence=["#1D9E75", "#E24B4A"],
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "The dataset is highly imbalanced — only a small fraction of "
        "applicants default, which is why AUC (not accuracy) is the "
        "evaluation metric."
    )


# ════════════════════════════════════════════════════════════════════════
# PAGE 2 — Data Exploration
# ════════════════════════════════════════════════════════════════════════

elif page == "Data Exploration":
    st.title("Data Exploration")

    tab1, tab2, tab3 = st.tabs(
        ["Feature distributions", "Missing values", "Correlation with target"]
    )

    with tab1:
        st.markdown(
            "Pick a feature to compare its distribution between repaid "
            "and defaulted applicants."
        )

        numeric_features = [
            c for c in features
            if c in train.columns and pd.api.types.is_numeric_dtype(train[c])
        ]
        default_idx = numeric_features.index("EXT_SOURCE_2") \
            if "EXT_SOURCE_2" in numeric_features else 0

        feature = st.selectbox("Feature", numeric_features, index=default_idx)

        plot_df = train[[feature, "TARGET"]].sample(
            min(50_000, len(train)), random_state=42
        )
        plot_df["TARGET"] = plot_df["TARGET"].map({0: "Repaid", 1: "Default"})

        fig = px.histogram(
            plot_df, x=feature, color="TARGET", barmode="overlay",
            histnorm="percent", nbins=50,
            color_discrete_map={"Repaid": "#1D9E75", "Default": "#E24B4A"},
            opacity=0.6,
        )
        fig.update_layout(yaxis_title="Percent within group")
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        if feat_meta.empty:
            st.info("feature_metadata.csv not found.")
        else:
            top_missing = feat_meta.sort_values(
                "missing_pct", ascending=False
            ).head(25)

            if top_missing["missing_pct"].max() == 0:
                st.success(
                    "0% missing values across all features — the dataset was "
                    "fully imputed during feature engineering, so there's "
                    "nothing left to plot here."
                )
            else:
                fig = px.bar(
                    top_missing, x="missing_pct", y="feature",
                    orientation="h", text_auto=".1f",
                )
                fig.update_layout(
                    yaxis=dict(autorange="reversed"),
                    xaxis_title="Missing %", height=600,
                )
                st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.markdown(
            "Top features by absolute Pearson correlation with `TARGET` "
            "(computed on a 50k-row sample of the training set)."
        )
        sample = train.sample(min(50_000, len(train)), random_state=42)
        numeric_cols = [
            c for c in features
            if c in sample.columns and pd.api.types.is_numeric_dtype(sample[c])
        ]
        corr = sample[numeric_cols + ["TARGET"]].corr()["TARGET"].drop("TARGET")
        corr = corr.reindex(corr.abs().sort_values(ascending=False).index).head(20)

        fig = px.bar(
            x=corr.values, y=corr.index, orientation="h",
            text_auto=".3f",
            color=corr.values, color_continuous_scale="RdBu_r",
        )
        fig.update_layout(
            yaxis=dict(autorange="reversed"),
            xaxis_title="Correlation with TARGET",
            coloraxis_showscale=False, height=600,
        )
        st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════
# PAGE 3 — Model Performance
# ════════════════════════════════════════════════════════════════════════

elif page == "Model Performance":
    st.title("Model Performance")

    weighted_oof = sum(w * oof[name] for w, name in zip(weights, oof.keys()))

    tab1, tab2, tab3 = st.tabs(["ROC curves", "Feature importance", "Confusion matrix"])

    with tab1:
        fig = go.Figure()
        for name, preds in {**oof, "Ensemble": weighted_oof}.items():
            fpr, tpr, _ = roc_curve(y_train, preds)
            auc = roc_auc_score(y_train, preds)
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr, mode="lines",
                name=f"{name} (AUC={auc:.4f})",
                line=dict(width=3 if name == "Ensemble" else 1.5),
            ))
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            line=dict(dash="dash", color="gray"), name="Random",
        ))
        fig.update_layout(
            xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
            height=550,
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        lgb_model = models.get("LightGBM")
        if lgb_model is None:
            st.info("`lgb_final.pkl` not found — feature importance unavailable.")
        else:
            importance = pd.DataFrame({
                "feature": features,
                "importance": lgb_model.feature_importances_,
            }).sort_values("importance", ascending=False).head(25)

            fig = px.bar(
                importance, x="importance", y="feature", orientation="h",
            )
            fig.update_layout(
                yaxis=dict(autorange="reversed"), height=650,
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        threshold = st.slider("Decision threshold", 0.0, 1.0, 0.5, 0.01)
        preds_binary = (weighted_oof >= threshold).astype(int)
        cm = confusion_matrix(y_train, preds_binary)

        fig = px.imshow(
            cm, text_auto=True,
            x=["Predicted: Repaid", "Predicted: Default"],
            y=["Actual: Repaid", "Actual: Default"],
            color_continuous_scale="Blues",
        )
        fig.update_layout(height=450)
        st.plotly_chart(fig, use_container_width=True)

        tn, fp, fn, tp = cm.ravel()
        c1, c2, c3 = st.columns(3)
        c1.metric("Precision", f"{tp / (tp + fp):.3f}" if (tp + fp) else "—")
        c2.metric("Recall", f"{tp / (tp + fn):.3f}" if (tp + fn) else "—")
        c3.metric("False positive rate", f"{fp / (fp + tn):.3f}" if (fp + tn) else "—")
        st.caption(
            "Note: at the imbalance level of this dataset, a 0.5 threshold "
            "usually flags almost nothing as default. Try lowering it."
        )


# ════════════════════════════════════════════════════════════════════════
# PAGE 4 — Applicant Risk Explorer
# ════════════════════════════════════════════════════════════════════════

elif page == "Applicant Risk Explorer":
    st.title("Applicant Risk Explorer")
    st.markdown("Pick an existing test-set applicant to see their predicted risk and what drives it.")

    ids = test_fs["SK_ID_CURR"].tolist() if "SK_ID_CURR" in test_fs.columns else test["SK_ID_CURR"].tolist()
    sk_id = st.selectbox("SK_ID_CURR", ids)

    row_fs = test_fs.loc[test_fs["SK_ID_CURR"] == sk_id, features]
    row_full = test.loc[test["SK_ID_CURR"] == sk_id]

    if row_fs.empty:
        st.warning("Applicant not found.")
        st.stop()

    blend, per_model = ensemble_predict(models, weights, row_fs)
    score = float(blend[0])
    band, color = risk_band(score)

    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted default probability", f"{score:.1%}")
    c2.markdown(f"### :{color}[{band}]")
    with c3:
        for name, proba in per_model.items():
            st.caption(f"{name}: {proba[0]:.1%}")

    st.subheader("Key applicant attributes")
    display_cols = [
        c for c in [
            "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
            "AGE_YEARS", "EMPLOYMENT_YEARS",
            "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
            "CNT_CHILDREN", "CNT_FAM_MEMBERS",
        ]
        if c in row_full.columns
    ]
    if display_cols:
        st.dataframe(row_full[display_cols], hide_index=True, use_container_width=True)
    else:
        st.info("No human-readable columns matched in final_test — showing raw model features instead.")
        st.dataframe(row_fs, hide_index=True, use_container_width=True)

    st.subheader("What's driving this prediction (SHAP)")
    lgb_model = models.get("LightGBM")
    if lgb_model is None:
        st.info("`lgb_final.pkl` not found — SHAP explanation unavailable.")
    else:
        explainer = get_shap_explainer(lgb_model)
        shap_values = explainer.shap_values(row_fs)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        contrib = pd.DataFrame({
            "feature": features,
            "shap_value": shap_values[0],
            "feature_value": row_fs.iloc[0].values,
        })
        contrib["abs"] = contrib["shap_value"].abs()
        top = contrib.sort_values("abs", ascending=False).head(15)

        fig = px.bar(
            top.sort_values("shap_value"),
            x="shap_value", y="feature", orientation="h",
            color="shap_value", color_continuous_scale="RdBu_r",
            hover_data=["feature_value"],
        )
        fig.update_layout(
            coloraxis_showscale=False, height=550,
            xaxis_title="Contribution to risk (SHAP value)",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Positive values push the prediction toward higher default risk; negative values push it lower.")


# ════════════════════════════════════════════════════════════════════════
# PAGE 5 — New Application
# ════════════════════════════════════════════════════════════════════════

elif page == "New Application":
    st.title("New Application — Quick Risk Estimate")
    st.warning(
        "This form covers the **application-level** fields only. Bureau, "
        "previous-loan, and repayment-history features (which make up most "
        "of the model's inputs) are filled with population medians, since "
        "this applicant has no history yet. Treat the result as a rough "
        "estimate, not the full model score — for existing applicants, use "
        "the **Applicant Risk Explorer** instead."
    )

    # Population medians as the baseline feature vector
    base = train_fs[features].median(numeric_only=True)
    input_vector = base.copy()

    # (label, column candidates, min, max, default, step)
    form_fields = [
        ("Annual income", ["AMT_INCOME_TOTAL"], 0.0, 1_000_000.0, 150_000.0, 5_000.0),
        ("Credit amount", ["AMT_CREDIT"], 0.0, 2_000_000.0, 500_000.0, 5_000.0),
        ("Annuity (monthly payment)", ["AMT_ANNUITY"], 0.0, 100_000.0, 25_000.0, 500.0),
        ("Goods price", ["AMT_GOODS_PRICE"], 0.0, 2_000_000.0, 450_000.0, 5_000.0),
        ("Age (years)", ["AGE_YEARS"], 18.0, 75.0, 35.0, 1.0),
        ("Years employed", ["EMPLOYMENT_YEARS"], 0.0, 45.0, 5.0, 0.5),
        ("EXT_SOURCE_1", ["EXT_SOURCE_1"], 0.0, 1.0, 0.5, 0.01),
        ("EXT_SOURCE_2", ["EXT_SOURCE_2"], 0.0, 1.0, 0.5, 0.01),
        ("EXT_SOURCE_3", ["EXT_SOURCE_3"], 0.0, 1.0, 0.5, 0.01),
        ("Number of children", ["CNT_CHILDREN"], 0.0, 10.0, 0.0, 1.0),
        ("Family members", ["CNT_FAM_MEMBERS"], 1.0, 10.0, 2.0, 1.0),
    ]

    cols = st.columns(2)
    for i, (label, candidates, lo, hi, default, step) in enumerate(form_fields):
        target_col = next((c for c in candidates if c in input_vector.index), None)
        if target_col is None:
            continue
        with cols[i % 2]:
            val = st.number_input(label, min_value=lo, max_value=hi, value=default, step=step)
            input_vector[target_col] = val

    # Recompute simple ratio features if both inputs and the ratio column exist
    def set_ratio(name, num, den):
        if name in input_vector.index and num in input_vector.index and den in input_vector.index:
            denom = input_vector[den]
            input_vector[name] = input_vector[num] / denom if denom else 0.0

    set_ratio("CREDIT_TO_INCOME_RATIO", "AMT_CREDIT", "AMT_INCOME_TOTAL")
    set_ratio("ANNUITY_TO_INCOME_RATIO", "AMT_ANNUITY", "AMT_INCOME_TOTAL")
    set_ratio("PAYMENT_RATE", "AMT_ANNUITY", "AMT_CREDIT")
    set_ratio("CREDIT_TO_GOODS_RATIO", "AMT_CREDIT", "AMT_GOODS_PRICE")

    def set_if(name, value):
        if name in input_vector.index:
            input_vector[name] = value

    # FIX: EXT_SOURCE-derived combo features stayed frozen at the population
    # median, even though they're some of the strongest predictors. Since the
    # user provided real EXT_SOURCE_1/2/3 values, recompute these and clear
    # the "_MISSING" flags (they were 1 at the median because EXT_SOURCE_1 is
    # missing for >50% of applicants — but here it's no longer missing).
    ext_cols = [c for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"] if c in input_vector.index]
    if ext_cols:
        ext_vals = input_vector[ext_cols].astype(float)
        set_if("EXT_SOURCE_MEAN", ext_vals.mean())
        set_if("EXT_SOURCE_STD", ext_vals.std(ddof=0))
        set_if("EXT_SOURCE_MIN", ext_vals.min())
        set_if("EXT_SOURCE_MAX", ext_vals.max())
        set_if("EXT_SOURCE_PRODUCT", ext_vals.prod())
        # Approximation: original weighting scheme isn't saved, simple mean used
        set_if("EXT_SOURCE_WEIGHTED", ext_vals.mean())

        for c in ["EXT_SOURCE_1_MISSING", "EXT_SOURCE_2_MISSING", "EXT_SOURCE_3_MISSING"]:
            set_if(c, 0)

    # FIX: AGE_YEARS / EMPLOYMENT_YEARS-derived ratios were also frozen at
    # the population median. Recompute them from the form's age/employment.
    if "AGE_YEARS" in input_vector.index and "EMPLOYMENT_YEARS" in input_vector.index:
        age = float(input_vector["AGE_YEARS"])
        emp = float(input_vector["EMPLOYMENT_YEARS"])

        set_if("DAYS_BIRTH", -age * 365)
        set_if("DAYS_EMPLOYED", -emp * 365)
        set_if("EMPLOYMENT_TO_AGE_RATIO", emp / age if age else 0.0)
        if "DAYS_BIRTH" in input_vector.index and "DAYS_EMPLOYED" in input_vector.index:
            set_if("DAYS_EMPLOYED_PERC", input_vector["DAYS_EMPLOYED"] / input_vector["DAYS_BIRTH"])

    # FIX: per-person amounts and children ratio, frozen at median otherwise
    if "CNT_FAM_MEMBERS" in input_vector.index:
        fam = float(input_vector["CNT_FAM_MEMBERS"])
        set_ratio("INCOME_PER_PERSON", "AMT_INCOME_TOTAL", "CNT_FAM_MEMBERS")
        set_ratio("CREDIT_PER_PERSON", "AMT_CREDIT", "CNT_FAM_MEMBERS")
        set_ratio("ANNUITY_PER_PERSON", "AMT_ANNUITY", "CNT_FAM_MEMBERS")
        if "CNT_CHILDREN" in input_vector.index:
            set_if("CHILDREN_RATIO", float(input_vector["CNT_CHILDREN"]) / fam if fam else 0.0)

    st.markdown("---")

    if st.button("Estimate risk", type="primary"):
        X_new = pd.DataFrame([input_vector[features]])
        blend, per_model = ensemble_predict(models, weights, X_new)
        score = float(blend[0])
        band, color = risk_band(score)

        c1, c2 = st.columns(2)
        c1.metric("Estimated default probability", f"{score:.1%}")
        c2.markdown(f"### :{color}[{band}]")

        with st.expander("Per-model breakdown"):
            for name, proba in per_model.items():
                st.write(f"**{name}**: {proba[0]:.1%}")

        lgb_model = models.get("LightGBM")
        if lgb_model is not None:
            explainer = get_shap_explainer(lgb_model)
            shap_values = explainer.shap_values(X_new)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]

            contrib = pd.DataFrame({
                "feature": features,
                "shap_value": shap_values[0],
            })
            contrib["abs"] = contrib["shap_value"].abs()
            top = contrib.sort_values("abs", ascending=False).head(10)

            fig = px.bar(
                top.sort_values("shap_value"),
                x="shap_value", y="feature", orientation="h",
                color="shap_value", color_continuous_scale="RdBu_r",
            )
            fig.update_layout(coloraxis_showscale=False, height=400)
            st.plotly_chart(fig, use_container_width=True)
