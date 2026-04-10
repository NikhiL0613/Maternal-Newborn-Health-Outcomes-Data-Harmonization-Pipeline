"""
Epidemiological & Biostatistical Analysis
==========================================
- Logistic regression with odds ratios and CIs
- Leave-one-site-out cross-validation (generalizability test)
- Survival analysis (Kaplan-Meier + Cox PH)
- Honest model reporting — no circular features
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix, roc_curve, accuracy_score
import statsmodels.api as sm
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import json
import warnings

from src.config_loader import load_config, get_path
from src.logger import get_logger

warnings.filterwarnings("ignore")
log = get_logger()

PALETTE = ["#264653", "#2A9D8F", "#E9C46A", "#F4A261", "#E76F51"]


def _prepare(df):
    """Prepare feature matrix — PRE-DELIVERY features only (honest model)."""
    df = df.copy()
    le_edu = LabelEncoder().fit(df["education_level"].astype(str))
    df["edu_enc"] = le_edu.transform(df["education_level"].astype(str))
    le_w = LabelEncoder().fit(df["wealth_quintile"].astype(str))
    df["wealth_enc"] = le_w.transform(df["wealth_quintile"].astype(str))

    features = [
        "maternal_age", "parity", "bmi_prepregnancy", "height_cm",
        "hemoglobin_gdl", "anc_visits", "anemia", "hiv_status",
        "malaria_in_pregnancy", "gestational_diabetes", "hypertensive_disorder",
        "preeclampsia", "edu_enc", "wealth_enc", "muac_cm",
    ]
    df_m = df.dropna(subset=features).copy()
    return df_m, df_m[features].values, features


def run_logistic_regression(df, out_dir):
    """Epidemiological logistic regression with proper ORs."""
    log.info("Running logistic regression analysis...")
    out_dir.mkdir(parents=True, exist_ok=True)
    df_m, X, features = _prepare(df)
    results = {}

    outcomes = {
        "preterm_birth": "Preterm Birth", "low_birth_weight": "Low Birth Weight",
        "stillbirth": "Stillbirth", "nicu_admission": "NICU Admission",
    }

    for col, label in outcomes.items():
        y = df_m[col].values
        if y.sum() < 20:
            continue
        X_sm = sm.add_constant(X)
        model = sm.Logit(y, X_sm).fit(disp=0, maxiter=200)

        or_df = pd.DataFrame({
            "Variable": ["Intercept"] + features,
            "OR": np.exp(model.params),
            "CI_Lower": np.exp(model.conf_int()[:, 0]),
            "CI_Upper": np.exp(model.conf_int()[:, 1]),
            "P_Value": model.pvalues,
        })
        or_df.to_csv(out_dir / f"odds_ratios_{col}.csv", index=False)

        sig = or_df[(or_df["P_Value"] < 0.05) & (or_df["Variable"] != "Intercept")]
        log.info(f"{label}: AIC={model.aic:.0f}, {len(sig)} significant predictors")
        results[col] = {"aic": model.aic, "pseudo_r2": model.prsquared,
                        "significant": sig["Variable"].tolist()}

    return results


def run_predictive_models(df, out_dir):
    """
    Honest predictive modeling:
    1. Standard 5-fold CV (within all sites)
    2. Leave-one-site-out CV (generalizability)
    """
    log.info("Running predictive models with honest validation...")
    cfg = load_config()
    out_dir.mkdir(parents=True, exist_ok=True)
    df_m, X, features = _prepare(df)
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)
    held_out = cfg["modeling"]["held_out_site"]

    outcomes = {
        "low_birth_weight": "Low Birth Weight (<2500g)",
        "preterm_birth": "Preterm Birth (<37 wk)",
    }

    all_results = {}

    for col, label in outcomes.items():
        y = df_m[col].values
        prev = y.mean()
        log.info(f"── {label} | Prevalence: {prev:.1%} ──")

        models = {
            "Logistic Regression": LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced", random_state=42),
            "Gradient Boosting": GradientBoostingClassifier(
                n_estimators=int(cfg["modeling"]["models"]["gradient_boosting"]["n_estimators"]),
                max_depth=int(cfg["modeling"]["models"]["gradient_boosting"]["max_depth"]),
                learning_rate=cfg["modeling"]["models"]["gradient_boosting"]["learning_rate"],
                subsample=cfg["modeling"]["models"]["gradient_boosting"]["subsample"], random_state=42),
            "Random Forest": RandomForestClassifier(
                n_estimators=int(cfg["modeling"]["models"]["random_forest"]["n_estimators"]),
                max_depth=int(cfg["modeling"]["models"]["random_forest"]["max_depth"]),
                class_weight="balanced_subsample",
                min_samples_leaf=int(cfg["modeling"]["models"]["random_forest"]["min_samples_leaf"]),
                random_state=42, n_jobs=-1),
        }

        cv = StratifiedKFold(n_splits=cfg["modeling"]["cv_folds"], shuffle=True, random_state=42)
        outcome_res = {}

        for mname, model in models.items():
            # Standard CV
            acc = cross_val_score(model, X_s, y, cv=cv, scoring="accuracy")
            auc = cross_val_score(model, X_s, y, cv=cv, scoring="roc_auc")
            f1 = cross_val_score(model, X_s, y, cv=cv, scoring="f1")

            # Leave-one-site-out
            train_mask = df_m["site"] != held_out
            test_mask = df_m["site"] == held_out
            if test_mask.sum() > 0:
                model_clone = type(model)(**model.get_params())
                model_clone.fit(X_s[train_mask], y[train_mask])
                y_test = y[test_mask]
                y_pred_test = model_clone.predict(X_s[test_mask])
                y_prob_test = model_clone.predict_proba(X_s[test_mask])[:, 1]
                loso_acc = accuracy_score(y_test, y_pred_test)
                loso_auc = roc_auc_score(y_test, y_prob_test) if len(np.unique(y_test)) > 1 else 0
            else:
                loso_acc = loso_auc = 0

            log.info(f"  {mname}: CV-Acc={acc.mean():.3f}, CV-AUC={auc.mean():.3f}, "
                     f"LOSO-Acc={loso_acc:.3f}, LOSO-AUC={loso_auc:.3f}")

            outcome_res[mname] = {
                "cv_accuracy": round(float(acc.mean()), 4),
                "cv_auc": round(float(auc.mean()), 4),
                "cv_f1": round(float(f1.mean()), 4),
                "loso_accuracy": round(float(loso_acc), 4),
                "loso_auc": round(float(loso_auc), 4),
                "cv_acc_folds": [round(float(a), 4) for a in acc],
            }

        # Best model — full fit for plots
        best_name = max(outcome_res, key=lambda k: outcome_res[k]["cv_auc"])
        best = models[best_name]
        best.fit(X_s, y)
        y_prob = best.predict_proba(X_s)[:, 1]
        y_pred = best.predict(X_s)

        imp = best.feature_importances_ if hasattr(best, "feature_importances_") else np.abs(best.coef_[0])
        feat_imp = pd.DataFrame({"Feature": features, "Importance": imp}).sort_values("Importance", ascending=False)

        # ── Plot ──
        fig, axes = plt.subplots(2, 2, figsize=(14, 11))
        fig.suptitle(f"{label} — Honest Pre-Delivery Prediction\n"
                     f"Best: {best_name} | CV-AUC={outcome_res[best_name]['cv_auc']:.3f} | "
                     f"LOSO-AUC={outcome_res[best_name]['loso_auc']:.3f}",
                     fontsize=13, fontweight="bold", color="#1B4965")

        # ROC
        ax = axes[0, 0]
        fpr, tpr, _ = roc_curve(y, y_prob)
        ax.fill_between(fpr, tpr, alpha=0.12, color=PALETTE[0])
        ax.plot(fpr, tpr, color=PALETTE[0], lw=2.5, label=f"AUC={roc_auc_score(y, y_prob):.3f}")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
        ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title("ROC Curve")
        ax.legend(); ax.grid(True, alpha=0.3)

        # Confusion matrix
        ax = axes[0, 1]
        cm = confusion_matrix(y, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Normal", "Adverse"], yticklabels=["Normal", "Adverse"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion Matrix")

        # Feature importance
        ax = axes[1, 0]
        top = feat_imp.head(10)
        ax.barh(range(len(top)), top["Importance"].values, color=PALETTE[1])
        ax.set_yticks(range(len(top))); ax.set_yticklabels(top["Feature"].values, fontsize=8)
        ax.set_title("Top 10 Features"); ax.invert_yaxis(); ax.grid(True, alpha=0.3, axis="x")

        # Model comparison
        ax = axes[1, 1]
        names = list(outcome_res.keys())
        cv_aucs = [outcome_res[m]["cv_auc"] for m in names]
        loso_aucs = [outcome_res[m]["loso_auc"] for m in names]
        x = np.arange(len(names))
        ax.bar(x - 0.18, cv_aucs, 0.35, label="CV AUC", color=PALETTE[0])
        ax.bar(x + 0.18, loso_aucs, 0.35, label=f"LOSO AUC ({held_out})", color=PALETTE[3])
        ax.set_xticks(x); ax.set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=8)
        ax.set_ylabel("AUC-ROC"); ax.set_title("CV vs Leave-One-Site-Out"); ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        plt.savefig(out_dir / f"model_{col}.png", dpi=150, bbox_inches="tight")
        plt.close()

        all_results[col] = {"label": label, "prevalence": round(float(prev), 4),
                            "best_model": best_name, "models": outcome_res}

    with open(out_dir / "model_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    return all_results


def run_survival_analysis(df, out_dir):
    """Kaplan-Meier and Cox PH for time-to-delivery."""
    log.info("Running survival analysis...")
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = df.dropna(subset=["gestational_age_weeks"]).copy()
    ds["duration"] = ds["gestational_age_weeks"]
    ds["event"] = 1

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    kmf = KaplanMeierFitter()

    # By site
    for i, site in enumerate(ds["site"].unique()):
        sd = ds[ds["site"] == site]
        kmf.fit(sd["duration"], sd["event"], label=site.replace("_", " "))
        kmf.plot_survival_function(ax=axes[0], color=PALETTE[i % len(PALETTE)], lw=2)
    axes[0].axvline(x=37, color="#BF2C34", ls="--", alpha=0.7, label="37 wk")
    axes[0].set_xlabel("Gestational Age (weeks)"); axes[0].set_ylabel("Pr(Continued Pregnancy)")
    axes[0].set_title("Kaplan-Meier by Site"); axes[0].legend(fontsize=7); axes[0].set_xlim(24, 44)

    # By risk group
    ds["risk"] = np.where(
        (ds["anemia"] == 1) | (ds["hypertensive_disorder"] == 1) | (ds["preeclampsia"] == 1),
        "High Risk", "Low Risk")
    for i, grp in enumerate(["Low Risk", "High Risk"]):
        gd = ds[ds["risk"] == grp]
        kmf.fit(gd["duration"], gd["event"], label=grp)
        kmf.plot_survival_function(ax=axes[1], color=["#2D6A4F", "#BF2C34"][i], lw=2)
    lr = logrank_test(ds[ds["risk"] == "Low Risk"]["duration"], ds[ds["risk"] == "High Risk"]["duration"],
                      ds[ds["risk"] == "Low Risk"]["event"], ds[ds["risk"] == "High Risk"]["event"])
    axes[1].set_title(f"KM by Risk (log-rank p={lr.p_value:.2e})")
    axes[1].set_xlabel("Gestational Age (weeks)"); axes[1].legend(); axes[1].set_xlim(24, 44)

    plt.tight_layout()
    plt.savefig(out_dir / "survival_kaplan_meier.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Cox PH
    cox_feats = ["maternal_age", "parity", "bmi_prepregnancy", "hemoglobin_gdl",
                 "anc_visits", "anemia", "hypertensive_disorder", "preeclampsia",
                 "gestational_diabetes", "malaria_in_pregnancy"]
    dc = ds[["duration", "event"] + cox_feats].dropna()
    cph = CoxPHFitter()
    cph.fit(dc, duration_col="duration", event_col="event")
    cph.summary.to_csv(out_dir / "cox_ph_summary.csv")

    # Forest plot
    fig, ax = plt.subplots(figsize=(10, 7))
    cs = cph.summary
    hr = np.exp(cs["coef"])
    ci_l = np.exp(cs["coef"] - 1.96 * cs["se(coef)"])
    ci_h = np.exp(cs["coef"] + 1.96 * cs["se(coef)"])
    colors = ["#BF2C34" if p < 0.05 else "#5FA8D3" for p in cs["p"]]
    for i, (lo, hi) in enumerate(zip(ci_l, ci_h)):
        ax.plot([lo, hi], [i, i], color=colors[i], lw=1.5)
    ax.scatter(hr, range(len(hr)), c=colors, s=60, zorder=5)
    ax.axvline(x=1.0, color="black", lw=0.8)
    ax.set_yticks(range(len(hr))); ax.set_yticklabels(cs.index, fontsize=9)
    ax.set_xlabel("Hazard Ratio (95% CI)")
    ax.set_title("Cox PH Forest Plot", fontweight="bold", color="#1B4965")
    ax.invert_yaxis(); ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(out_dir / "survival_cox_forest.png", dpi=150, bbox_inches="tight")
    plt.close()

    log.info(f"Cox concordance: {cph.concordance_index_:.4f} | Log-rank p={lr.p_value:.2e}")
    return {"concordance": float(cph.concordance_index_), "logrank_p": float(lr.p_value)}


def generate_site_comparison(df, out_dir):
    """Multi-site comparison dashboard."""
    log.info("Generating site comparison plots...")
    out_dir.mkdir(parents=True, exist_ok=True)
    sites = df["site"].unique()

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("Multi-Site Maternal & Newborn Health Indicators",
                 fontsize=14, fontweight="bold", color="#1B4965", y=0.98)

    indicators = [
        ("preterm_birth", "Preterm Birth Rate (%)"),
        ("low_birth_weight", "Low Birth Weight Rate (%)"),
        ("anemia", "Anemia Prevalence (%)"),
    ]

    for idx, (col, title) in enumerate(indicators):
        ax = axes[0, idx]
        rates = df.groupby("site")[col].mean() * 100
        bars = ax.bar(range(len(rates)), rates.values, color=PALETTE[:len(rates)])
        ax.set_xticks(range(len(rates)))
        ax.set_xticklabels([s.replace("_", "\n") for s in rates.index], fontsize=7)
        ax.set_ylabel("%"); ax.set_title(title); ax.grid(True, alpha=0.3, axis="y")
        for b, v in zip(bars, rates.values):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{v:.1f}%", ha="center", fontsize=8)

    # Birthweight boxplots
    ax = axes[1, 0]
    for i, site in enumerate(sites):
        sd = df[df["site"] == site]["birthweight_g"].dropna()
        bp = ax.boxplot(sd.values, positions=[i], widths=0.6, patch_artist=True, showfliers=False)
        bp["boxes"][0].set_facecolor(PALETTE[i % len(PALETTE)])
        bp["boxes"][0].set_alpha(0.7)
    ax.axhline(y=2500, color="#BF2C34", ls="--", alpha=0.7)
    ax.set_xticks(range(len(sites)))
    ax.set_xticklabels([s.replace("_", " ") for s in sites], fontsize=7, rotation=20)
    ax.set_ylabel("Birthweight (g)"); ax.set_title("Birthweight Distribution")

    # ANC coverage
    ax = axes[1, 1]
    anc4 = df.groupby("site").apply(lambda x: (x["anc_visits"] >= 4).mean()) * 100
    bars = ax.bar(range(len(anc4)), anc4.values, color=PALETTE[:len(anc4)])
    ax.set_xticks(range(len(anc4)))
    ax.set_xticklabels([s.replace("_", "\n") for s in anc4.index], fontsize=7)
    ax.set_ylabel("%"); ax.set_title("ANC 4+ Coverage (%)"); ax.grid(True, alpha=0.3, axis="y")

    # WAZ distribution
    ax = axes[1, 2]
    for i, site in enumerate(sites):
        sd = df[df["site"] == site]["waz_6months"].dropna()
        ax.hist(sd, bins=30, alpha=0.4, label=site.replace("_", " "), color=PALETTE[i % len(PALETTE)], density=True)
    ax.axvline(x=-2, color="#BF2C34", ls="--", alpha=0.7)
    ax.set_xlabel("WAZ"); ax.set_title("6-Month Growth (WAZ)"); ax.legend(fontsize=6)

    plt.tight_layout()
    plt.savefig(out_dir / "site_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
