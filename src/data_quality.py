"""
Automated Data Quality Assessment
===================================
Config-driven quality checks with structured issue tracking.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import json
from pathlib import Path

from src.config_loader import load_config, get_path
from src.logger import get_logger

log = get_logger()


CROSS_FIELD_RULES = [
    ("stillbirth implies no BF", lambda d: (d["stillbirth"] == 1) & (d["early_bf_initiation"] == 1)),
    ("stillbirth implies live_birth=0", lambda d: (d["stillbirth"] == 1) & (d["live_birth"] == 1)),
    ("preterm consistent with GA", lambda d: ((d["preterm_birth"] == 1) & (d["gestational_age_weeks"] >= 37)) | ((d["preterm_birth"] == 0) & (d["gestational_age_weeks"] < 37))),
    ("LBW consistent with BW", lambda d: ((d["low_birth_weight"] == 1) & (d["birthweight_g"] >= 2500)) | ((d["low_birth_weight"] == 0) & (d["birthweight_g"] < 2500))),
    ("delivery after enrollment", lambda d: pd.to_datetime(d["delivery_date"]) < pd.to_datetime(d["enrollment_date"])),
]


def run_quality_assessment(df: pd.DataFrame) -> tuple:
    """Run all quality checks, return (issues_df, summary_dict)."""
    cfg = load_config()
    rules = cfg["quality"]["domain_rules"]
    iqr_k = cfg["quality"]["iqr_multiplier"]
    issues = []

    log.info("Running data quality assessment...")

    # 1. Completeness
    key_fields = ["maternal_age", "hemoglobin_gdl", "gestational_age_weeks",
                  "birthweight_g", "anc_visits", "delivery_mode", "live_birth"]
    for f in key_fields:
        missing = df[df[f].isna()]
        for _, row in missing.iterrows():
            issues.append({"check": "completeness", "field": f, "subject_id": row["subject_id"],
                           "site": row["site"], "detail": f"Missing {f}", "severity": "high"})

    # 2. Duplicates
    dup_mask = df.duplicated(subset=["subject_id"], keep=False)
    for sid in df[dup_mask]["subject_id"].unique():
        issues.append({"check": "duplicate", "field": "subject_id", "subject_id": sid,
                        "site": df[df["subject_id"] == sid]["site"].iloc[0],
                        "detail": f"Duplicate: {sid}", "severity": "high"})

    # 3. Domain ranges (from config)
    field_map = {
        "maternal_age": "maternal_age", "height_cm": "height_cm",
        "weight_kg": "weight_kg_prepregnancy", "bmi": "bmi_prepregnancy",
        "muac_cm": "muac_cm", "hemoglobin_gdl": "hemoglobin_gdl",
        "anc_visits": "anc_visits", "gestational_age_weeks": "gestational_age_weeks",
        "birthweight_g": "birthweight_g", "birth_length_cm": "birth_length_cm",
        "head_circumference_cm": "head_circumference_cm",
        "apgar_1min": "apgar_1min", "apgar_5min": "apgar_5min", "epds_score": "epds_score",
    }
    for cfg_key, col in field_map.items():
        if cfg_key not in rules or col not in df.columns:
            continue
        lo, hi = rules[cfg_key]["min"], rules[cfg_key]["max"]
        valid = df[col].dropna()
        bad = valid[(valid < lo) | (valid > hi)]
        for idx in bad.index:
            issues.append({"check": "domain_range", "field": col, "subject_id": df.loc[idx, "subject_id"],
                           "site": df.loc[idx, "site"],
                           "detail": f"{col}={bad[idx]} outside [{lo},{hi}]", "severity": "high"})

    # 4. IQR outliers per site
    numeric_fields = ["birthweight_g", "gestational_age_weeks", "hemoglobin_gdl", "bmi_prepregnancy"]
    for f in numeric_fields:
        for site in df["site"].unique():
            s = df[df["site"] == site][f].dropna()
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            out = s[(s < q1 - iqr_k * iqr) | (s > q3 + iqr_k * iqr)]
            for idx in out.index:
                issues.append({"check": "statistical_outlier", "field": f,
                               "subject_id": df.loc[idx, "subject_id"], "site": site,
                               "detail": f"{f}={out[idx]:.1f} IQR outlier", "severity": "medium"})

    # 5. Cross-field consistency
    for name, cond in CROSS_FIELD_RULES:
        try:
            mask = cond(df)
            for idx in df[mask].index:
                issues.append({"check": "cross_field", "field": name,
                               "subject_id": df.loc[idx, "subject_id"], "site": df.loc[idx, "site"],
                               "detail": f"Rule violated: {name}", "severity": "medium"})
        except Exception:
            pass

    issues_df = pd.DataFrame(issues)

    # Compute completeness by site
    completeness = {}
    for site in df["site"].unique():
        s = df[df["site"] == site]
        completeness[site] = round((1 - s[key_fields].isna().mean().mean()) * 100, 1)

    summary = {
        "total_records": len(df),
        "total_issues": len(issues_df),
        "affected_subjects": int(issues_df["subject_id"].nunique()) if len(issues_df) else 0,
        "by_type": issues_df["check"].value_counts().to_dict() if len(issues_df) else {},
        "by_severity": issues_df["severity"].value_counts().to_dict() if len(issues_df) else {},
        "completeness_by_site": completeness,
        "timestamp": datetime.now().isoformat(),
    }

    log.info(f"Detected {len(issues_df)} issues across {summary['affected_subjects']} subjects")
    return issues_df, summary


def clean_dataset(df: pd.DataFrame) -> tuple:
    """Apply automated cleaning. Returns (cleaned_df, n_corrections, improvement_pct)."""
    cfg = load_config()
    rules = cfg["quality"]["domain_rules"]
    df_c = df.copy()
    corrections = 0

    # Remove duplicates
    before = len(df_c)
    df_c = df_c.drop_duplicates(subset=["subject_id"], keep="first")
    corrections += before - len(df_c)
    log.info(f"Removed {before - len(df_c)} duplicates")

    # Nullify out-of-range values
    field_map = {"gestational_age_weeks": "gestational_age_weeks", "birthweight_g": "birthweight_g",
                 "hemoglobin_gdl": "hemoglobin_gdl", "weight_kg": "weight_kg_prepregnancy"}
    for cfg_key, col in field_map.items():
        if cfg_key not in rules or col not in df_c.columns:
            continue
        lo, hi = rules[cfg_key]["min"], rules[cfg_key]["max"]
        mask = (df_c[col] < lo) | (df_c[col] > hi)
        n_fix = mask.sum()
        if n_fix:
            df_c.loc[mask, col] = np.nan
            corrections += n_fix

    # Impute with site medians
    numeric = df_c.select_dtypes(include=[np.number]).columns
    for site in df_c["site"].unique():
        m = df_c["site"] == site
        for col in numeric:
            n_miss = df_c.loc[m, col].isna().sum()
            if n_miss:
                df_c.loc[m, col] = df_c.loc[m, col].fillna(df_c.loc[m, col].median())
                corrections += n_miss

    # Recalculate derived fields
    df_c["preterm_birth"] = (df_c["gestational_age_weeks"] < 37).astype(int)
    df_c["low_birth_weight"] = (df_c["birthweight_g"] < 2500).astype(int)
    df_c["anemia"] = (df_c["hemoglobin_gdl"] < 11.0).astype(int)

    # Fix date inconsistencies
    df_c["enrollment_date"] = pd.to_datetime(df_c["enrollment_date"])
    df_c["delivery_date"] = pd.to_datetime(df_c["delivery_date"])
    bad_dates = df_c["delivery_date"] < df_c["enrollment_date"]
    for idx in df_c[bad_dates].index:
        ga = df_c.loc[idx, "gestational_age_weeks"]
        df_c.loc[idx, "delivery_date"] = df_c.loc[idx, "enrollment_date"] + pd.Timedelta(days=int(ga * 7 - 80))
    corrections += bad_dates.sum()

    orig = 1 - df.select_dtypes(include=[np.number]).isna().mean().mean()
    cleaned = 1 - df_c.select_dtypes(include=[np.number]).isna().mean().mean()
    improvement = (cleaned - orig) * 100

    log.info(f"Applied {corrections} corrections | Completeness: {orig*100:.1f}% → {cleaned*100:.1f}%")

    # Save
    out = get_path("processed_data")
    out.mkdir(parents=True, exist_ok=True)
    df_c.to_csv(out / "harmonized_final.csv", index=False)

    return df_c, int(corrections), round(improvement, 1)
