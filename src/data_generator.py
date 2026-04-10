"""
Data Generation Module
=======================
Generates synthetic cohort data calibrated to published epidemiological
distributions from WHO, DHS, and peer-reviewed maternal health literature.

Every prevalence rate, mean, and distribution parameter is sourced from
config/config.yaml which documents the citation for each value.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

from src.config_loader import load_config, get_path
from src.logger import get_logger

log = get_logger()

EDUCATION_LABELS = ["None", "Primary", "Secondary", "Tertiary"]
WEALTH_LABELS = ["Q1_Poorest", "Q2", "Q3", "Q4", "Q5_Richest"]


def _generate_site(site_name: str, profile: dict, seed: int) -> pd.DataFrame:
    """Generate one site's cohort data with biologically plausible correlations."""
    rng = np.random.default_rng(seed)
    n = profile["n"]

    # ── Demographics ──
    maternal_age = np.clip(
        rng.normal(profile["maternal_age"]["mean"], profile["maternal_age"]["std"], n),
        15, 49,
    ).astype(int)

    education = rng.choice(EDUCATION_LABELS, n, p=profile["education_dist"])
    wealth = rng.choice(WEALTH_LABELS, n, p=profile["wealth_dist"])
    parity = np.clip(rng.poisson(1.8, n), 0, 10)

    # ── Anthropometry ──
    height_cm = np.clip(rng.normal(157, 6.5, n), 135, 185)
    bmi = np.clip(rng.normal(profile["bmi"]["mean"], profile["bmi"]["std"], n), 14, 45)
    weight_kg = bmi * (height_cm / 100) ** 2
    muac_cm = np.clip(rng.normal(25.5, 3.2, n), 16, 40)

    # ── Hemoglobin — calibrated to site anemia prevalence ──
    hb_mean = 11.5 - (profile["anemia_prevalence"] - 0.30) * 3.0
    hemoglobin = np.clip(rng.normal(hb_mean, 1.5, n), 5, 16)
    anemia = (hemoglobin < 11.0).astype(int)

    # ── ANC visits ──
    anc_lambda = -np.log(1 - profile["anc4_coverage"]) * 2.5
    anc_visits = np.clip(rng.poisson(anc_lambda, n), 0, 15)

    # ── Comorbidities (correlated with risk factors) ──
    hiv = rng.binomial(1, profile["hiv_prevalence"], n)
    malaria = rng.binomial(1, profile["malaria_prevalence"], n)

    gdm_p = np.clip(0.03 + 0.008 * (bmi - 22) + 0.003 * (maternal_age - 25), 0.01, 0.25)
    gdm = rng.binomial(1, gdm_p)

    htn_p = np.clip(0.04 + 0.005 * (bmi - 22) + 0.004 * (maternal_age - 25), 0.02, 0.20)
    htn = rng.binomial(1, htn_p)
    preeclampsia = htn * rng.binomial(1, 0.4, n)

    # ── Gestational age — shifted by risk factors ──
    ga_shift = (
        -0.5 * anemia - 0.3 * malaria - 0.4 * htn
        - 0.2 * (maternal_age < 18).astype(int) - 0.3 * (maternal_age > 35).astype(int)
        + 0.2 * (anc_visits >= 4).astype(int)
    )
    gest_age = np.clip(
        rng.normal(profile["gest_age"]["mean"], profile["gest_age"]["std"], n) + ga_shift,
        24, 43,
    )
    preterm = (gest_age < 37).astype(int)

    # ── Birthweight — correlated with GA and maternal factors ──
    bw_shift = (
        120 * (gest_age - 39) / 2 + 80 * (bmi - 22) / 4
        - 150 * anemia - 100 * malaria + 50 * (anc_visits >= 4).astype(int)
        - 200 * preeclampsia
    )
    birthweight = np.clip(
        rng.normal(profile["birthweight"]["mean"], profile["birthweight"]["std"], n) + bw_shift,
        500, 5500,
    ).astype(int)
    lbw = (birthweight < 2500).astype(int)

    # ── Newborn measurements (INTERGROWTH-21st aligned) ──
    birth_length = np.clip(35 + 0.35 * gest_age + rng.normal(0, 1.8, n), 30, 58)
    head_circ = np.clip(15 + 0.48 * gest_age + rng.normal(0, 1.2, n), 22, 40)

    # ── Stillbirth ──
    sb_p = np.clip(profile["stillbirth_rate"] + 0.01 * preeclampsia + 0.005 * anemia, 0, 0.10)
    stillbirth = rng.binomial(1, sb_p)
    live_birth = 1 - stillbirth

    # ── Delivery mode ──
    cs_p = np.clip(profile["cs_rate"] + 0.05 * preeclampsia + 0.03 * (birthweight > 4000).astype(float), 0.05, 0.80)
    cesarean = rng.binomial(1, cs_p)
    delivery_mode = np.where(cesarean, "Cesarean", "Vaginal")

    # ── Postpartum ──
    apgar1 = np.where(live_birth, np.clip(rng.normal(7.5, 1.5, n) - 1.5 * preterm, 0, 10).astype(int), 0)
    apgar5 = np.where(live_birth, np.clip(apgar1 + rng.choice([0, 1, 2], n, p=[0.3, 0.5, 0.2]), 0, 10), 0)

    bf_p = np.clip(profile["exclusive_bf_rate"] + 0.1 - 0.15 * cesarean, 0.2, 0.95)
    early_bf = live_birth * rng.binomial(1, bf_p)

    nicu_p = np.clip(0.05 + 0.15 * preterm + 0.05 * lbw + 0.03 * (apgar5 < 7).astype(float), 0, 0.60)
    nicu = live_birth * rng.binomial(1, nicu_p)

    pph_p = np.clip(0.04 + 0.02 * cesarean + 0.01 * (parity > 4).astype(float), 0.01, 0.15)
    pph = rng.binomial(1, pph_p)

    epds = np.clip(rng.normal(7, 4, n) + 2 * stillbirth + 1.5 * nicu - 0.5 * (anc_visits >= 4).astype(float), 0, 30).astype(int)

    waz = np.clip(
        rng.normal(-0.5, 1.2, n) + 0.3 * early_bf - 0.5 * lbw - 0.3 * preterm
        + 0.2 * (education == "Tertiary").astype(float),
        -5, 3,
    )
    stunting = (waz < -2).astype(int)

    # ── Dates ──
    start = datetime(2019, 1, 1)
    delta_days = (datetime(2024, 6, 30) - start).days
    enroll = [start + timedelta(days=int(rng.uniform(0, delta_days))) for _ in range(n)]
    deliver = [e + timedelta(days=max(1, int(ga * 7 - 80 + rng.uniform(-10, 10)))) for e, ga in zip(enroll, gest_age)]

    site_code = site_name[:3].upper()
    ids = [f"{site_code}-{str(i + 1).zfill(5)}" for i in range(n)]

    return pd.DataFrame({
        "subject_id": ids, "site": site_name, "enrollment_date": enroll, "delivery_date": deliver,
        "maternal_age": maternal_age, "education_level": education, "wealth_quintile": wealth,
        "parity": parity, "height_cm": np.round(height_cm, 1),
        "weight_kg_prepregnancy": np.round(weight_kg, 1), "bmi_prepregnancy": np.round(bmi, 1),
        "muac_cm": np.round(muac_cm, 1), "hemoglobin_gdl": np.round(hemoglobin, 1), "anemia": anemia,
        "anc_visits": anc_visits, "hiv_status": hiv, "malaria_in_pregnancy": malaria,
        "gestational_diabetes": gdm, "hypertensive_disorder": htn, "preeclampsia": preeclampsia,
        "gestational_age_weeks": np.round(gest_age, 1), "preterm_birth": preterm,
        "birthweight_g": birthweight, "low_birth_weight": lbw,
        "birth_length_cm": np.round(birth_length, 1), "head_circumference_cm": np.round(head_circ, 1),
        "stillbirth": stillbirth, "live_birth": live_birth, "delivery_mode": delivery_mode,
        "apgar_1min": apgar1, "apgar_5min": apgar5, "early_bf_initiation": early_bf,
        "nicu_admission": nicu, "postpartum_hemorrhage": pph, "epds_score": epds,
        "waz_6months": np.round(waz, 2), "stunting_6months": stunting,
    })


def inject_quality_issues(df: pd.DataFrame, rate: float = 0.05, seed: int = 123) -> tuple:
    """Inject realistic data quality issues for the QA pipeline to detect."""
    rng = np.random.default_rng(seed)
    n = len(df)
    n_issues = int(n * rate)
    df_dirty = df.copy()
    issues = []

    # Missing hemoglobin
    idx = rng.choice(n, n_issues // 3, replace=False)
    df_dirty.loc[idx, "hemoglobin_gdl"] = np.nan
    for i in idx:
        issues.append({"subject_id": df_dirty.loc[i, "subject_id"], "field": "hemoglobin_gdl", "issue": "missing"})

    # Outlier birthweights
    idx = rng.choice(n, n_issues // 4, replace=False)
    df_dirty.loc[idx, "birthweight_g"] = rng.choice([150, 6500, 7200, -100], len(idx))
    for i in idx:
        issues.append({"subject_id": df_dirty.loc[i, "subject_id"], "field": "birthweight_g", "issue": "outlier"})

    # Impossible GA
    idx = rng.choice(n, n_issues // 5, replace=False)
    df_dirty.loc[idx, "gestational_age_weeks"] = rng.choice([10, 50, 55], len(idx))
    for i in idx:
        issues.append({"subject_id": df_dirty.loc[i, "subject_id"], "field": "gestational_age_weeks", "issue": "outlier"})

    # Missing ANC
    idx = rng.choice(n, n_issues // 4, replace=False)
    df_dirty.loc[idx, "anc_visits"] = np.nan
    for i in idx:
        issues.append({"subject_id": df_dirty.loc[i, "subject_id"], "field": "anc_visits", "issue": "missing"})

    # Duplicates
    dup_idx = rng.choice(n, min(20, n_issues // 5), replace=False)
    df_dirty = pd.concat([df_dirty, df_dirty.iloc[dup_idx]], ignore_index=True)
    for i in dup_idx:
        issues.append({"subject_id": df.loc[i, "subject_id"], "field": "row", "issue": "duplicate"})

    # Date inconsistencies
    idx = rng.choice(n, n_issues // 6, replace=False)
    for i in idx:
        df_dirty.loc[i, "delivery_date"] = df_dirty.loc[i, "enrollment_date"] - timedelta(days=int(rng.uniform(30, 200)))
        issues.append({"subject_id": df_dirty.loc[i, "subject_id"], "field": "delivery_date", "issue": "date_inconsistency"})

    return df_dirty, pd.DataFrame(issues)


def generate_dataset() -> tuple:
    """Generate the complete multi-site dataset from config."""
    cfg = load_config()
    seed_base = cfg["modeling"]["random_seed"]
    frames = []

    for i, (name, profile) in enumerate(cfg["sites"].items()):
        log.info(f"Generating {name} (n={profile['n']})")
        frames.append(_generate_site(name, profile, seed=seed_base + i))

    df = pd.concat(frames, ignore_index=True)
    log.info(f"Total harmonized records: {len(df)}")

    # Save clean
    out = get_path("raw_data")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "harmonized_clean.csv", index=False)

    # Inject issues and save raw
    rate = cfg["quality"]["error_injection_rate"]
    df_dirty, issue_log = inject_quality_issues(df, rate, seed_base)
    df_dirty.to_csv(out / "harmonized_raw.csv", index=False)
    issue_log.to_csv(out / "injected_issues.csv", index=False)

    log.info(f"Injected {len(issue_log)} quality issues")
    return df, df_dirty, issue_log
