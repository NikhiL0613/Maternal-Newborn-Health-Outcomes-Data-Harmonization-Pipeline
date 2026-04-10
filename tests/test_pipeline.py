"""
Unit Tests for Maternal Health Pipeline
========================================
Tests data integrity, quality rules, and model behavior.
Run with: pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import numpy as np
import pandas as pd
from src.config_loader import load_config
from src.data_generator import generate_dataset, inject_quality_issues
from src.data_quality import run_quality_assessment, clean_dataset


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def dataset():
    df_clean, df_dirty, issues = generate_dataset()
    return df_clean, df_dirty, issues


class TestDataGeneration:
    """Tests for data generation module."""

    def test_total_records(self, dataset, config):
        df_clean, _, _ = dataset
        expected = sum(s["n"] for s in config["sites"].values())
        assert len(df_clean) == expected, f"Expected {expected}, got {len(df_clean)}"

    def test_all_sites_present(self, dataset, config):
        df_clean, _, _ = dataset
        expected_sites = set(config["sites"].keys())
        actual_sites = set(df_clean["site"].unique())
        assert expected_sites == actual_sites

    def test_no_null_subject_ids(self, dataset):
        df_clean, _, _ = dataset
        assert df_clean["subject_id"].isna().sum() == 0

    def test_unique_subject_ids(self, dataset):
        df_clean, _, _ = dataset
        assert df_clean["subject_id"].nunique() == len(df_clean)

    def test_maternal_age_range(self, dataset):
        df_clean, _, _ = dataset
        assert df_clean["maternal_age"].min() >= 15
        assert df_clean["maternal_age"].max() <= 49

    def test_birthweight_range(self, dataset):
        df_clean, _, _ = dataset
        assert df_clean["birthweight_g"].min() >= 500
        assert df_clean["birthweight_g"].max() <= 5500

    def test_gestational_age_range(self, dataset):
        df_clean, _, _ = dataset
        assert df_clean["gestational_age_weeks"].min() >= 24
        assert df_clean["gestational_age_weeks"].max() <= 43

    def test_binary_columns(self, dataset):
        df_clean, _, _ = dataset
        binary_cols = ["anemia", "preterm_birth", "low_birth_weight", "stillbirth",
                       "live_birth", "nicu_admission", "postpartum_hemorrhage"]
        for col in binary_cols:
            vals = set(df_clean[col].unique())
            assert vals.issubset({0, 1}), f"{col} has non-binary values: {vals}"

    def test_stillbirth_livebirth_exclusive(self, dataset):
        df_clean, _, _ = dataset
        both = ((df_clean["stillbirth"] == 1) & (df_clean["live_birth"] == 1)).sum()
        assert both == 0, f"{both} records have both stillbirth=1 and live_birth=1"

    def test_preterm_ga_consistency(self, dataset):
        df_clean, _, _ = dataset
        preterm_but_term = ((df_clean["preterm_birth"] == 1) & (df_clean["gestational_age_weeks"] >= 37)).sum()
        assert preterm_but_term == 0

    def test_delivery_after_enrollment(self, dataset):
        df_clean, _, _ = dataset
        df_clean = df_clean.copy()
        df_clean["enrollment_date"] = pd.to_datetime(df_clean["enrollment_date"])
        df_clean["delivery_date"] = pd.to_datetime(df_clean["delivery_date"])
        bad = (df_clean["delivery_date"] < df_clean["enrollment_date"]).sum()
        assert bad == 0, f"{bad} records have delivery before enrollment"


class TestDataQuality:
    """Tests for quality assessment module."""

    def test_dirty_data_has_issues(self, dataset):
        _, df_dirty, _ = dataset
        issues_df, summary = run_quality_assessment(df_dirty)
        assert len(issues_df) > 0, "No issues detected in dirty data"

    def test_detects_duplicates(self, dataset):
        _, df_dirty, _ = dataset
        issues_df, _ = run_quality_assessment(df_dirty)
        dup_issues = issues_df[issues_df["check"] == "duplicate"]
        assert len(dup_issues) > 0, "Failed to detect duplicates"

    def test_detects_missing(self, dataset):
        _, df_dirty, _ = dataset
        issues_df, _ = run_quality_assessment(df_dirty)
        miss_issues = issues_df[issues_df["check"] == "completeness"]
        assert len(miss_issues) > 0, "Failed to detect missing values"

    def test_detects_outliers(self, dataset):
        _, df_dirty, _ = dataset
        issues_df, _ = run_quality_assessment(df_dirty)
        out_issues = issues_df[issues_df["check"] == "domain_range"]
        assert len(out_issues) > 0, "Failed to detect domain-range violations"

    def test_cleaning_removes_duplicates(self, dataset):
        _, df_dirty, _ = dataset
        df_cleaned, _, _ = clean_dataset(df_dirty)
        assert df_cleaned["subject_id"].nunique() == len(df_cleaned)

    def test_cleaning_fixes_ranges(self, dataset):
        _, df_dirty, _ = dataset
        cfg = load_config()
        df_cleaned, _, _ = clean_dataset(df_dirty)
        rules = cfg["quality"]["domain_rules"]
        bw = df_cleaned["birthweight_g"].dropna()
        assert bw.min() >= rules["birthweight_g"]["min"]
        assert bw.max() <= rules["birthweight_g"]["max"]

    def test_cleaning_improves_completeness(self, dataset):
        _, df_dirty, _ = dataset
        orig = 1 - df_dirty.select_dtypes(include=[np.number]).isna().mean().mean()
        df_cleaned, _, _ = clean_dataset(df_dirty)
        new = 1 - df_cleaned.select_dtypes(include=[np.number]).isna().mean().mean()
        assert new >= orig, "Cleaning did not improve completeness"


class TestConfig:
    """Tests for configuration integrity."""

    def test_config_loads(self, config):
        assert config is not None
        assert "sites" in config
        assert "quality" in config
        assert "modeling" in config

    def test_site_profiles_complete(self, config):
        required = ["n", "maternal_age", "bmi", "anemia_prevalence", "preterm_rate",
                     "lbw_rate", "stillbirth_rate", "education_dist", "wealth_dist"]
        for name, profile in config["sites"].items():
            for key in required:
                assert key in profile, f"{name} missing {key}"

    def test_education_dist_sums_to_one(self, config):
        for name, profile in config["sites"].items():
            total = sum(profile["education_dist"])
            assert abs(total - 1.0) < 0.01, f"{name} education_dist sums to {total}"

    def test_wealth_dist_sums_to_one(self, config):
        for name, profile in config["sites"].items():
            total = sum(profile["wealth_dist"])
            assert abs(total - 1.0) < 0.01, f"{name} wealth_dist sums to {total}"

    def test_prevalence_rates_valid(self, config):
        for name, profile in config["sites"].items():
            for key in ["anemia_prevalence", "preterm_rate", "lbw_rate", "stillbirth_rate"]:
                assert 0 <= profile[key] <= 1, f"{name}.{key}={profile[key]} out of [0,1]"
