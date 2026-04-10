"""
SQL Database Module
====================
Creates normalized schema, loads harmonized data, runs analytical views.
"""

import sqlite3
import pandas as pd
from pathlib import Path

from src.config_loader import get_path
from src.logger import get_logger

log = get_logger()

SCHEMA = """
CREATE TABLE IF NOT EXISTS sites (
    site_id TEXT PRIMARY KEY, site_name TEXT NOT NULL, country TEXT NOT NULL,
    region TEXT, status TEXT DEFAULT 'active'
);

CREATE TABLE IF NOT EXISTS maternal_demographics (
    subject_id TEXT PRIMARY KEY, site_id TEXT REFERENCES sites(site_id),
    enrollment_date DATE, maternal_age INTEGER CHECK(maternal_age BETWEEN 12 AND 55),
    education_level TEXT, wealth_quintile TEXT, parity INTEGER,
    height_cm REAL, weight_kg_prepreg REAL, bmi_prepregnancy REAL, muac_cm REAL
);

CREATE TABLE IF NOT EXISTS antenatal_care (
    subject_id TEXT PRIMARY KEY REFERENCES maternal_demographics(subject_id),
    anc_visits INTEGER, hemoglobin_gdl REAL, anemia INTEGER,
    hiv_status INTEGER, malaria_in_pregnancy INTEGER,
    gestational_diabetes INTEGER, hypertensive_disorder INTEGER, preeclampsia INTEGER
);

CREATE TABLE IF NOT EXISTS birth_outcomes (
    subject_id TEXT PRIMARY KEY REFERENCES maternal_demographics(subject_id),
    delivery_date DATE, gestational_age_weeks REAL, preterm_birth INTEGER,
    birthweight_g INTEGER, low_birth_weight INTEGER,
    birth_length_cm REAL, head_circumference_cm REAL,
    stillbirth INTEGER, live_birth INTEGER, delivery_mode TEXT,
    apgar_1min INTEGER, apgar_5min INTEGER
);

CREATE TABLE IF NOT EXISTS postpartum (
    subject_id TEXT PRIMARY KEY REFERENCES maternal_demographics(subject_id),
    early_bf_initiation INTEGER, nicu_admission INTEGER,
    postpartum_hemorrhage INTEGER, epds_score INTEGER,
    waz_6months REAL, stunting_6months INTEGER
);

CREATE VIEW IF NOT EXISTS vw_site_indicators AS
SELECT s.site_name, s.country, COUNT(*) AS n,
    ROUND(AVG(b.preterm_birth)*100,1) AS preterm_pct,
    ROUND(AVG(b.low_birth_weight)*100,1) AS lbw_pct,
    ROUND(AVG(b.stillbirth)*100,1) AS stillbirth_pct,
    ROUND(AVG(a.anemia)*100,1) AS anemia_pct,
    ROUND(AVG(CASE WHEN a.anc_visits>=4 THEN 1.0 ELSE 0.0 END)*100,1) AS anc4_pct,
    ROUND(AVG(b.birthweight_g),0) AS mean_bw,
    ROUND(AVG(p.waz_6months),2) AS mean_waz
FROM maternal_demographics m
JOIN sites s ON m.site_id=s.site_id
LEFT JOIN antenatal_care a ON m.subject_id=a.subject_id
LEFT JOIN birth_outcomes b ON m.subject_id=b.subject_id
LEFT JOIN postpartum p ON m.subject_id=p.subject_id
GROUP BY s.site_name, s.country;
"""


def load_to_database(df: pd.DataFrame) -> Path:
    """Load harmonized data into SQLite."""
    db_path = get_path("processed_data") / "maternal_health.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()

    for stmt in SCHEMA.split(";"):
        s = stmt.strip()
        if s:
            try:
                cur.execute(s + ";")
            except sqlite3.OperationalError:
                pass
    conn.commit()

    sites_data = {
        "DHA": ("Dhaka_Bangladesh", "Bangladesh", "South Asia"),
        "NAI": ("Nairobi_Kenya", "Kenya", "East Africa"),
        "LIM": ("Lima_Peru", "Peru", "South America"),
        "KAR": ("Karachi_Pakistan", "Pakistan", "South Asia"),
        "DUR": ("Durban_SouthAfrica", "South Africa", "Southern Africa"),
    }
    for sid, (name, country, region) in sites_data.items():
        cur.execute("INSERT OR IGNORE INTO sites VALUES (?,?,?,?,'active')", (sid, name, country, region))

    loaded = 0
    for _, r in df.iterrows():
        sc = r["subject_id"][:3]
        try:
            cur.execute("INSERT OR IGNORE INTO maternal_demographics VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (r["subject_id"], sc, str(r["enrollment_date"]), int(r["maternal_age"]),
                         r["education_level"], r["wealth_quintile"], int(r["parity"]),
                         float(r["height_cm"]), float(r["weight_kg_prepregnancy"]),
                         float(r["bmi_prepregnancy"]), float(r["muac_cm"])))
            cur.execute("INSERT OR IGNORE INTO antenatal_care VALUES (?,?,?,?,?,?,?,?,?)",
                        (r["subject_id"], int(r["anc_visits"]), float(r["hemoglobin_gdl"]),
                         int(r["anemia"]), int(r["hiv_status"]), int(r["malaria_in_pregnancy"]),
                         int(r["gestational_diabetes"]), int(r["hypertensive_disorder"]), int(r["preeclampsia"])))
            cur.execute("INSERT OR IGNORE INTO birth_outcomes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (r["subject_id"], str(r["delivery_date"]), float(r["gestational_age_weeks"]),
                         int(r["preterm_birth"]), int(r["birthweight_g"]), int(r["low_birth_weight"]),
                         float(r["birth_length_cm"]), float(r["head_circumference_cm"]),
                         int(r["stillbirth"]), int(r["live_birth"]), r["delivery_mode"],
                         int(r["apgar_1min"]), int(r["apgar_5min"])))
            cur.execute("INSERT OR IGNORE INTO postpartum VALUES (?,?,?,?,?,?,?)",
                        (r["subject_id"], int(r["early_bf_initiation"]), int(r["nicu_admission"]),
                         int(r["postpartum_hemorrhage"]), int(r["epds_score"]),
                         float(r["waz_6months"]), int(r["stunting_6months"])))
            loaded += 1
        except Exception:
            pass

    conn.commit()
    conn.close()
    log.info(f"Loaded {loaded} records into {db_path}")
    return db_path
