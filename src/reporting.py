"""Monthly Monitoring Report Generator — publication-quality dashboards."""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from datetime import datetime
import json

from src.config_loader import get_path
from src.logger import get_logger

log = get_logger()
PALETTE = ["#264653", "#2A9D8F", "#E9C46A", "#F4A261", "#E76F51"]
MONTHS = ["", "January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]


def generate_report(df, month, year, out_dir):
    """Generate one monthly monitoring report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df["delivery_date"] = pd.to_datetime(df["delivery_date"], errors="coerce")
    cum = df[(df["delivery_date"].dt.year < year) |
             ((df["delivery_date"].dt.year == year) & (df["delivery_date"].dt.month <= month))]
    cur = df[(df["delivery_date"].dt.year == year) & (df["delivery_date"].dt.month == month)]
    sites = cum["site"].unique()

    fig = plt.figure(figsize=(20, 24))
    gs = fig.add_gridspec(5, 4, hspace=0.45, wspace=0.35, left=0.06, right=0.94, top=0.93, bottom=0.03)

    fig.text(0.5, 0.97, "MATERNAL & NEWBORN HEALTH OUTCOMES", ha="center",
             fontsize=18, fontweight="bold", color="#1B4965")
    fig.text(0.5, 0.955, f"Monthly Monitoring Report — {MONTHS[month]} {year}",
             ha="center", fontsize=13, color="#5FA8D3")
    fig.text(0.5, 0.94, f"N={len(cum):,} cumulative | {len(cur)} this month | {len(sites)} sites",
             ha="center", fontsize=9, color="gray")

    # KPIs
    kpis = [
        ("Enrolled", f"{len(cum):,}", "#1B4965"),
        ("Preterm", f"{cum['preterm_birth'].mean()*100:.1f}%", "#BF2C34"),
        ("LBW", f"{cum['low_birth_weight'].mean()*100:.1f}%", "#E9C46A"),
        ("Anemia", f"{cum['anemia'].mean()*100:.1f}%", "#E76F51"),
    ]
    for i, (lbl, val, col) in enumerate(kpis):
        ax = fig.add_subplot(gs[0, i])
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        rect = FancyBboxPatch((0.05, 0.1), 0.9, 0.8, boxstyle="round,pad=0.05",
                               facecolor=col, alpha=0.12, edgecolor=col, lw=1.5)
        ax.add_patch(rect)
        ax.text(0.5, 0.62, val, ha="center", va="center", fontsize=24, fontweight="bold", color=col)
        ax.text(0.5, 0.28, lbl, ha="center", va="center", fontsize=10, color=col, alpha=0.8)
        ax.axis("off")

    # Enrollment trend
    ax = fig.add_subplot(gs[1, :2])
    cum["month_year"] = cum["delivery_date"].dt.to_period("M")
    mc = cum.groupby(["month_year", "site"]).size().unstack(fill_value=0)
    mc.index = mc.index.astype(str)
    if len(mc) > 12:
        mc = mc.tail(12)
    mc.plot(kind="bar", stacked=True, ax=ax, color=PALETTE[:len(sites)], edgecolor="white", lw=0.5)
    ax.set_title("Monthly Deliveries by Site", fontweight="bold", color="#1B4965")
    ax.set_ylabel("Deliveries"); ax.legend(fontsize=7); ax.tick_params(axis="x", rotation=45, labelsize=7)

    # Site pie
    ax = fig.add_subplot(gs[1, 2:])
    sc = cum["site"].value_counts()
    ax.pie(sc.values, labels=[s.replace("_", "\n") for s in sc.index], colors=PALETTE[:len(sc)],
           autopct="%1.1f%%", textprops={"fontsize": 8})
    ax.set_title("Enrollment by Site", fontweight="bold", color="#1B4965")

    # Outcomes by site
    ax = fig.add_subplot(gs[2, :2])
    out_cols = ["preterm_birth", "low_birth_weight", "stillbirth", "nicu_admission"]
    out_labels = ["Preterm", "LBW", "Stillbirth", "NICU"]
    odf = pd.DataFrame()
    for s in sites:
        sd = cum[cum["site"] == s]
        odf[s.replace("_", " ")] = [sd[c].mean() * 100 for c in out_cols]
    odf.index = out_labels
    odf.T.plot(kind="bar", ax=ax, color=["#BF2C34", "#E9C46A", "#264653", "#5FA8D3"], edgecolor="white")
    ax.set_ylabel("%"); ax.set_title("Adverse Outcomes by Site", fontweight="bold", color="#1B4965")
    ax.legend(fontsize=7); ax.tick_params(axis="x", rotation=45, labelsize=8)

    # Delivery mode
    ax = fig.add_subplot(gs[2, 2:])
    dm = pd.crosstab(cum["site"], cum["delivery_mode"], normalize="index") * 100
    dm.plot(kind="bar", stacked=True, ax=ax, color=["#1B4965", "#5FA8D3"])
    ax.set_ylabel("%"); ax.set_title("Delivery Mode", fontweight="bold", color="#1B4965")
    ax.set_xticklabels([s.replace("_", " ") for s in dm.index], rotation=45, fontsize=7)

    # Birthweight
    ax = fig.add_subplot(gs[3, :2])
    for i, s in enumerate(sites):
        sd = cum[cum["site"] == s]["birthweight_g"].dropna()
        bp = ax.boxplot(sd.values, positions=[i], widths=0.6, patch_artist=True, showfliers=False)
        bp["boxes"][0].set_facecolor(PALETTE[i % len(PALETTE)]); bp["boxes"][0].set_alpha(0.7)
    ax.axhline(y=2500, color="#BF2C34", ls="--", alpha=0.7)
    ax.set_xticks(range(len(sites)))
    ax.set_xticklabels([s.replace("_", " ") for s in sites], fontsize=7, rotation=20)
    ax.set_ylabel("Birthweight (g)"); ax.set_title("Birthweight Distribution", fontweight="bold", color="#1B4965")

    # BF initiation
    ax = fig.add_subplot(gs[3, 2:])
    bf = cum[cum["live_birth"] == 1].groupby("site")["early_bf_initiation"].mean() * 100
    bars = ax.bar(range(len(bf)), bf.values, color=PALETTE[:len(bf)])
    ax.set_xticks(range(len(bf)))
    ax.set_xticklabels([s.replace("_", " ") for s in bf.index], fontsize=7, rotation=20)
    ax.set_ylabel("%"); ax.set_title("Early BF Initiation", fontweight="bold", color="#1B4965")
    for b, v in zip(bars, bf.values):
        ax.text(b.get_x() + b.get_width()/2, v + 0.5, f"{v:.1f}%", ha="center", fontsize=8)

    # ANC
    ax = fig.add_subplot(gs[4, :2])
    bins = pd.cut(cum["anc_visits"], [-1, 0, 3, 7, 20], labels=["0", "1-3", "4-7", "8+"])
    anc_s = pd.crosstab(cum["site"], bins, normalize="index") * 100
    anc_s.plot(kind="bar", stacked=True, ax=ax, color=["#BF2C34", "#E9C46A", "#5FA8D3", "#2D6A4F"])
    ax.set_ylabel("%"); ax.set_title("ANC Visit Coverage", fontweight="bold", color="#1B4965")
    ax.set_xticklabels([s.replace("_", " ") for s in anc_s.index], rotation=45, fontsize=7)
    ax.legend(fontsize=7)

    # Stunting
    ax = fig.add_subplot(gs[4, 2:])
    st = cum.groupby("site")["stunting_6months"].mean() * 100
    bars = ax.bar(range(len(st)), st.values, color=PALETTE[:len(st)])
    ax.set_xticks(range(len(st)))
    ax.set_xticklabels([s.replace("_", " ") for s in st.index], fontsize=7, rotation=20)
    ax.set_ylabel("%"); ax.set_title("Underweight at 6 Months (WAZ<-2)", fontweight="bold", color="#1B4965")

    fig.text(0.5, 0.005, f"Generated: {datetime.now():%Y-%m-%d %H:%M} | Pipeline v3.0 | Confidential",
             ha="center", fontsize=8, color="gray", style="italic")

    path = out_dir / f"report_{year}_{month:02d}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info(f"Report saved: {path}")

    # JSON summary
    summary = {
        "period": f"{MONTHS[month]} {year}", "n_cumulative": int(len(cum)),
        "n_current_month": int(len(cur)), "sites": int(len(sites)),
        "preterm_rate": round(cum["preterm_birth"].mean() * 100, 1),
        "lbw_rate": round(cum["low_birth_weight"].mean() * 100, 1),
        "anemia_rate": round(cum["anemia"].mean() * 100, 1),
        "mean_birthweight": round(cum["birthweight_g"].mean(), 0),
    }
    with open(out_dir / f"summary_{year}_{month:02d}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
