#!/usr/bin/env python3
"""
analyze.py — Sleep as Android export analyser
Part of: https://github.com/sjjsy/sleepdatabench

Usage
-----
    python analyze.py <path/to/sleep-export.zip>  [--out <output_dir>]

Output
------
    <output_dir>/sleep_report.pdf   — multi-page chart report
    <output_dir>/sleep_summary.txt  — plain-text statistics

Requires
--------
    pip install pandas numpy matplotlib seaborn
"""

from __future__ import annotations

import argparse
import io
import re
import sys
import textwrap
import warnings
import zipfile
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# Design tokens
# ──────────────────────────────────────────────────────────────────────────────
C = dict(
    deep   = "#1a237e",   # dark navy  – deep sleep / primary
    rem    = "#6a1b9a",   # purple     – REM
    light  = "#0277bd",   # sky blue   – light sleep
    awake  = "#d84315",   # burnt orange – awake moments
    snore  = "#c62828",   # red        – snoring
    accent = "#00897b",   # teal       – highlights
    gold   = "#f9a825",   # amber      – rating
    bg     = "#f5f5f5",
    fg     = "#212121",
    mid    = "#757575",
)
SLEEP_STAGE_COLORS = dict(DEEP=C["deep"], REM=C["rem"],
                           LIGHT=C["light"], AWAKE=C["awake"])

plt.rcParams.update({
    "font.family":       "sans-serif",
    "axes.facecolor":    C["bg"],
    "figure.facecolor":  "white",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.labelsize":    9,
    "xtick.labelsize":   8,
    "ytick.labelsize":   8,
    "axes.titlesize":    11,
    "axes.titleweight":  "bold",
})


# ──────────────────────────────────────────────────────────────────────────────
# 1.  LOADING & PARSING
# ──────────────────────────────────────────────────────────────────────────────

def load_csv_from_zip(zip_path: str | Path) -> str:
    """Return the raw text of sleep-export.csv from the ZIP archive."""
    with zipfile.ZipFile(zip_path) as zf:
        csv_name = next((n for n in zf.namelist() if n.endswith(".csv")), None)
        if csv_name is None:
            raise FileNotFoundError("No .csv file found inside the ZIP.")
        return zf.read(csv_name).decode("utf-8", errors="replace")


# Regex helpers
_TIME_COL  = re.compile(r"^\d{1,2}:\d{2}$")           # "1:30", "23:55"
_TAG_RE    = re.compile(r"#(\w+?)(?:_(\d+)x)?(?=\s|#|$)")
_EVENT_RE  = re.compile(r"^([A-Z_]+)-(\d{13})(?:-(.+))?$")
_DATE_FMT  = "%d. %m. %Y %H:%M"


def _parse_block(header: str, data: str) -> dict | None:
    """
    Parse one sleep record (two CSV lines: the header row + one data row).
    Sleep as Android repeats the full column header before every record, so
    every record is self-contained.
    """
    try:
        row = next(pd.read_csv(
            io.StringIO(header + "\n" + data),
            header=0, nrows=1, engine="python", quotechar='"',
        ).iterrows())[1]
    except Exception:
        return None

    rec: dict = {}

    # ── fixed metadata ──────────────────────────────────────────────────────
    for f in ("Id", "Tz", "From", "To", "Sched", "Hours",
              "Rating", "Comment", "Snore", "Noise",
              "Cycles", "DeepSleep", "LenAdjust", "Framerate"):
        rec[f] = row.get(f, np.nan)

    # ── actigraphy (movement) columns ────────────────────────────────────────
    actig: dict[str, float] = {}
    for col, val in row.items():
        if _TIME_COL.match(str(col)):
            try:
                v = float(val)
                if v >= 0:          # -0.01 is Sleep as Android's "no data"
                    actig[col] = v
            except (TypeError, ValueError):
                pass
    rec["_actig"] = actig

    # ── event columns (all share the name "Event" in the CSV header) ─────────
    events: list[str] = []
    for col, val in row.items():
        if str(col).startswith("Event") and pd.notna(val):
            s = str(val).strip()
            if s:
                events.append(s)
    rec["_events"] = events

    return rec


def parse_sleep_csv(raw: str) -> pd.DataFrame:
    """
    Sleep as Android writes one full Id-header + data-row + noise-lux-row
    per record.  We split on Id-header lines and parse each block.
    """
    blocks: list[tuple[str, str]] = []   # (header_line, data_line)
    current_header: str | None = None

    for line in raw.splitlines():
        if line.startswith("Id,"):
            current_header = line
        elif current_header is not None and line and not line.startswith(","):
            blocks.append((current_header, line))
            current_header = None          # reset; next non-header is noise row

    records = [r for b in blocks if (r := _parse_block(*b)) is not None]
    if not records:
        raise ValueError("Could not parse any sleep records from the CSV.")

    df = pd.DataFrame(records)

    # ── coerce types ─────────────────────────────────────────────────────────
    for col in ("Hours", "Rating", "Snore", "Noise",
                "Cycles", "DeepSleep", "LenAdjust"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # ── drop invalid / placeholder records ───────────────────────────────────
    df = df[df["Hours"] > 0].copy()
    df = df[df["Rating"] >= 0].copy()    # Rating == -1.0 → manually added filler
    df = df[df["Snore"]  >= 0].copy()    # Snore  == -1   → no mic data

    # ── datetime columns ─────────────────────────────────────────────────────
    for col in ("From", "To", "Sched"):
        df[f"{col}_dt"] = pd.to_datetime(df[col], format=_DATE_FMT, errors="coerce")

    df = df.sort_values("From_dt").reset_index(drop=True)

    # ── derived columns ───────────────────────────────────────────────────────
    df["date"]       = df["From_dt"].dt.normalize()
    df["weekday_n"]  = df["From_dt"].dt.dayofweek          # 0 = Monday
    df["weekday"]    = df["From_dt"].dt.day_name()
    df["month"]      = df["From_dt"].dt.to_period("M")
    df["year_week"]  = df["From_dt"].dt.strftime("%G-W%V")
    df["bed_hour"]   = df["From_dt"].dt.hour + df["From_dt"].dt.minute / 60
    df["wake_hour"]  = df["To_dt"].dt.hour   + df["To_dt"].dt.minute   / 60
    df["deep_pct"]   = df["DeepSleep"] * 100               # fraction → %
    df["snore_min"]  = df["Snore"] / 60                    # seconds → minutes

    # ── parse hashtag annotations ─────────────────────────────────────────────
    df["tags"] = df["Comment"].apply(_parse_tags)

    # ── parse sleep-stage events ──────────────────────────────────────────────
    df["stage_min"] = df["_events"].apply(_parse_stage_minutes)

    return df


def _parse_tags(comment) -> dict[str, int]:
    """Return {tag_name: count} from a Comment string like '#stress #caffeine_2x'."""
    if pd.isna(comment):
        return {}
    out: dict[str, int] = {}
    for m in _TAG_RE.finditer(str(comment)):
        tag  = m.group(1).lower()
        mult = int(m.group(2)) if m.group(2) else 1
        out[tag] = out.get(tag, 0) + mult
    return out


def _parse_stage_minutes(events: list[str]) -> dict[str, float]:
    """
    Derive minutes spent in each sleep stage by pairing START/END timestamps.
    Returns {"DEEP": x, "REM": y, "LIGHT": z, "AWAKE": w} in minutes.
    """
    stage_starts: dict[str, float] = {}
    totals: dict[str, float] = defaultdict(float)

    for ev in events:
        m = _EVENT_RE.match(ev)
        if not m:
            continue
        etype, ts_ms = m.group(1), int(m.group(2))
        ts_sec = ts_ms / 1000.0

        for stage in ("DEEP", "REM", "LIGHT", "AWAKE"):
            if etype == f"{stage}_START":
                stage_starts[stage] = ts_sec
            elif etype == f"{stage}_END" and stage in stage_starts:
                totals[stage] += max(0, ts_sec - stage_starts.pop(stage)) / 60

    return dict(totals)


# ──────────────────────────────────────────────────────────────────────────────
# 2.  STATISTICS
# ──────────────────────────────────────────────────────────────────────────────

def compute_stats(df: pd.DataFrame) -> dict:
    s: dict = {}

    s["n"]            = len(df)
    s["date_first"]   = df["date"].min()
    s["date_last"]    = df["date"].max()
    s["span_days"]    = (s["date_last"] - s["date_first"]).days + 1

    # Duration
    s["hours_mean"]   = df["Hours"].mean()
    s["hours_median"] = df["Hours"].median()
    s["hours_std"]    = df["Hours"].std()
    s["hours_pct"]    = np.percentile(df["Hours"].dropna(), [10, 25, 75, 90])

    # Quality
    s["rating_mean"]  = df["Rating"].mean()
    s["rating_std"]   = df["Rating"].std()

    # Sleep structure
    s["deep_pct_mean"]  = df["deep_pct"].mean()
    s["snore_min_mean"] = df["snore_min"].mean()
    s["cycles_mean"]    = df["Cycles"].mean()
    s["noise_mean"]     = df["Noise"].mean()

    # Best / worst
    valid_rating = df[df["Rating"] > 0]
    s["best_night"]    = df.loc[df["Rating"].idxmax()]
    s["worst_night"]   = df.loc[df["Rating"].idxmin()]
    s["longest_night"] = df.loc[df["Hours"].idxmax()]
    s["shortest_night"]= df.loc[df["Hours"].idxmin()]

    # 7-night rolling averages (sorted by date)
    df_s = df.sort_values("date").reset_index(drop=True)
    s["roll_dates"]   = pd.to_datetime(df_s["date"].values)
    s["roll_hours"]   = df_s["Hours"].rolling(7, min_periods=1).mean().values
    s["roll_rating"]  = df_s["Rating"].rolling(7, min_periods=1).mean().values
    s["raw_hours"]    = df_s["Hours"].values
    s["raw_rating"]   = df_s["Rating"].values

    # Weekday aggregates (0=Mon … 6=Sun)
    s["wd_hours"]   = df.groupby("weekday_n")["Hours"].mean()
    s["wd_rating"]  = df.groupby("weekday_n")["Rating"].mean()
    s["wd_deep"]    = df.groupby("weekday_n")["deep_pct"].mean()

    # Monthly aggregates
    s["monthly"] = (
        df.groupby("month")
          .agg(avg_hours=("Hours","mean"),
               avg_rating=("Rating","mean"),
               n_nights=("Hours","count"))
          .reset_index()
    )

    # Tag aggregates
    tag_counts:  dict[str, int]         = defaultdict(int)
    tag_hours:   dict[str, list[float]] = defaultdict(list)
    tag_rating:  dict[str, list[float]] = defaultdict(list)
    for _, row in df.iterrows():
        for tag in row["tags"]:
            tag_counts[tag] += row["tags"][tag]
            tag_hours[tag].append(row["Hours"])
            tag_rating[tag].append(row["Rating"])
    s["tag_counts"]  = dict(sorted(tag_counts.items(),  key=lambda x: -x[1]))
    s["tag_hours"]   = {t: np.mean(v) for t, v in tag_hours.items()  if len(v) >= 3}
    s["tag_rating"]  = {t: np.mean(v) for t, v in tag_rating.items() if len(v) >= 3}

    # Stage totals
    stage_cols = ("DEEP", "REM", "LIGHT", "AWAKE")
    for sc in stage_cols:
        vals = df["stage_min"].apply(lambda d: d.get(sc, np.nan))
        s[f"stage_{sc.lower()}_mean"] = vals[vals > 0].mean()

    # Correlation matrix for numeric columns
    num_cols = ["Hours","Rating","deep_pct","Cycles","Noise","snore_min","LenAdjust"]
    s["corr"] = df[num_cols].corr()

    # Bedtime / wake-time arrays
    s["bed_hours"]  = df["bed_hour"].values
    s["wake_hours"] = df["wake_hour"].values

    # Actigraphy average profile (normalised movement over a night)
    s["df"] = df       # carry through for later plot functions

    return s


# ──────────────────────────────────────────────────────────────────────────────
# 3.  CHART HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def _ax(ax, title="", xlabel="", ylabel=""):
    if title:  ax.set_title(title, pad=5)
    if xlabel: ax.set_xlabel(xlabel)
    if ylabel: ax.set_ylabel(ylabel)


def _bar_with_labels(ax, x, heights, colors, fmt="{:.1f}"):
    bars = ax.bar(x, heights, color=colors, edgecolor="white", width=0.7)
    for bar, h in zip(bars, heights):
        if not np.isnan(h) and h > 0:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    h + ax.get_ylim()[1] * 0.01,
                    fmt.format(h), ha="center", va="bottom", fontsize=7.5)
    return bars


def _date_xaxis(ax, fig):
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=10))
    fig.autofmt_xdate(rotation=25)


# ──────────────────────────────────────────────────────────────────────────────
# 4.  FIGURE BUILDERS  (one function → one PDF page)
# ──────────────────────────────────────────────────────────────────────────────

# ── Page 1: KPI dashboard + timeline ─────────────────────────────────────────
def page_overview(df: pd.DataFrame, s: dict) -> plt.Figure:
    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle("Sleep Overview", fontsize=17, fontweight="bold", y=0.98)
    gs  = gridspec.GridSpec(3, 4, figure=fig,
                            hspace=0.5, wspace=0.38,
                            left=0.06, right=0.97, top=0.92, bottom=0.07)

    # ── KPI tiles (row 0) ─────────────────────────────────────────────────────
    kpi_data = [
        ("Nights recorded",   f"{s['n']}",                      "#e3f2fd"),
        ("Avg sleep",         f"{s['hours_mean']:.1f} h",        "#e8f5e9"),
        ("Median sleep",      f"{s['hours_median']:.1f} h",      "#e8f5e9"),
        ("Avg rating",        f"{s['rating_mean']:.2f} / 5",     "#fff8e1"),
        ("Avg deep sleep",    f"{s['deep_pct_mean']:.0f} %",     "#f3e5f5"),
        ("Avg snoring",       f"{s['snore_min_mean']:.0f} min",  "#fce4ec"),
        ("Avg sleep cycles",  f"{s['cycles_mean']:.1f}",         "#e0f7fa"),
        ("Avg noise level",   f"{s['noise_mean']:.3f}",          "#fafafa"),
    ]
    for i, (label, value, bg) in enumerate(kpi_data):
        col  = i % 4
        row_ = i // 4
        ax   = fig.add_subplot(gs[row_, col])
        ax.set_facecolor(bg)
        ax.text(0.5, 0.62, value, transform=ax.transAxes,
                ha="center", va="center",
                fontsize=16 if len(value) < 8 else 13,
                fontweight="bold", color=C["deep"])
        ax.text(0.5, 0.18, label, transform=ax.transAxes,
                ha="center", va="center", fontsize=8, color=C["mid"])
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.set_xticks([]); ax.set_yticks([])

    # ── Sleep duration timeline (row 2) ──────────────────────────────────────
    ax_dur = fig.add_subplot(gs[2, :])
    dates  = s["roll_dates"]
    ax_dur.bar(dates, s["raw_hours"],  color=C["light"], alpha=0.35,
               width=0.8, label="Nightly hours", zorder=2)
    ax_dur.plot(dates, s["roll_hours"], color=C["deep"], lw=2.0,
                label="7-night rolling avg", zorder=3)
    ax_dur.axhline(8, color=C["mid"], ls="--", lw=1.0, alpha=0.7,
                   label="8 h reference", zorder=1)
    ax_dur.fill_between(dates, 0, s["raw_hours"],
                        color=C["light"], alpha=0.08)
    ax_dur.set_ylim(0)
    ax_dur.yaxis.set_major_locator(mticker.MultipleLocator(2))
    _ax(ax_dur, "Sleep Duration Over Time", ylabel="Hours")
    _date_xaxis(ax_dur, fig)
    ax_dur.legend(fontsize=8, loc="lower left", framealpha=0.6)

    return fig


# ── Page 2: Quality timeline + scatter ───────────────────────────────────────
def page_quality(df: pd.DataFrame, s: dict) -> plt.Figure:
    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle("Sleep Quality", fontsize=17, fontweight="bold", y=0.98)
    gs  = gridspec.GridSpec(2, 2, figure=fig,
                            hspace=0.45, wspace=0.35,
                            left=0.08, right=0.97, top=0.92, bottom=0.08)

    # Rating timeline
    ax = fig.add_subplot(gs[0, :])
    dates = s["roll_dates"]
    sc = ax.scatter(dates, s["raw_rating"], c=s["raw_rating"],
                    cmap="RdYlGn", vmin=0, vmax=5, s=22, alpha=0.7, zorder=3)
    ax.plot(dates, s["roll_rating"], color=C["deep"], lw=2.0,
            label="7-night rolling avg", zorder=4)
    ax.set_ylim(0, 5.5)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(1))
    plt.colorbar(sc, ax=ax, label="Rating", shrink=0.6, pad=0.01)
    _ax(ax, "Sleep Quality Rating Over Time", ylabel="Rating (0–5)")
    _date_xaxis(ax, fig)
    ax.legend(fontsize=8, loc="lower left", framealpha=0.6)

    # Hours vs Rating scatter
    ax2 = fig.add_subplot(gs[1, 0])
    sc2 = ax2.scatter(df["Hours"], df["Rating"],
                      c=df["deep_pct"], cmap="Blues", s=25, alpha=0.7)
    # regression line
    mask  = df["Hours"].notna() & df["Rating"].notna()
    if mask.sum() > 2:
        z = np.polyfit(df.loc[mask, "Hours"], df.loc[mask, "Rating"], 1)
        xs = np.linspace(df["Hours"].min(), df["Hours"].max(), 100)
        ax2.plot(xs, np.poly1d(z)(xs), color=C["accent"], lw=1.5, ls="--")
    plt.colorbar(sc2, ax=ax2, label="Deep %", shrink=0.8)
    _ax(ax2, "Hours vs Rating\n(colour = deep sleep %)",
        "Hours slept", "Rating")

    # Deep % vs Rating scatter
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.scatter(df["deep_pct"], df["Rating"],
                c=C["deep"], s=22, alpha=0.6)
    mask2 = df["deep_pct"].notna() & df["Rating"].notna()
    if mask2.sum() > 2:
        z2 = np.polyfit(df.loc[mask2,"deep_pct"], df.loc[mask2,"Rating"], 1)
        xs2 = np.linspace(df["deep_pct"].min(), df["deep_pct"].max(), 100)
        ax3.plot(xs2, np.poly1d(z2)(xs2), color=C["accent"], lw=1.5, ls="--")
    _ax(ax3, "Deep Sleep % vs Rating", "Deep sleep %", "Rating")

    return fig


# ── Page 3: Weekday patterns ──────────────────────────────────────────────────
def page_weekday(df: pd.DataFrame, s: dict) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    fig.suptitle("Weekday Patterns", fontsize=17, fontweight="bold", y=0.98)
    plt.subplots_adjust(hspace=0.45, wspace=0.35,
                        left=0.08, right=0.97, top=0.92, bottom=0.08)

    DAYS = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    x    = np.arange(7)

    # Avg duration by weekday
    ax = axes[0, 0]
    h  = [s["wd_hours"].get(i, np.nan) for i in range(7)]
    _bar_with_labels(ax, x, h,
                     [C["light"] if i < 5 else C["accent"] for i in range(7)])
    ax.axhline(s["hours_mean"], color=C["deep"], ls="--", lw=1.0, alpha=0.7,
               label=f"Overall mean {s['hours_mean']:.1f}h")
    ax.set_xticks(x); ax.set_xticklabels(DAYS)
    ax.legend(fontsize=7)
    _ax(ax, "Avg Sleep Duration by Weekday", ylabel="Hours")

    # Avg rating by weekday
    ax = axes[0, 1]
    r  = [s["wd_rating"].get(i, np.nan) for i in range(7)]
    _bar_with_labels(ax, x, r,
                     [C["gold"] if i < 5 else C["accent"] for i in range(7)])
    ax.set_ylim(0, 5.5)
    ax.axhline(s["rating_mean"], color=C["deep"], ls="--", lw=1.0, alpha=0.7)
    ax.set_xticks(x); ax.set_xticklabels(DAYS)
    _ax(ax, "Avg Sleep Rating by Weekday", ylabel="Rating (0–5)")

    # Bedtime distribution
    ax = axes[1, 0]
    # Map late-night hours (>=20) to negative so midnight sits at 0
    bt = np.where(s["bed_hours"] >= 20,
                  s["bed_hours"] - 24,
                  s["bed_hours"])
    bins = np.arange(-6, 7, 0.5)
    ax.hist(bt, bins=bins, color=C["deep"], alpha=0.75, edgecolor="white")
    xtv = np.arange(-6, 7, 1)
    ax.set_xticks(xtv)
    ax.set_xticklabels([f"{int(h) % 24:02d}:00" for h in xtv],
                       rotation=45, ha="right")
    _ax(ax, "Bedtime Distribution", "Time", "Nights")

    # Wake-up time distribution
    ax = axes[1, 1]
    wt = s["wake_hours"]
    ax.hist(wt, bins=np.arange(3, 13, 0.5), color=C["accent"],
            alpha=0.75, edgecolor="white")
    ax.set_xticks(range(3, 13))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(3, 13)],
                       rotation=45, ha="right")
    _ax(ax, "Wake-up Time Distribution", "Time", "Nights")

    return fig


# ── Page 4: Sleep structure (stages, deep, cycles) ───────────────────────────
def page_structure(df: pd.DataFrame, s: dict) -> plt.Figure:
    fig, axes = plt.subplots(2, 3, figsize=(11, 8.5))
    fig.suptitle("Sleep Structure", fontsize=17, fontweight="bold", y=0.98)
    plt.subplots_adjust(hspace=0.50, wspace=0.40,
                        left=0.08, right=0.97, top=0.92, bottom=0.08)

    # Deep sleep % histogram
    ax = axes[0, 0]
    vals = df["deep_pct"].dropna()
    ax.hist(vals, bins=20, color=C["deep"], alpha=0.8, edgecolor="white")
    ax.axvline(vals.mean(), color=C["accent"], lw=2, ls="--",
               label=f"Mean {vals.mean():.0f}%")
    _ax(ax, "Deep Sleep % Distribution", "Deep %", "Nights")
    ax.legend(fontsize=8)

    # Deep % timeline
    ax = axes[0, 1]
    df_s = df.sort_values("date")
    roll_deep = df_s["deep_pct"].rolling(7, min_periods=1).mean()
    ax.bar(pd.to_datetime(df_s["date"]), df_s["deep_pct"],
           color=C["deep"], alpha=0.35, width=0.8)
    ax.plot(pd.to_datetime(df_s["date"]), roll_deep,
            color=C["deep"], lw=2.0)
    _ax(ax, "Deep Sleep % Over Time", ylabel="Deep %")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=7))
    fig.autofmt_xdate(rotation=25)

    # Sleep cycles histogram
    ax = axes[0, 2]
    cyc = df["Cycles"].dropna()
    ax.hist(cyc, bins=np.arange(0, cyc.max()+2)-0.5,
            color=C["rem"], alpha=0.8, edgecolor="white")
    ax.axvline(cyc.mean(), color=C["accent"], lw=2, ls="--",
               label=f"Mean {cyc.mean():.1f}")
    _ax(ax, "Sleep Cycles Distribution", "Cycles", "Nights")
    ax.legend(fontsize=8)

    # Stage duration pie (mean minutes per stage)
    ax = axes[1, 0]
    stage_means = {st: s.get(f"stage_{st.lower()}_mean", 0) or 0
                   for st in ("DEEP","REM","LIGHT","AWAKE")}
    total = sum(stage_means.values())
    if total > 0:
        labels = [f"{st}\n{v:.0f} min" for st, v in stage_means.items() if v > 0]
        sizes  = [v for v in stage_means.values() if v > 0]
        colors = [SLEEP_STAGE_COLORS[st]
                  for st, v in stage_means.items() if v > 0]
        ax.pie(sizes, labels=labels, colors=colors,
               autopct="%1.0f%%", startangle=90,
               textprops={"fontsize": 8})
        ax.set_title("Avg Sleep Stage Composition")
    else:
        ax.text(0.5, 0.5, "Stage data\nnot available",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=10, color=C["mid"])
        ax.set_title("Avg Sleep Stage Composition")
        ax.axis("off")

    # Deep % vs sleep cycles scatter
    ax = axes[1, 1]
    ax.scatter(df["Cycles"], df["deep_pct"],
               c=C["deep"], s=22, alpha=0.6)
    _ax(ax, "Cycles vs Deep Sleep %", "Cycles", "Deep %")

    # Deep % by weekday
    ax = axes[1, 2]
    DAYS = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    d    = [s["wd_deep"].get(i, np.nan) for i in range(7)]
    _bar_with_labels(ax, np.arange(7), d,
                     [C["deep"] if i < 5 else C["rem"] for i in range(7)],
                     fmt="{:.0f}%")
    ax.set_xticks(range(7)); ax.set_xticklabels(DAYS)
    _ax(ax, "Avg Deep Sleep % by Weekday", ylabel="Deep %")

    return fig


# ── Page 5: Snoring & noise ───────────────────────────────────────────────────
def page_snoring(df: pd.DataFrame, s: dict) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    fig.suptitle("Snoring & Ambient Noise", fontsize=17, fontweight="bold", y=0.98)
    plt.subplots_adjust(hspace=0.45, wspace=0.35,
                        left=0.08, right=0.97, top=0.92, bottom=0.08)

    snore_df = df[df["snore_min"] > 0].sort_values("date")

    # Snoring timeline
    ax = axes[0, 0]
    if len(snore_df):
        ax.bar(pd.to_datetime(snore_df["date"]), snore_df["snore_min"],
               color=C["snore"], alpha=0.75, width=0.9)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=8))
        fig.autofmt_xdate(rotation=25)
    _ax(ax, "Snoring Duration Per Night", ylabel="Snoring (min)")

    # Snoring histogram
    ax = axes[0, 1]
    ax.hist(df["snore_min"], bins=20, color=C["snore"], alpha=0.75,
            edgecolor="white")
    ax.axvline(s["snore_min_mean"], color=C["deep"], lw=2, ls="--",
               label=f"Mean {s['snore_min_mean']:.1f} min")
    _ax(ax, "Snoring Distribution", "Snoring (min)", "Nights")
    ax.legend(fontsize=8)

    # Snoring vs rating
    ax = axes[1, 0]
    ax.scatter(df["snore_min"], df["Rating"],
               c=C["snore"], s=22, alpha=0.65)
    _ax(ax, "Snoring vs Sleep Quality", "Snoring (min)", "Rating")

    # Noise distribution
    ax = axes[1, 1]
    ax.hist(df["Noise"].dropna(), bins=25, color=C["mid"],
            alpha=0.75, edgecolor="white")
    ax.axvline(s["noise_mean"], color=C["accent"], lw=2, ls="--",
               label=f"Mean {s['noise_mean']:.3f}")
    _ax(ax, "Ambient Noise Distribution", "Noise level", "Nights")
    ax.legend(fontsize=8)

    return fig


# ── Page 6: Lifestyle tags ────────────────────────────────────────────────────
def page_tags(df: pd.DataFrame, s: dict) -> plt.Figure:
    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle("Lifestyle Tags & Correlations", fontsize=17, fontweight="bold", y=0.98)
    gs  = gridspec.GridSpec(2, 2, figure=fig,
                            hspace=0.50, wspace=0.38,
                            left=0.14, right=0.97, top=0.92, bottom=0.08)

    MAX_TAGS = 18

    # Tag frequency bar chart
    ax = fig.add_subplot(gs[0, :])
    top_tags = list(s["tag_counts"].items())[:MAX_TAGS]
    if top_tags:
        names, counts = zip(*top_tags)
        cmap_  = plt.cm.tab20(np.linspace(0, 1, len(names)))
        ax.barh(list(names)[::-1], list(counts)[::-1],
                color=cmap_[::-1], edgecolor="white")
        for i, (name, count) in enumerate(zip(reversed(names), reversed(counts))):
            ax.text(count + max(counts) * 0.01, i,
                    str(count), va="center", fontsize=7.5)
    _ax(ax, f"Most Frequent Tags (top {MAX_TAGS})", "Occurrences")

    # Avg rating per tag
    ax2 = fig.add_subplot(gs[1, 0])
    tr = {t: v for t, v in s["tag_rating"].items() if t in s["tag_counts"]}
    if tr:
        tags_r = sorted(tr, key=tr.get)[-15:]
        vals_r = [tr[t] for t in tags_r]
        colors_r = plt.cm.RdYlGn(np.array(vals_r) / 5)
        ax2.barh(tags_r, vals_r, color=colors_r, edgecolor="white")
        ax2.axvline(s["rating_mean"], color=C["deep"], ls="--",
                    lw=1.0, alpha=0.7, label=f"Overall {s['rating_mean']:.2f}")
        ax2.set_xlim(0, 5)
        ax2.legend(fontsize=7)
    _ax(ax2, "Avg Rating per Tag", "Rating")

    # Avg hours per tag
    ax3 = fig.add_subplot(gs[1, 1])
    th = {t: v for t, v in s["tag_hours"].items() if t in s["tag_counts"]}
    if th:
        tags_h = sorted(th, key=th.get)[-15:]
        vals_h = [th[t] for t in tags_h]
        colors_h = plt.cm.Blues(np.array(vals_h) / max(vals_h))
        ax3.barh(tags_h, vals_h, color=colors_h, edgecolor="white")
        ax3.axvline(s["hours_mean"], color=C["deep"], ls="--",
                    lw=1.0, alpha=0.7, label=f"Overall {s['hours_mean']:.2f}h")
        ax3.legend(fontsize=7)
    _ax(ax3, "Avg Sleep Duration per Tag", "Hours")

    return fig


# ── Page 7: Distributions & correlations ─────────────────────────────────────
def page_distributions(df: pd.DataFrame, s: dict) -> plt.Figure:
    fig, axes = plt.subplots(2, 3, figsize=(11, 8.5))
    fig.suptitle("Distributions & Correlations", fontsize=17, fontweight="bold", y=0.98)
    plt.subplots_adjust(hspace=0.50, wspace=0.42,
                        left=0.08, right=0.97, top=0.92, bottom=0.08)

    # Duration histogram with KDE
    ax = axes[0, 0]
    vals = df["Hours"].dropna()
    ax.hist(vals, bins=18, color=C["light"], alpha=0.75, edgecolor="white",
            density=True)
    kde_x = np.linspace(vals.min(), vals.max(), 200)
    from scipy.stats import gaussian_kde
    try:
        kde = gaussian_kde(vals)
        ax.plot(kde_x, kde(kde_x), color=C["deep"], lw=2)
    except Exception:
        pass
    ax.axvline(vals.mean(), color=C["accent"], lw=1.5, ls="--",
               label=f"Mean {vals.mean():.1f}h")
    ax.axvline(8, color=C["mid"], lw=1.2, ls=":", label="8h goal")
    ax.legend(fontsize=7)
    _ax(ax, "Sleep Duration", "Hours", "Density")

    # Rating histogram
    ax = axes[0, 1]
    ax.hist(df["Rating"], bins=np.arange(0, 5.5, 0.5), color=C["gold"],
            alpha=0.80, edgecolor="white")
    _ax(ax, "Rating Distribution", "Rating (0–5)", "Nights")

    # Cycles histogram
    ax = axes[0, 2]
    cyc = df["Cycles"].dropna()
    ax.hist(cyc, bins=np.arange(0, cyc.max()+2)-0.5,
            color=C["rem"], alpha=0.80, edgecolor="white", align="mid")
    _ax(ax, "Sleep Cycles", "Cycles", "Nights")

    # Deep % histogram
    ax = axes[1, 0]
    ax.hist(df["deep_pct"].dropna(), bins=20, color=C["deep"],
            alpha=0.75, edgecolor="white")
    _ax(ax, "Deep Sleep %", "Deep %", "Nights")

    # Correlation heatmap
    ax = axes[1, 1]
    corr = s["corr"]
    labels = ["Hours","Rating","Deep%","Cycles","Noise","SnoreMin","LenAdj"]
    mask = np.zeros_like(corr, dtype=bool)
    mask[np.triu_indices_from(mask, k=1)] = True
    cmap2 = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(corr, ax=ax, mask=mask, cmap=cmap2, vmin=-1, vmax=1,
                annot=True, fmt=".2f", annot_kws={"size": 7},
                linewidths=0.5, cbar_kws={"shrink": 0.8},
                xticklabels=labels, yticklabels=labels)
    ax.set_title("Pearson Correlation Matrix", pad=5)
    ax.tick_params(labelsize=7.5, rotation=30)

    # Hours vs Cycles
    ax = axes[1, 2]
    ax.scatter(df["Hours"], df["Cycles"], c=C["accent"], s=22, alpha=0.65)
    _ax(ax, "Hours vs Sleep Cycles", "Hours", "Cycles")

    return fig


# ── Page 8: Calendar heatmap ──────────────────────────────────────────────────
def page_calendar(df: pd.DataFrame, s: dict) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    fig.suptitle("Calendar Heatmap", fontsize=17, fontweight="bold", y=0.99)
    plt.subplots_adjust(wspace=0.35,
                        left=0.05, right=0.98, top=0.90, bottom=0.10)

    df_s      = df.sort_values("date")
    min_date  = df_s["date"].min()
    max_date  = df_s["date"].max()
    all_dates = pd.date_range(min_date, max_date, freq="D")
    n_weeks   = len(all_dates) // 7 + 2

    grid_h = np.full((7, n_weeks), np.nan)
    grid_r = np.full((7, n_weeks), np.nan)
    date_lookup = {row["date"]: row for _, row in df_s.iterrows()}

    for d in all_dates:
        dow  = d.dayofweek
        week = (d - min_date).days // 7
        if d in date_lookup:
            row = date_lookup[d]
            grid_h[dow, week] = row["Hours"]
            grid_r[dow, week] = row["Rating"]

    DAYS = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    cmap_h = LinearSegmentedColormap.from_list("h", ["#ffecb3","#43a047","#1a237e"])
    cmap_r = LinearSegmentedColormap.from_list("r", ["#ffcdd2","#fff9c4","#1b5e20"])

    for ax, grid, cmap, title, vmin, vmax in [
        (axes[0], grid_h, cmap_h, "Nightly Sleep (hours)",  3, 10),
        (axes[1], grid_r, cmap_r, "Sleep Rating (0–5)",      0,  5),
    ]:
        im = ax.imshow(grid, aspect="auto", cmap=cmap,
                       vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_yticks(range(7))
        ax.set_yticklabels(DAYS, fontsize=8)
        ax.set_xlabel("Week number", fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold")
        fig.colorbar(im, ax=ax, shrink=0.65, pad=0.02)
        ax.spines[:].set_visible(False)

    return fig


# ── Page 9: Monthly summary ───────────────────────────────────────────────────
def page_monthly(df: pd.DataFrame, s: dict) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    fig.suptitle("Monthly Summary", fontsize=17, fontweight="bold", y=0.99)
    plt.subplots_adjust(wspace=0.38,
                        left=0.09, right=0.97, top=0.88, bottom=0.14)

    mon = s["monthly"]
    if mon.empty:
        return fig

    xlabels = [str(m) for m in mon["month"]]
    x = np.arange(len(xlabels))

    ax = axes[0]
    bars = ax.bar(x, mon["avg_hours"], color=C["light"], edgecolor="white")
    ax.axhline(s["hours_mean"], color=C["deep"], ls="--", lw=1.0, alpha=0.7)
    ax.set_xticks(x); ax.set_xticklabels(xlabels, rotation=30, ha="right")
    for bar, h, n in zip(bars, mon["avg_hours"], mon["n_nights"]):
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.05,
                f"{h:.1f}h\n({n}n)", ha="center", fontsize=7.5)
    _ax(ax, "Avg Sleep Duration by Month", ylabel="Hours")

    ax = axes[1]
    bars = ax.bar(x, mon["avg_rating"], color=C["gold"], edgecolor="white")
    ax.axhline(s["rating_mean"], color=C["deep"], ls="--", lw=1.0, alpha=0.7)
    ax.set_ylim(0, 5.5)
    ax.set_xticks(x); ax.set_xticklabels(xlabels, rotation=30, ha="right")
    for bar, r in zip(bars, mon["avg_rating"]):
        ax.text(bar.get_x() + bar.get_width()/2, r + 0.05,
                f"{r:.2f}", ha="center", fontsize=7.5)
    _ax(ax, "Avg Sleep Rating by Month", ylabel="Rating")

    return fig


# ── Page 10: Text summary ─────────────────────────────────────────────────────
def page_text_summary(df: pd.DataFrame, s: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.axis("off")
    fig.patch.set_facecolor("white")

    def fmt_night(row):
        d = pd.Timestamp(row["From_dt"]).strftime("%a %b %d, %Y")
        return f"{d}  —  {row['Hours']:.1f}h  —  rating {row['Rating']:.1f}"

    top_tags_str = "  ".join(
        f"#{t} ({c})" for t, c in list(s["tag_counts"].items())[:10]
    )

    summary = textwrap.dedent(f"""
    ╔══════════════════════════════════════════════════════════╗
    ║              SLEEP ANALYSIS SUMMARY REPORT               ║
    ╚══════════════════════════════════════════════════════════╝

    Period: {s['date_first'].strftime('%b %d, %Y')} → {s['date_last'].strftime('%b %d, %Y')}
    Total nights tracked: {s['n']}  ({s['span_days']} calendar days)

    ── SLEEP DURATION ────────────────────────────────────────
    Mean:              {s['hours_mean']:.2f} h
    Median:            {s['hours_median']:.2f} h
    Std deviation:     {s['hours_std']:.2f} h
    10th / 90th pct:   {s['hours_pct'][0]:.1f}h  /  {s['hours_pct'][3]:.1f}h
    Longest night:     {fmt_night(s['longest_night'])}
    Shortest night:    {fmt_night(s['shortest_night'])}

    ── SLEEP QUALITY ─────────────────────────────────────────
    Mean rating:       {s['rating_mean']:.2f} / 5
    Std deviation:     {s['rating_std']:.2f}
    Best night:        {fmt_night(s['best_night'])}
    Worst night:       {fmt_night(s['worst_night'])}

    ── SLEEP STRUCTURE ───────────────────────────────────────
    Avg deep sleep:    {s['deep_pct_mean']:.1f}%
    Avg sleep cycles:  {s['cycles_mean']:.1f}
    Avg snoring:       {s['snore_min_mean']:.1f} min / night
    Avg noise level:   {s['noise_mean']:.4f}
    Avg DEEP stage:    {s['stage_deep_mean']:.0f} min  (where available)
    Avg REM stage:     {s['stage_rem_mean']:.0f} min  (where available)
    Avg LIGHT stage:   {s['stage_light_mean']:.0f} min  (where available)

    ── TOP LIFESTYLE TAGS ─────────────────────────────────────
    {top_tags_str}
    """).strip()

    ax.text(0.04, 0.97, summary, transform=ax.transAxes,
            fontsize=9.5, va="top", fontfamily="monospace",
            color=C["fg"], linespacing=1.55)
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# 5.  TEXT REPORT
# ──────────────────────────────────────────────────────────────────────────────

def write_text_summary(s: dict, path: Path) -> None:
    def fmt_night(row):
        d = pd.Timestamp(row["From_dt"]).strftime("%a %b %d, %Y")
        return f"{d}  ({row['Hours']:.1f}h, rating {row['Rating']:.1f})"

    lines = [
        "=" * 60,
        "  SLEEP ANALYSIS SUMMARY",
        "=" * 60,
        f"Period:           {s['date_first'].strftime('%b %d, %Y')} → {s['date_last'].strftime('%b %d, %Y')}",
        f"Nights tracked:   {s['n']}  ({s['span_days']} calendar days)",
        "",
        "-- DURATION ----------------------------------------",
        f"Mean:             {s['hours_mean']:.2f} h",
        f"Median:           {s['hours_median']:.2f} h",
        f"Std deviation:    {s['hours_std']:.2f} h",
        f"P10 / P90:        {s['hours_pct'][0]:.1f}h / {s['hours_pct'][3]:.1f}h",
        f"Longest:          {fmt_night(s['longest_night'])}",
        f"Shortest:         {fmt_night(s['shortest_night'])}",
        "",
        "-- QUALITY -----------------------------------------",
        f"Mean rating:      {s['rating_mean']:.2f} / 5",
        f"Std deviation:    {s['rating_std']:.2f}",
        f"Best night:       {fmt_night(s['best_night'])}",
        f"Worst night:      {fmt_night(s['worst_night'])}",
        "",
        "-- STRUCTURE ---------------------------------------",
        f"Avg deep sleep:   {s['deep_pct_mean']:.1f}%",
        f"Avg cycles:       {s['cycles_mean']:.1f}",
        f"Avg snoring:      {s['snore_min_mean']:.1f} min/night",
        f"Avg noise:        {s['noise_mean']:.4f}",
        f"Avg DEEP stage:   {s['stage_deep_mean']:.0f} min",
        f"Avg REM stage:    {s['stage_rem_mean']:.0f} min",
        f"Avg LIGHT stage:  {s['stage_light_mean']:.0f} min",
        "",
        "-- TOP TAGS ----------------------------------------",
    ] + [f"  #{t:<20} {c}" for t, c in list(s["tag_counts"].items())[:20]]

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ──────────────────────────────────────────────────────────────────────────────
# 6.  ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyse a Sleep as Android ZIP export.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example:  python analyze.py inputs/sleep-export-20260324.zip --out ./outputs/20260324",
    )
    parser.add_argument("zip", help="Path to sleep-export.zip")
    parser.add_argument("--out", default="./outputs", help="Output directory (default: ./outputs)")
    args = parser.parse_args()

    zip_path = Path(args.zip)
    out_dir  = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── load ──────────────────────────────────────────────────────────────────
    print(f"Loading  {zip_path} …")
    raw = load_csv_from_zip(zip_path)

    # ── parse ─────────────────────────────────────────────────────────────────
    print("Parsing  sleep records …")
    df = parse_sleep_csv(raw)
    print(f"         {len(df)} valid nights  "
          f"({df['date'].min().date()} → {df['date'].max().date()})")

    # ── stats ─────────────────────────────────────────────────────────────────
    print("Computing statistics …")
    s = compute_stats(df)

    # ── charts → PDF ──────────────────────────────────────────────────────────
    pdf_path = out_dir / "sleep_report.pdf"
    print(f"Rendering  {pdf_path} …")
    pages = [
        ("Overview",               page_overview),
        ("Quality",                page_quality),
        ("Weekday patterns",       page_weekday),
        ("Sleep structure",        page_structure),
        ("Snoring & noise",        page_snoring),
        ("Lifestyle tags",         page_tags),
        ("Distributions",          page_distributions),
        ("Calendar heatmap",       page_calendar),
        ("Monthly summary",        page_monthly),
        ("Text summary",           page_text_summary),
    ]
    with PdfPages(pdf_path) as pdf:
        for name, fn in pages:
            fig = fn(df, s)
            pdf.savefig(fig, facecolor="white", bbox_inches="tight")
            plt.close(fig)
            print(f"  ✓ {name}")

    # ── text summary ──────────────────────────────────────────────────────────
    txt_path = out_dir / "sleep_summary.txt"
    write_text_summary(s, txt_path)
    print(f"Summary    {txt_path}")

    # ── console snapshot ──────────────────────────────────────────────────────
    print()
    print(f"  Nights:       {s['n']}")
    print(f"  Avg sleep:    {s['hours_mean']:.2f} h  (σ {s['hours_std']:.2f})")
    print(f"  Avg rating:   {s['rating_mean']:.2f} / 5")
    print(f"  Avg deep:     {s['deep_pct_mean']:.0f}%")
    print(f"  Avg snoring:  {s['snore_min_mean']:.0f} min/night")
    print(f"  Top tag:      #{next(iter(s['tag_counts']))}")
    print()
    print("Done.")


if __name__ == "__main__":
    main()
