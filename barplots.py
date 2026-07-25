"""
Best version so far: 25/07/2026
Gets the file path and does the rest automatically. 
Run once, then edit varaibles for the rest

Master Barplot Script
Generates one bar plot per variable + a stats summary CSV.
pip install pandas matplotlib scipy statsmodels scikit-posthocs pingouin
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import scikit_posthocs as sp
import pingouin as pg

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ─────────────────────────────────────────────
# ▶  STEP 1 — point to your file and run once
#    to see columns/groups printed, then fill
#    GROUP_ORDER below if you want a custom order
# ─────────────────────────────────────────────

CSV_PATH  = "D:/Work/Python/R plots in Py/Data_test.csv"
GROUP_COL = "Group"            # column that holds group labels

# ─────────────────────────────────────────────
# ▶  STEP 2 — configure (only these need editing)
# ─────────────────────────────────────────────

# Leave as None to use all columns except GROUP_COL, in CSV order
VARIABLES = None

# Leave as None to use CSV order; or set e.g. ["Control","G1","G2"]
GROUP_ORDER = None

# Pretty display names — only needed if you want to rename variables in plot titles
# Leave as {} to use raw column names
PRETTY_NAMES = {}

# Y-axis: all automatic — driven by data + headroom factor below
# Set a variable here only if you need a fixed scale, e.g. {"Score": 4}
Y_LIMITS = {}

# Headroom above the tallest element (error bar / CLD letter / bracket)
# 1.25 = 25% above tallest element; increase if things still clip
Y_HEADROOM = 1.30

# "auto" | "t-test" | "anova_tukey" | "mann_whitney" | "kruskal"
STAT_TEST  = "auto"

# "asterisks" → bracket + stars | "cld" → compact letter display
STAT_STYLE = "cld"

# ── Value labels ──────────────────────────────
MEAN_LABEL_SIZE  = 10
MEAN_LABEL_COLOR = "white"   # "white" = inside bar | "black" = above bar
MEAN_LABEL_VPOS  = 0.5       # fraction of y_lim (only used when color="white")

# ── Significance labels ───────────────────────
STAT_LABEL_SIZE  = 11

# ── Axes & titles ─────────────────────────────
XTICK_SIZE       = 11
XTICK_ROTATION   = 45        # 0 = flat, 45 = diagonal, 90 = vertical
XTICK_HA         = "right"   # "right" for angled, "center" for flat
YTICK_SIZE       = 10
YLABEL           = ""        # y-axis label; "" = none

TITLE_FONTSIZE   = 13
TITLE_FONTWEIGHT = "bold"
TITLE_PAD        = 8

# ── Overall figure title ──────────────────────
FIGURE_TITLE        = ""
SUPTITLE_FONTSIZE   = 16
SUPTITLE_FONTWEIGHT = "bold"
SUPTITLE_Y          = 0.98
SUPTITLE_HA         = "center"

# ── Combined figure layout ────────────────────
NCOLS          = 3
NROWS          = None    # None = auto
FIG_WIDTH      = None    # inches; None = auto (5 * ncols)
FIG_HEIGHT     = None    # inches; None = auto (5 * nrows)
SUBPLOT_TOP    = 0.88
SUBPLOT_HSPACE = 0.4
SUBPLOT_WSPACE = 0.3

# ── Output ────────────────────────────────────
# Absolute path e.g. r"D:\Work\Python\plots" or "" = same folder as script
OUTPUT_DIR = ""
PLOT_FILE  = "barplots.png"
STATS_CSV  = "stats_summary.csv"   # "" = skip
DPI        = 150

# ─────────────────────────────────────────────
# PALETTE — 20 distinct colors (used when COLORS="auto")
# ─────────────────────────────────────────────

COLORS = "auto"   # "auto" = palette below | or supply list e.g. ["red","blue"]

PALETTE = [
    "#E63946", "#009DFF", "#2A9D8F", "#E9C46A", "#F4A261",
    "#6A4C93", "#1982C4", "#8AC926", "#FF595E", "#6A994E",
    "#A8DADC", "#C77DFF", "#F77F00", "#FCBF49", "#219EBC",
    "#B5838D", "#52B788", "#D62828", "#023E8A", "#606C38"
]

# ─────────────────────────────────────────────
# INTERNALS — no need to edit below
# ─────────────────────────────────────────────

def resolve_path(filename):
    if not filename:
        return ""
    base = OUTPUT_DIR if OUTPUT_DIR else os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, filename)

def load_data(path, group_col, group_order):
    df = pd.read_csv(path)
    actual  = list(dict.fromkeys(df[group_col].dropna().tolist()))
    if group_order:
        filtered = [g for g in group_order if g in actual]
        missing  = [g for g in group_order if g not in actual]
        if missing:
            print(f"  [WARNING] Groups not found in data: {missing}")
    else:
        filtered = actual
    df[group_col] = pd.Categorical(df[group_col], categories=filtered, ordered=True)
    return df.sort_values(group_col)

def get_variables(df, group_col):
    """Return variable list: VARIABLES config if set, else all non-group columns."""
    if VARIABLES:
        return VARIABLES
    return [c for c in df.columns if c != group_col]

def sniff(df, group_col, variables):
    """Print detected columns and groups for reference."""
    groups = list(df[group_col].cat.categories)
    print("\n── Detected ─────────────────────────────────")
    print(f"  Groups ({len(groups)}):    {groups}")
    print(f"  Variables ({len(variables)}): {variables}")
    print("─────────────────────────────────────────────\n")

def group_n(df, group_col, var):
    return df.groupby(group_col, observed=True)[var].count().to_dict()

def choose_colors(groups):
    if COLORS == "auto":
        if len(groups) > len(PALETTE):
            raise ValueError(f"Palette has {len(PALETTE)} colors, need {len(groups)}.")
        return PALETTE[:len(groups)]
    if isinstance(COLORS, str):
        return [COLORS] * len(groups)
    if len(COLORS) < len(groups):
        raise ValueError(f"Need {len(groups)} colors, got {len(COLORS)}.")
    return list(COLORS[:len(groups)])

def shapiro_all(df, group_col, var, stat_cats):
    results = {}
    for g, sub in df.groupby(group_col, observed=True):
        vals = sub[var].dropna().values
        if g not in stat_cats or len(vals) < 3:
            results[g] = (np.nan, np.nan)
        else:
            w, p = stats.shapiro(vals)
            results[g] = (round(w, 4), round(p, 4))
    return results

def run_stats(df, group_col, var):
    all_cats  = list(df[group_col].cat.categories)
    ns        = group_n(df, group_col, var)
    stat_cats = [g for g in all_cats if ns.get(g, 0) >= 2]
    excluded  = [g for g in all_cats if ns.get(g, 0) < 2]

    if excluded:
        print(f"  [INFO] {var}: excluding {excluded} from stats (n < 2)")

    shapiro = shapiro_all(df, group_col, var, stat_cats)

    if len(stat_cats) < 2:
        return [], [], "none (insufficient groups)", shapiro

    groups = [df.loc[df[group_col] == g, var].dropna().values for g in stat_cats]
    n_grp  = len(stat_cats)
    test   = STAT_TEST
    normal = all(shapiro[g][1] > 0.05 for g in stat_cats
                 if not np.isnan(shapiro[g][1]))

    if test == "auto":
        if n_grp == 2:
            test = "t-test" if normal else "mann_whitney"
        else:
            test = "anova_tukey" if normal else "kruskal"

    pairs, pvals = [], []

    if test == "t-test":
        p = stats.ttest_ind(groups[0], groups[1])[1]
        pairs.append((stat_cats[0], stat_cats[1])); pvals.append(p)

    elif test == "mann_whitney":
        p = stats.mannwhitneyu(groups[0], groups[1], alternative="two-sided")[1]
        pairs.append((stat_cats[0], stat_cats[1])); pvals.append(p)

    elif test == "anova_tukey":
        df_sub = df[df[group_col].isin(stat_cats)].copy()
        df_sub[group_col] = df_sub[group_col].cat.remove_unused_categories()
        res = pg.pairwise_tukey(data=df_sub, dv=var, between=group_col)
        for _, row in res.iterrows():
            pairs.append((str(row["A"]), str(row["B"])))
            pvals.append(row.get("p-tukey", row.get("p_tukey")))

    elif test == "kruskal":
        df_sub = df[df[group_col].isin(stat_cats)].copy()
        mat = sp.posthoc_dunn(df_sub, val_col=var, group_col=group_col, p_adjust="bonferroni")
        for i, a in enumerate(stat_cats):
            for b in stat_cats[i+1:]:
                pairs.append((a, b)); pvals.append(float(mat.loc[a, b]))

    return pairs, pvals, test, shapiro

def p_to_stars(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"

def fmt_mean(m):
    return f"{m:.2f}".rstrip("0").rstrip(".")

def cld_from_pvals(stat_cats, pairs, pvals, alpha=0.05):
    n   = len(stat_cats)
    idx = {c: i for i, c in enumerate(stat_cats)}

    sig = np.zeros((n, n), bool)
    for (a, b), p in zip(pairs, pvals):
        if p < alpha:
            sig[idx[a]][idx[b]] = sig[idx[b]][idx[a]] = True

    if not sig.any():
        return {c: "a" for c in stat_cats}

    labels = [set() for _ in range(n)]
    letter = 0

    while True:
        needs_letter = None
        for i in range(n):
            for j in range(i+1, n):
                if not sig[i][j] and not (labels[i] & labels[j]):
                    needs_letter = (i, j)
                    break
            if needs_letter:
                break
        if needs_letter is None:
            break

        i0, j0 = needs_letter
        grp = {k for k in range(n) if all(not sig[k][m] for m in [i0, j0])}
        changed = True
        while changed:
            changed = False
            for k in range(n):
                if k not in grp and all(not sig[k][m] for m in grp):
                    grp.add(k); changed = True

        for k in grp:
            labels[k].add(letter)
        letter += 1
        if letter > 26:
            break

    for i in range(n):
        if not labels[i]:
            labels[i].add(letter); letter += 1

    return {stat_cats[i]: "".join(chr(ord("a") + l) for l in sorted(labels[i]))
            for i in range(n)}

def build_stats_table(df, group_col, variables):
    rows = []
    for var in variables:
        pairs, pvals, test_name, shapiro = run_stats(df, group_col, var)
        ns = group_n(df, group_col, var)
        for g, sub in df.groupby(group_col, observed=True):
            vals = sub[var].dropna()
            sw_w, sw_p = shapiro.get(g, (np.nan, np.nan))
            rows.append({
                "Variable": var, "Group": g, "Type": "descriptive",
                "Test": test_name, "N": len(vals),
                "Mean":   round(vals.mean(), 4) if len(vals) > 0 else np.nan,
                "Median": round(vals.median(), 4) if len(vals) > 0 else np.nan,
                "SD":     round(vals.std(), 4) if len(vals) > 1 else "n/a (n=1)",
                "Shapiro_W": sw_w, "Shapiro_p": sw_p,
                "Comparison": "", "p_value": "", "Significance": "",
                "Excluded_from_stats": "YES" if ns.get(g, 0) < 2 else ""
            })
        for (a, b), p in zip(pairs, pvals):
            rows.append({
                "Variable": var, "Group": "", "Type": "pairwise",
                "Test": test_name, "N": "",
                "Mean": "", "Median": "", "SD": "",
                "Shapiro_W": "", "Shapiro_p": "",
                "Comparison": f"{a} vs {b}",
                "p_value": round(p, 4),
                "Significance": p_to_stars(p),
                "Excluded_from_stats": ""
            })
    return pd.DataFrame(rows)

def make_plot(ax, df, group_col, var, c_map):
    all_cats  = list(df[group_col].cat.categories)
    ns        = group_n(df, group_col, var)
    stat_cats = [g for g in all_cats if ns.get(g, 0) >= 2]

    x_pos  = np.arange(len(all_cats))
    means  = df.groupby(group_col, observed=True)[var].mean()
    sds    = df.groupby(group_col, observed=True)[var].std()

    # ── Compute y_lim first so everything scales from it ──
    valid_tops = [means[c] + (sds[c] if not np.isnan(sds.get(c, float("nan"))) else 0)
                  for c in all_cats if not np.isnan(means.get(c, float("nan")))]
    y_top = max(valid_tops) if valid_tops else 1.0

    fixed = Y_LIMITS.get(var)
    y_lim = fixed if fixed else y_top * Y_HEADROOM
    if not y_lim or np.isnan(y_lim) or np.isinf(y_lim):
        y_lim = 1.0

    # ── Bars ──
    ax.bar(x_pos, [means.get(c, 0) for c in all_cats],
           color=[c_map[c] for c in all_cats],
           edgecolor="black", linewidth=0.8, zorder=2)

    # ── Error bars (n >= 2 only) ──
    for i, c in enumerate(all_cats):
        if ns.get(c, 0) >= 2 and not np.isnan(sds.get(c, float("nan"))):
            ax.errorbar(i, means[c], yerr=sds[c],
                        fmt="none", color="black", capsize=4, linewidth=1.2, zorder=3)

    # ── Value labels ──
    for i, c in enumerate(all_cats):
        m = means.get(c, float("nan"))
        if np.isnan(m):
            continue
        if MEAN_LABEL_COLOR == "white":
            ypos = y_lim * MEAN_LABEL_VPOS
        else:
            sd_val = sds[c] if ns.get(c, 0) >= 2 and not np.isnan(sds.get(c, float("nan"))) else 0
            ypos = m + sd_val + y_lim * 0.02
        label = fmt_mean(m) if ns.get(c, 0) >= 2 else fmt_mean(m) + "*"
        ax.text(i, ypos, label, ha="center", va="center",
                fontsize=MEAN_LABEL_SIZE, fontweight="bold", color=MEAN_LABEL_COLOR, zorder=4)

    # ── Statistics ──
    pairs, pvals, _, _ = run_stats(df, group_col, var)

    if STAT_STYLE == "asterisks":
        sig_pairs = [(a, b, p) for (a, b), p in zip(pairs, pvals) if p < 0.05]
        step = y_top * 0.12
        if sig_pairs:
            needed = y_top + step * (len(sig_pairs) + 1)
            y_lim  = max(y_lim, needed * 1.1) if not fixed else y_lim
        for k, (a, b, p) in enumerate(sig_pairs):
            y  = y_top + step * (k + 1)
            xa = all_cats.index(a); xb = all_cats.index(b)
            ax.plot([xa, xa, xb, xb], [y - step*0.3, y, y, y - step*0.3],
                    color="black", linewidth=1)
            ax.text((xa + xb) / 2, y + step * 0.05, p_to_stars(p),
                    ha="center", fontsize=STAT_LABEL_SIZE)

    elif STAT_STYLE == "cld" and stat_cats:
        cld = cld_from_pvals(stat_cats, pairs, pvals)
        for i, c in enumerate(all_cats):
            if c in cld:
                sd_val = sds[c] if not np.isnan(sds.get(c, float("nan"))) else 0
                ax.text(i, means[c] + sd_val + y_lim * 0.05, cld[c],
                        ha="center", fontsize=STAT_LABEL_SIZE, fontweight="bold")

    # ── Formatting ──
    title = PRETTY_NAMES.get(var, var)
    ax.set_title(title, fontsize=TITLE_FONTSIZE, fontweight=TITLE_FONTWEIGHT, pad=TITLE_PAD)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(all_cats, fontsize=XTICK_SIZE,
                       rotation=XTICK_ROTATION, ha=XTICK_HA)
    ax.tick_params(axis="y", labelsize=YTICK_SIZE)
    if YLABEL:
        ax.set_ylabel(YLABEL)
    ax.set_ylim(0, y_lim)
    ax.spines[["top", "right"]].set_visible(False)

# ─── MAIN ────────────────────────────────────

df        = load_data(CSV_PATH, GROUP_COL, GROUP_ORDER)
variables = get_variables(df, GROUP_COL)
all_cats  = list(df[GROUP_COL].cat.categories)
c_map     = dict(zip(all_cats, choose_colors(all_cats)))

sniff(df, GROUP_COL, variables)

n     = len(variables)
ncols = min(NCOLS, n)
nrows = NROWS if NROWS else int(np.ceil(n / ncols))
fw    = FIG_WIDTH  if FIG_WIDTH  else 5 * ncols
fh    = FIG_HEIGHT if FIG_HEIGHT else 5 * nrows

fig, axes = plt.subplots(nrows, ncols, figsize=(fw, fh))
axes = np.array(axes).flatten()

for i, var in enumerate(variables):
    make_plot(axes[i], df, GROUP_COL, var, c_map)

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

if FIGURE_TITLE:
    fig.suptitle(FIGURE_TITLE, fontsize=SUPTITLE_FONTSIZE,
                 fontweight=SUPTITLE_FONTWEIGHT, y=SUPTITLE_Y, ha=SUPTITLE_HA)

plt.tight_layout()
plt.subplots_adjust(top=SUBPLOT_TOP, hspace=SUBPLOT_HSPACE, wspace=SUBPLOT_WSPACE)

plot_path = resolve_path(PLOT_FILE)
plt.savefig(plot_path, dpi=DPI, bbox_inches="tight")
print(f"Plot saved → {plot_path}")
plt.show()

# ─── STATS TABLE ─────────────────────────────

stats_df = build_stats_table(df, GROUP_COL, variables)
print("\n── Stats Summary ──")
print(stats_df.to_string(index=False))

if STATS_CSV:
    csv_path = resolve_path(STATS_CSV)
    stats_df.to_csv(csv_path, index=False)
    print(f"Stats saved → {csv_path}")
