"""
Master Barplot Script
Generates one bar plot per variable + a stats summary CSV.
pip install pandas matplotlib scipy statsmodels scikit-posthocs pingouin
"""

#run in terminal:
#pip install pandas matplotlib scipy statsmodels scikit_posthocs pingouin


import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import scikit_posthocs as sp
import pingouin as pg

import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ─────────────────────────────────────────────
# ▶  USER CONFIGURATION — edit this block only
# ─────────────────────────────────────────────

CSV_PATH  = "D:/Work/Python/R plots in Py/Tumors_test.csv"
GROUP_COL = "Group"
VARIABLES = ["Inflammation (periphery)",	"Inflammation (within)",	
             "Necrosis",	"Mitotic Index",	
             "Nuclear pleomorphism",	"Tumor Matrix"]

PRETTY_NAMES = {
    "Inflammation (periphery)": "Inflammation (periphery)",
    "Inflammation (within)": "Inflammation (within)",
    "Necrosis": "Necrosis",
    "Mitotic Index": "Mitotic Index",
    "Nuclear pleomorphism": "Nuclear pleomorphism",
    "Tumor Matrix": "Tumor Matrix",

}

GROUP_ORDER = ["Control", "Cis+DMSO", "Cisplatin", "DMT"]   # x-axis order; None = CSV order
COLORS      = ["firebrick", "royalblue", "gray", "seagreen"]  # one per group

Y_LIMITS = {           # per-variable y-axis max; None = auto
  "Inflammation (periphery)": 4,
    "Inflammation (within)": 4,
    "Necrosis": 4,
    "Mitotic Index": 4,
    "Nuclear pleomorphism": 4,
    "Tumor Matrix": 3,

}

# "auto" | "t-test" | "anova_tukey" | "mann_whitney" | "kruskal"
STAT_TEST  = "auto"

# "asterisks"  → bracket + stars above bars
# "cld"        → compact letter display above bars
STAT_STYLE = "cld"

MEAN_LABEL_SIZE  = 10      # size of mean value text on/above bars
MEAN_LABEL_COLOR = "white" # "white" = inside bar | "black" = above bar
MEAN_LABEL_VPOS  = 0.55    # vertical position for white label (fraction of bar, 0–1)
STAT_LABEL_SIZE  = 11
XTICK_SIZE       = 11
YTICK_SIZE       = 10
TITLE_SIZE       = 13
YLABEL           = "Score"
FIGURE_TITLE     = "Histopathological features in lung metastases"
TITLE_FONTSIZE    = 13
TITLE_FONTWEIGHT  = "bold"    # "bold" | "normal"
TITLE_PAD         = 8         # spacing between title and plot (points)
SUPTITLE_FONTSIZE = 32
SUPTITLE_FONTWEIGHT = "bold"
SUPTITLE_Y        = 0.9      # >1 pushes above plots, 1.0 = flush
SUPTITLE_HA       = "center"  # "center" | "left" | "right"
SUBPLOT_TOP    = 0.8    # reduce to push plots down, making room at top (0–1)
SUBPLOT_HSPACE = 0.4     # vertical space between rows


# ── Combined figure layout ────────────────────
NCOLS          = 3          # columns in the combined figure
NROWS          = 2       # None = auto-calculated from number of variables
FIG_WIDTH      = None       # total figure width  in inches; None = auto (5 * ncols)
FIG_HEIGHT     = None       # total figure height in inches; None = auto (5 * nrows)

# ── Output paths ─────────────────────────────
# Use absolute paths to be sure where files land, e.g.:
#   OUTPUT_DIR = r"D:\Yuval\IA\CLAUDE CODE"
# Or leave as "" to save next to this script.
OUTPUT_DIR = ""             # folder for all output files; "" = same folder as script
PLOT_FILE  = "barplots.png" # filename for the combined figure
STATS_CSV  = "stats_summary.csv"  # set "" to skip saving stats table
DPI        = 150            # image resolution

# ─────────────────────────────────────────────
# INTERNALS — no need to edit below
# ─────────────────────────────────────────────

def resolve_path(filename):
    """Return absolute path, relative to OUTPUT_DIR or this script's folder."""
    if not filename:
        return ""
    base = OUTPUT_DIR if OUTPUT_DIR else os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, filename)

def load_data(path, group_col, group_order):
    df = pd.read_csv(path).dropna()
    if group_order:
        df[group_col] = pd.Categorical(df[group_col], categories=group_order, ordered=True)
    else:
        cats = df[group_col].unique().tolist()
        df[group_col] = pd.Categorical(df[group_col], categories=cats, ordered=True)
    return df.sort_values(group_col)

def group_n(df, group_col, var):
    """Return dict {group: n} counting non-NaN observations per group."""
    return df.groupby(group_col, observed=True)[var].count().to_dict()

def choose_colors(groups, colors):
    if isinstance(colors, str):
        return [colors] * len(groups)
    if len(colors) < len(groups):
        raise ValueError(f"Need {len(groups)} colors, got {len(colors)}.")
    return list(colors[:len(groups)])

def shapiro_all(df, group_col, var, stat_cats):
    """Shapiro-Wilk only for groups included in statistical analysis (n >= 2)."""
    results = {}
    for g, sub in df.groupby(group_col, observed=True):
        vals = sub[var].dropna().values
        if g not in stat_cats:
            results[g] = (np.nan, np.nan)
        elif len(vals) >= 3:
            w, p = stats.shapiro(vals)
            results[g] = (round(w, 4), round(p, 4))
        else:
            results[g] = (np.nan, np.nan)
    return results

def run_stats(df, group_col, var):
    """
    Returns (pairs, pvals, test_name, shapiro_dict).
    Groups with n < 2 are excluded from all statistical comparisons.
    """
    all_cats = list(df[group_col].cat.categories)
    ns       = group_n(df, group_col, var)

    # Exclude n=1 (or n=0) groups from stats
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
            pairs.append((str(row["A"]), str(row["B"]))); pvals.append(row.get("p-tukey", row.get("p_tukey")))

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

def cld_from_pvals(stat_cats, pairs, pvals, alpha=0.05):
    """
    Standard CLD sweep matching R's multcompLetters.
    Non-significant pairs share at least one letter.
    Significant pairs share no letters.
    """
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
        # Find any non-sig pair not yet sharing a letter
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
        # Seed group with all indices compatible with both i0 and j0
        grp = {k for k in range(n) if all(not sig[k][m] for m in [i0, j0])}

        # Expand to anyone not sig-different from all current members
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

    # Any group still unlabeled gets its own letter
    for i in range(n):
        if not labels[i]:
            labels[i].add(letter); letter += 1

    return {stat_cats[i]: "".join(chr(ord("a") + l) for l in sorted(labels[i]))
            for i in range(n)}

def build_stats_table(df, group_col):
    rows = []
    for var in VARIABLES:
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

def make_plot(ax, df, group_col, var, colors):
    all_cats = list(df[group_col].cat.categories)
    ns       = group_n(df, group_col, var)
    stat_cats = [g for g in all_cats if ns.get(g, 0) >= 2]

    x_pos = np.arange(len(all_cats))
    c_map = dict(zip(all_cats, choose_colors(all_cats, colors)))

    means = df.groupby(group_col, observed=True)[var].mean()
    sds   = df.groupby(group_col, observed=True)[var].std()

    # Bars
    ax.bar(x_pos, [means[c] for c in all_cats], color=[c_map[c] for c in all_cats],
           edgecolor="black", linewidth=0.8, zorder=2)

    # Error bars only for n >= 2
    for i, c in enumerate(all_cats):
        if ns.get(c, 0) >= 2:
            ax.errorbar(i, means[c], yerr=sds[c],
                        fmt="none", color="black", capsize=4, linewidth=1.2, zorder=3)

    # Value labels (mean for n>=2, raw value for n=1)
    for i, c in enumerate(all_cats):
        m = means[c]
        if np.isnan(m):
            continue
        sd_val = sds[c] if ns.get(c, 0) >= 2 else 0
        if MEAN_LABEL_COLOR == "white":
            ypos = m * MEAN_LABEL_VPOS
        else:
            ypos = m + (sd_val if not np.isnan(sd_val) else 0) + 0.02
        label = f"{m:.2f}" if ns.get(c, 0) >= 2 else f"{m:.2f}*"
        ax.text(i, ypos, label, ha="center", va="center",
                fontsize=MEAN_LABEL_SIZE, fontweight="bold", color=MEAN_LABEL_COLOR, zorder=4)

    # Stats
    pairs, pvals, _, _ = run_stats(df, group_col, var)

    valid_tops = [means[c] + sds[c] for c in all_cats
                  if not np.isnan(means[c]) and not np.isnan(sds.get(c, float("nan")))]
    y_top = max(valid_tops) if valid_tops else means.max()
    y_lim = Y_LIMITS.get(var) or (y_top * 1.6)
    if not y_lim or np.isnan(y_lim) or np.isinf(y_lim):
        y_lim = max(means.dropna()) * 1.6 if not means.dropna().empty else 1.0

#changed 260708
    if STAT_STYLE == "asterisks":
        sig_pairs = [(a, b, p) for (a, b), p in zip(pairs, pvals) if p < 0.05]
        step = y_lim * 0.08
        if sig_pairs:
            needed = y_top + step * (len(sig_pairs) + 1)
            y_lim = max(y_lim, needed * 1.1)
        for k, (a, b, p) in enumerate(sig_pairs):
            y  = y_top + step * (k + 1)
            xa = all_cats.index(a); xb = all_cats.index(b)
            ax.plot([xa, xa, xb, xb], [y - step*0.3, y, y, y - step*0.3],
                    color="black", linewidth=1)
            ax.text((xa + xb) / 2, y + step * 0.05, p_to_stars(p),
                    ha="center", fontsize=STAT_LABEL_SIZE)
        ax.set_ylim(0, y_lim * 1.1) #see if that helps with clipped error bars

    elif STAT_STYLE == "cld" and stat_cats:
        cld = cld_from_pvals(stat_cats, pairs, pvals)
        for i, c in enumerate(all_cats):
            if c in cld:
                sd_val = sds[c] if not np.isnan(sds[c]) else 0
                ax.text(i, means[c] + sd_val + y_lim * 0.04, cld[c],
                        ha="center", fontsize=STAT_LABEL_SIZE, fontweight="bold")
        ax.set_ylim(0, y_lim * 1.1)

    ax.set_title(PRETTY_NAMES.get(var, var), fontsize=TITLE_FONTSIZE,
                 fontweight=TITLE_FONTWEIGHT, pad=TITLE_PAD)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(all_cats, fontsize=XTICK_SIZE)
    ax.tick_params(axis="y", labelsize=YTICK_SIZE)
    ax.set_ylabel(YLABEL)
    ax.spines[["top", "right"]].set_visible(False)

# ─── MAIN ────────────────────────────────────

df    = load_data(CSV_PATH, GROUP_COL, GROUP_ORDER)
n     = len(VARIABLES)
ncols = min(NCOLS, n)
nrows = NROWS if NROWS else int(np.ceil(n / ncols))
fw    = FIG_WIDTH  if FIG_WIDTH  else 5 * ncols
fh    = FIG_HEIGHT if FIG_HEIGHT else 5 * nrows

fig, axes = plt.subplots(nrows, ncols, figsize=(fw, fh))
axes = np.array(axes).flatten()

for i, var in enumerate(VARIABLES):
    make_plot(axes[i], df, GROUP_COL, var, COLORS)

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

if FIGURE_TITLE:
    fig.suptitle(FIGURE_TITLE, fontsize=SUPTITLE_FONTSIZE,
                 fontweight=SUPTITLE_FONTWEIGHT, y=SUPTITLE_Y, ha=SUPTITLE_HA)

plt.tight_layout()
plt.subplots_adjust(top=SUBPLOT_TOP, hspace=SUBPLOT_HSPACE)

plot_path = resolve_path(PLOT_FILE)
plt.savefig(plot_path, dpi=DPI, bbox_inches="tight")
print(f"Plot saved → {plot_path}")
plt.show()

# ─── STATS TABLE ─────────────────────────────

stats_df = build_stats_table(df, GROUP_COL)
print("\n── Stats Summary ──")
print(stats_df.to_string(index=False))

if STATS_CSV:
    csv_path = resolve_path(STATS_CSV)
    stats_df.to_csv(csv_path, index=False)
    print(f"Stats saved → {csv_path}")
