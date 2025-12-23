"""Regression evaluation utilities for comparing model performance.

Provides statistical parity between:
1. Parametric: RM-ANOVA -> Tukey HSD -> Boxplots (Sorted by Mean)
2. Non-Parametric: Friedman -> Conover-Iman -> Boxplots (Sorted by Median)
"""

import itertools
import logging
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pingouin as pg
import scikit_posthocs as sp
import seaborn as sns
from scipy import stats
from sklearn.metrics import matthews_corrcoef, mean_absolute_error, r2_score, root_mean_squared_error
from statannotations.Annotator import Annotator
from statsmodels.stats.anova import AnovaRM
from statsmodels.stats.libqsturng import psturng

# Configure logging
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Global metric directions
METRIC_DIRECTIONS = {
    "r2": "maximize",
    "mae": "minimize",
    "rmse": "minimize",
    "rho": "maximize",
    "mcc": "maximize",
}

# -----------------------------------------------------------------------------
# Data Loading & Metrics
# -----------------------------------------------------------------------------


def load_results(results_map: dict[str, Path]) -> pd.DataFrame:
    """Loads results from a mapping of names to file paths.

    Supports both .csv and .json formats.

    Args:
        results_map: A dictionary where keys are method names and values
                     are Paths to the result files.

    Example:
        results_map = {
            "Model_A": Path("results/a.csv"),
            "Model_B": Path("results/b.json")
        }
    """
    df_list = []
    for name, path in results_map.items():
        logger.info("Loading results for '%s' from %s", name, path)

        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
        elif path.suffix.lower() == ".json":
            df = pd.read_json(path)
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}. Use .csv or .json")

        df["method"] = name
        df_list.append(df)

    # Ensure all dataframes have the same number of rows (parity check)
    sizes = [len(df) for df in df_list]
    if len(set(sizes)) != 1:
        raise ValueError(
            f"Data parity error: Methods have different row counts (folds): {dict(zip(results_map.keys(), sizes))}"
        )

    return pd.concat(df_list, ignore_index=True)


def calc_regression_metrics(
    results: pd.DataFrame,
    fold_col: str = "fold",
    method_col: str = "method",
    true_col: str = "y_test",
    pred_col: str = "test_pred",
    thresh: float = 1.8,
) -> pd.DataFrame:
    """Calculates MAE, RMSE, R2, Rho, and MCC per fold/method."""
    df_in = results.copy()
    df_in["true_class"] = df_in[true_col] > thresh
    df_in["pred_class"] = df_in[pred_col] > thresh

    calc_mcc = len(df_in["true_class"].unique()) == 2
    if not calc_mcc:
        logger.warning("Threshold %f does not create two classes. MCC will be NaN.", thresh)

    metric_list = []
    for (fold, method), v in df_in.groupby([fold_col, method_col]):
        mae = mean_absolute_error(v[true_col], v[pred_col])
        rmse = root_mean_squared_error(v[true_col], v[pred_col])
        r2 = r2_score(v[true_col], v[pred_col])
        rho, _ = stats.spearmanr(v[true_col], v[pred_col])
        mcc = matthews_corrcoef(v["true_class"], v["pred_class"]) if calc_mcc else np.nan
        metric_list.append([fold, method, mae, rmse, r2, rho, mcc])

    cols = [fold_col, method_col, "mae", "rmse", "r2", "rho", "mcc"]
    return pd.DataFrame(metric_list, columns=cols)


# -----------------------------------------------------------------------------
# Diagnostics & Stats
# -----------------------------------------------------------------------------
def calc_homogeneity_variances(results: pd.DataFrame, method_col: str = "method") -> None:
    """Levene's test for homogeneity of variances across methods."""
    metric_ls = results.columns.tolist()[2:]
    print("Levene's test results:")
    for metric in metric_ls:
        groups = results.groupby(method_col)[metric].apply(list)
        _, pvalue = stats.levene(*groups)
        print(f" {metric}: p-value = {pvalue: 0.5f}")


def plot_normality_diagnostic(results: pd.DataFrame, fold_col: str = "fold", method_col: str = "method") -> None:
    """Histogram and QQ plots of residuals (centered by method mean)."""
    df_norm = results.copy()
    metric_ls = df_norm.columns.tolist()[2:]

    for metric in metric_ls:
        group_means = df_norm.groupby(method_col)[metric].transform("mean")
        df_norm[metric] = df_norm[metric] - group_means

    n_metrics = len(metric_ls)
    fig, axes = plt.subplots(2, n_metrics, figsize=(4 * n_metrics, 7), squeeze=False)

    for i, metric in enumerate(metric_ls):
        subset = df_norm[metric]
        sns.histplot(subset, kde=True, ax=axes[0, i])
        axes[0, i].set_title(metric)
        stats.probplot(subset, dist="norm", plot=axes[1, i])
        axes[1, i].set_title("")
    plt.tight_layout()


def run_anova(results: pd.DataFrame, feature: str) -> float:
    """Repeated Measures ANOVA."""
    model = AnovaRM(data=results, depvar=feature, subject="fold", within=["method"]).fit()
    return float(model.anova_table["Pr > F"].iloc[0])


def run_friedman(results: pd.DataFrame, feature: str) -> float:
    """Friedman Test."""
    res = pg.friedman(results, dv=feature, within="method", subject="fold")
    return float(res["p-unc"].values[0])


def rm_tukey_hsd(df: pd.DataFrame, metric: str, group_col: str) -> tuple[pd.DataFrame, pd.Series]:
    """Repeated Measures Tukey HSD. Requires balanced design."""
    counts = df[group_col].value_counts()
    if len(counts.unique()) > 1:
        raise ValueError("RM-Tukey requires a balanced design (equal counts per method).")

    direction = METRIC_DIRECTIONS.get(metric, "maximize")
    df_means = df.groupby(group_col)[metric].mean().sort_values(ascending=(direction == "minimize"))

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        aov = pg.rm_anova(dv=metric, within=group_col, subject="fold", data=df, detailed=True)

    mse, df_resid, n_per_group = aov.loc[1, "MS"], aov.loc[1, "DF"], counts.iloc[0]
    tukey_se = np.sqrt(2 * mse / n_per_group)

    results_list = []
    for m1, m2 in itertools.combinations(df_means.index, 2):
        mean_diff = df_means.loc[m1] - df_means.loc[m2]
        studentized_range = np.abs(mean_diff) / tukey_se
        p_val = psturng(studentized_range * np.sqrt(2), len(df_means), df_resid)
        if isinstance(p_val, np.ndarray | list):
            p_val = p_val[0]
        results_list.append({"group1": m1, "group2": m2, "p-adj": p_val})

    return pd.DataFrame(results_list), df_means


def pitman_morgan_paired_variance_test(
    results: pd.DataFrame, metric: str, method_a: str, method_b: str, fold_col: str = "fold"
) -> float:
    """Pitman-Morgan test for paired variance equality."""
    xa = results[results["method"] == method_a].set_index(fold_col)[metric].sort_index()
    xb = results[results["method"] == method_b].set_index(fold_col)[metric].sort_index()
    common = xa.index.intersection(xb.index)
    if len(common) < 3:
        return np.nan

    x, y = xa.loc[common].values, xb.loc[common].values
    s, d = x + y, x - y
    r = np.corrcoef(s, d)[0, 1]
    n = len(common)
    t_stat = r * np.sqrt((n - 2) / max(1e-12, (1 - r**2)))
    return 2 * (1 - stats.t.cdf(np.abs(t_stat), n - 2))


def _starify(p: float | None) -> str:
    if p is None or np.isnan(p):
        return "ns"
    if p <= 1e-4:
        return "****"
    if p <= 1e-3:
        return "***"
    if p <= 1e-2:
        return "**"
    if p <= 0.05:
        return "*"
    return "ns"


def get_cld_table(
    results: pd.DataFrame, metrics: str | list[str], parametric: bool = True, alpha: float = 0.05
) -> pd.DataFrame:
    """Generates a Compact Letter Display (CLD) table for one or more metrics.

    The first metric in the list determines the statistical grouping (CLD) and sorting.
    """
    metrics_list = [metrics] if isinstance(metrics, str) else metrics
    primary_metric = metrics_list[0]

    direction = METRIC_DIRECTIONS.get(primary_metric, "maximize")
    minimize = direction == "minimize"
    methods = results["method"].unique()

    if parametric:
        tukey_tab, primary_stats = rm_tukey_hsd(results, primary_metric, "method")
        p_matrix = pd.DataFrame(1.0, index=methods, columns=methods)
        for _, row in tukey_tab.iterrows():
            p_matrix.loc[row["group1"], row["group2"]] = row["p-adj"]
            p_matrix.loc[row["group2"], row["group1"]] = row["p-adj"]
        val_suffix = "mean"
    else:
        results_wide = results.pivot_table(index="fold", columns="method", values=primary_metric, aggfunc="mean")
        p_matrix = sp.posthoc_conover_friedman(results_wide, p_adjust="holm")
        primary_stats = results.groupby("method")[primary_metric].median()
        val_suffix = "median"

    # Adjacency: edge if NOT significantly different (p > alpha)
    adj = {m: set() for m in methods}
    for i, m1 in enumerate(methods):
        for m2 in methods[i + 1 :]:
            if p_matrix.loc[m1, m2] > alpha:
                adj[m1].add(m2)
                adj[m2].add(m1)

    # Bron-Kerbosch for maximal cliques
    cliques = []

    def bk(r, p, x):
        if not p and not x:
            cliques.append(r)
            return
        u = max(p | x, key=lambda node: len(adj[node] & p))
        for v in list(p - adj[u]):
            bk(r | {v}, p & adj[v], x & adj[v])
            p.remove(v)
            x.add(v)

    bk(set(), set(methods), set())

    # Sort methods by performance (best first)
    sorted_methods = primary_stats.sort_values(ascending=minimize).index.tolist()

    # Sort cliques by the rank of their best-performing member
    clique_info = []
    for c in cliques:
        best_rank = min(sorted_methods.index(m) for m in c)
        clique_info.append((best_rank, c))
    clique_info.sort()

    method_letters = {m: [] for m in methods}
    for i, (_, c) in enumerate(clique_info):
        letter = chr(97 + i) if i < 26 else f"z{i}"
        for m in c:
            method_letters[m].append(letter)

    # Collect stats for all metrics
    all_dfs = []
    for m in metrics_list:
        if parametric:
            m_stat = results.groupby("method")[m].mean().rename(f"{m}_{val_suffix}")
        else:
            m_stat = results.groupby("method")[m].median().rename(f"{m}_{val_suffix}")
        m_std = results.groupby("method")[m].std().rename(f"{m}_std")
        all_dfs.extend([m_stat, m_std])

    res_df = pd.concat(all_dfs, axis=1)
    res_df["cld"] = ["".join(method_letters[m]) for m in res_df.index]

    primary_col = f"{primary_metric}_{val_suffix}"
    res_df = res_df.sort_values(primary_col, ascending=minimize)

    # Create pretty version: round to 2 decimal places and combine +/- std
    pretty_data = {"method": res_df.index, "cld": res_df["cld"]}
    for m in metrics_list:
        stat_col = f"{m}_{val_suffix}"
        std_col = f"{m}_std"
        pretty_data[m] = [f"{v:.2f} +/- {s:.2f}" for v, s in zip(res_df[stat_col], res_df[std_col])]

    return pd.DataFrame(pretty_data).reset_index(drop=True)


# -----------------------------------------------------------------------------
# Visualization
# -----------------------------------------------------------------------------


def plot_method_comparison(
    results: pd.DataFrame,
    metric: str,
    y_lim: tuple[float, float] | None = None,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (10, 6),
) -> None:
    """Parametric path: Boxplots sorted/highlighted by MEAN, using Tukey HSD."""
    direction = METRIC_DIRECTIONS.get(metric, "maximize")
    minimize = direction == "minimize"

    try:
        anova_p = run_anova(results, metric)
    except Exception:
        anova_p = np.nan

    tukey_tab, df_means = rm_tukey_hsd(results, metric, "method")
    best_method = df_means.idxmin() if minimize else df_means.idxmax()

    order = df_means.index.tolist()[::-1]
    palette = {m: "orange" if m == best_method else "steelblue" for m in order}

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    sns.boxplot(
        data=results,
        x="method",
        y=metric,
        hue="method",
        order=order,
        hue_order=order,
        palette=palette,
        legend=False,
        ax=ax,
        showmeans=True,
        meanprops={"marker": "o", "markerfacecolor": "white", "markeredgecolor": "black"},
    )

    ax.set_title(f"Parametric: {metric}\nRM-ANOVA p={anova_p:.2e} | Tukey α=0.05")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    if y_lim:
        ax.set_ylim(y_lim)

    comparisons = tukey_tab[(tukey_tab["group1"] == best_method) | (tukey_tab["group2"] == best_method)]
    pairs = comparisons[["group1", "group2"]].values.tolist()
    p_means = comparisons["p-adj"].tolist()
    p_vars = [pitman_morgan_paired_variance_test(results, metric, a, b) for a, b in pairs]
    labels = [f"μ:{_starify(pm)} σ:{_starify(pv)}" for pm, pv in zip(p_means, p_vars)]

    if pairs:
        annotator = Annotator(ax, pairs, data=results, x="method", y=metric, order=order)
        annotator.configure(test=None, text_format="simple", loc="inside", verbose=0)
        annotator.set_custom_annotations(labels)
        annotator.annotate()


def plot_method_comparison_nonparametric(
    results: pd.DataFrame,
    metric: str,
    y_lim: tuple[float, float] | None = None,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (10, 6),
) -> None:
    """Non-parametric path: Boxplots sorted/highlighted by MEDIAN, using Conover-Iman."""
    direction = METRIC_DIRECTIONS.get(metric, "maximize")
    minimize = direction == "minimize"

    try:
        friedman_p = run_friedman(results, metric)
    except Exception:
        friedman_p = np.nan

    stats_df = results.groupby("method")[metric].median()
    best_method = stats_df.idxmin() if minimize else stats_df.idxmax()
    order = stats_df.sort_values(ascending=not minimize).index.tolist()
    palette = {m: "orange" if m == best_method else "steelblue" for m in order}

    results_wide = results.pivot_table(index="fold", columns="method", values=metric, aggfunc="mean")
    df_pvals = sp.posthoc_conover_friedman(results_wide, p_adjust="holm")

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    sns.boxplot(
        data=results,
        x="method",
        y=metric,
        hue="method",
        order=order,
        hue_order=order,
        palette=palette,
        legend=False,
        ax=ax,
        showmeans=True,
        meanprops={"marker": "o", "markerfacecolor": "white", "markeredgecolor": "black"},
    )

    ax.set_title(f"Non-Parametric: {metric}\nFriedman p={friedman_p:.2e} | Conover-Holm α=0.05")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    if y_lim:
        ax.set_ylim(y_lim)

    sub_p = df_pvals.loc[best_method].drop(best_method, errors="ignore")
    pairs = [(best_method, col) for col in sub_p.index]
    p_ranks = sub_p.values.tolist()
    p_vars = [pitman_morgan_paired_variance_test(results, metric, a, b) for a, b in pairs]
    labels = [f"rnk:{_starify(pr)} σ:{_starify(pv)}" for pr, pv in zip(p_ranks, p_vars)]

    if pairs:
        annotator = Annotator(ax, pairs, data=results, x="method", y=metric, order=order)
        annotator.configure(test=None, text_format="simple", loc="inside", verbose=0)
        annotator.set_custom_annotations(labels)
        annotator.annotate()
