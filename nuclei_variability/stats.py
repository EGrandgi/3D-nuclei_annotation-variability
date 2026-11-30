"""Statistics helpers: significance stars, group comparison tests, SEM, and the text reports."""
from typing import NamedTuple

import numpy as np
from scipy.stats import f_oneway, kruskal


def pval_stars(pvalue):
    if pvalue <= 0.001:
        return '***'
    elif pvalue <= 0.01:
        return '**'
    elif pvalue <= 0.05:
        return '*'
    else:
        return ''


class GroupTestResult(NamedTuple):
    """ANOVA and Kruskal-Wallis comparison of several groups, with the report lines describing them."""
    anova_stat: float
    anova_p: float
    kruskal_stat: float
    kruskal_p: float
    anova_text: str
    kruskal_text: str


def run_group_tests(groups, description):
    """One-way ANOVA and Kruskal-Wallis test on a list of groups (sequences of values).

    `description` is inserted in the report lines, e.g. '(middle slices) Expe 1 vs. Expe 2'.
    """
    stat_anova, pval_anova = f_oneway(*groups)
    stat_kruskal, pval_kruskal = kruskal(*groups)
    anova_text = f'ANOVA {description} - F: {stat_anova:.2f}, p: {pval_anova:.2e}{pval_stars(pval_anova)}'
    kruskal_text = f'Kruskal {description} - H: {stat_kruskal:.2f}, p: {pval_kruskal:.2e}{pval_stars(pval_kruskal)}'
    return GroupTestResult(stat_anova, pval_anova, stat_kruskal, pval_kruskal, anova_text, kruskal_text)


def std_and_sem(df, column):
    """Standard deviation and standard error of the mean of one column of `df`."""
    std = df[[column]].std().values[0]
    sem = (std / np.sqrt(len(df)))
    return std, sem


def write_tests_report(path, header, results):
    """Write `header` then the ANOVA / Kruskal lines of each GroupTestResult in `results`."""
    with open(path, 'w') as f:
        f.write(header)
        for result in results:
            f.write(f'{result.anova_text}\n')
            f.write(f'{result.kruskal_text}\n')


def write_sem_report(path, header, entries):
    """Write `header`, then one block per entry: (title, std, sem), separated by blank lines."""
    with open(path, 'w') as f:
        f.write(header)
        f.write('\n')
        for i, (title, std, sem) in enumerate(entries):
            if i > 0:
                f.write('\n')
            f.write(f"{title}:\n")
            f.write(f"std: {std:.2e}\n")
            f.write(f"SEM: {sem:.2e}\n")
