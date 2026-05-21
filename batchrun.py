"""
batchrun.py — Kydd Security Dilemma ABM  (Mesa 3.x)
=====================================================
Uses mesa.batch_run to run the model across a parameter grid and save
results to CSV for analysis.

Usage
-----
    python batchrun.py

Output
------
    batchrun_results.csv  — one row per (parameter combination × seed),
                            containing all model_reporter values from the
                            final round plus all parameter values.

mesa.batch_run key arguments
-----------------------------
    model_cls          : the Model class to instantiate
    parameters         : dict of {param_name: list_of_values}.
                         Single values are treated as fixed;
                         lists are expanded into the full factorial grid.
    iterations         : replications per parameter combination.
                         Mesa generates distinct rng seeds automatically.
    max_steps          : how many times model.step() is called per run.
                         Set this equal to T.
    data_collection_period : -1 = collect only at the final step (default).
                              n = collect every n steps (gives time series).
    number_processes   : None = use all CPUs; 1 = single-core (safer on
                         Windows; required for debugging).

Notes
-----
- batch_run manages rng seeds automatically across iterations, so you do
  NOT pass seed as a variable parameter.  Each iteration gets a distinct
  reproducible seed.
- All parameters passed to batch_run must be accepted as keyword arguments
  by KyddModel.__init__.
- The returned list of dicts contains: all parameter values, RunId,
  iteration, Step, and all model_reporter values at collection time.
"""

from __future__ import annotations

import pandas as pd
from mesa import batch_run
from model import KyddModel

# ── Parameter grid ───────────────────────────────────────────────────────
# Single values → held fixed across all runs (control variables).
# Lists         → expanded into the full factorial grid (treatment variables).
#
# The two variable parameters correspond directly to the research design:
#   n_expansionists : the main treatment — how many greedy states exist?
#   contagion_alpha : the secondary treatment — does gossip change outcomes?
#
# All other parameters are held at theoretical baseline values.

PARAMETERS = {
    # ── Fixed parameters ─────────────────────────────────────────────────
    "N":           195,    # total agents (states in the system)
    "T":           300,    # rounds per simulation run
    "g_bar":       2.0,    # mean gain from exploitation (log-normal draw mean)
    "l_bar":       2.0,    # mean loss from being exploited
    "c_bar":       1.0,    # mean cost of conflict — lower than gains, creating dilemma
    "phi_scale":   1.0,    # full range of first-mover advantage values
    "epsilon_bar": 0.25,   # moderate signal noise — some learning, some uncertainty

    # ── Variable parameters ───────────────────────────────────────────────
    # n_expansionists: 20 levels from 0 (no greedy states) to 95 (~49%)
    # range(0, 100, 5) produces [0, 5, 10, 15, ..., 95]
    "n_expansionists": list(range(0, 100, 5)),

    # contagion_alpha: 5 levels from no gossip to moderate social learning
    # α=0.0 is the baseline (original model, no contagion)
    # α=0.5 means beliefs shift halfway toward partner's view each meeting
    "contagion_alpha": [0.0, 0.1, 0.2, 0.3, 0.5],
}

# Number of replications per parameter combination.
# Each replication uses a different random seed, managed automatically by Mesa.
# 10 seeds provides enough variation to average out stochastic noise from
# random initial beliefs and pairing order.
N_ITERATIONS = 10

# Must match PARAMETERS["T"] — tells batch_run when to stop each run
T = 300


if __name__ == "__main__":

    # ── Print run summary before starting ────────────────────────────────
    from math import prod

    # Count how many distinct parameter combinations exist
    # (product of the lengths of all list-valued parameters)
    n_combos = prod(
        len(v) for v in PARAMETERS.values() if isinstance(v, list)
    )
    print(f"Parameter combinations : {n_combos}")     # 20 × 5 = 100
    print(f"Replications each      : {N_ITERATIONS}") # 10 seeds per combination
    print(f"Total runs             : {n_combos * N_ITERATIONS}")  # 1,000 total
    print("Starting batch run …\n")

    # ── Execute the batch run ─────────────────────────────────────────────
    # batch_run returns a list of dicts, one per completed run.
    # Each dict contains: all parameter values, RunId, iteration, Step,
    # and all DataCollector model_reporter values from the final step.
    #
    # number_processes=None uses all available CPU cores in parallel.
    # On Windows, if this causes errors, change to number_processes=1.
    results = batch_run(
        model_cls=KyddModel,
        parameters=PARAMETERS,
        iterations=N_ITERATIONS,
        max_steps=T,
        data_collection_period=-1,   # only collect at the final step (round 300)
        number_processes=None,       # None = all CPUs; 1 = single-core for debugging
        display_progress=True,       # show a progress bar in the terminal
    )

    # ── Convert to DataFrame and save ────────────────────────────────────
    # Each row is one run; columns are parameter values + outcome variables.
    df = pd.DataFrame(results)

    df.to_csv("batchrun_results.csv", index=False)
    print(f"\nSaved {len(df)} rows → batchrun_results.csv")
    print(df.head())
    print("\nColumns:", list(df.columns))


# ═══════════════════════════════════════════════════════════════════════ #
#  Analysis helpers                                                        #
#  These functions can be imported into a notebook or analysis script.    #
# ═══════════════════════════════════════════════════════════════════════ #

def load_results(path: str = "batchrun_results.csv") -> pd.DataFrame:
    """
    Load the batch results CSV and return a DataFrame averaged over seeds.

    Groups by all four variable parameters and takes the mean of all
    numeric columns, collapsing 1,000 rows (100 combos × 10 seeds) to
    100 rows (one per parameter combination).
    """
    df = pd.read_csv(path)

    # Group by the variable parameters to average over seeds
    group_cols = ["n_expansionists", "contagion_alpha"]
    return df.groupby(group_cols).mean(numeric_only=True).reset_index()


def tipping_point_df(
    path: str = "batchrun_results.csv",
) -> pd.DataFrame:
    """
    Return mean trust_trap_rate and delta_t vs n_expansionists, averaged
    over seeds, with one row per (n_expansionists, contagion_alpha) pair.

    This is the primary result table: it shows whether the trust trap rate
    rises sharply at some threshold of expansionist prevalence (the tipping
    point hypothesis) and whether contagion changes that threshold.

    Usage:
        df = tipping_point_df()
        import matplotlib.pyplot as plt
        for alpha, grp in df.groupby("contagion_alpha"):
            plt.plot(grp["n_expansionists"], grp["trust_trap_rate"],
                     label=f"α={alpha}")
        plt.legend()
        plt.savefig("tipping_point.png")
    """
    df = pd.read_csv(path)

    # Average the key outcome variables over seeds, grouped by the two
    # treatment parameters
    return (
        df
        .groupby(["n_expansionists", "contagion_alpha"])[
            ["trust_trap_rate", "delta_t", "mean_belief_S", "mean_belief_E"]
        ]
        .mean()
        .reset_index()
    )
