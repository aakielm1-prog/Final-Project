"""
analyze.py — Kydd Security Dilemma ABM
=======================================
Reads the batch run CSV produced by batchrun.py and plots the core result:
trust trap rate vs number of expansionists, with one line per contagion level.

Run with:
    python analyze.py

Output:
    tipping_point.png — saved in the same folder as this script.
"""

import pandas as pd
import matplotlib.pyplot as plt

# ── Load the batch run results ────────────────────────────────────────────
# Each row is one model run (one parameter combination × one seed).
# The CSV contains all parameter values plus final-round outcome variables.
df = pd.read_csv("batchrun_results.csv")

# ── Average over the 10 random seeds ─────────────────────────────────────
# Each parameter combination was run 10 times with different RNG seeds to
# reduce noise from stochastic initial conditions.  We group by the two
# variable parameters and take the mean of all numeric outcome columns,
# collapsing the 1,000 rows down to 100 (20 expansionist levels × 5 α values).
grouped = (
    df
    .groupby(["n_expansionists", "contagion_alpha"])
    .mean(numeric_only=True)
    .reset_index()
)

# ── Build the figure ──────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))

# Plot one line per contagion level (α).
# Each line shows how the trust trap rate changes as the number of
# expansionists increases from 0 to 95, holding α fixed.
# The trust_trap_rate is the fraction of security-seeker pairs where BOTH
# agents believe too little to cooperate — Kydd's core pathology.
for alpha, grp in grouped.groupby("contagion_alpha"):
    ax.plot(
        grp["n_expansionists"],   # x-axis: number of greedy agents in the population
        grp["trust_trap_rate"],   # y-axis: fraction of S-S dyads stuck in mutual defection
        label=f"α={alpha}",       # label identifies the contagion strength
        lw=2,                     # line width
    )

# ── Axis labels and title ─────────────────────────────────────────────────
ax.set_xlabel("Number of Expansionists")   # out of 195 total agents
ax.set_ylabel("Trust Trap Rate")           # 0 = no trapped pairs; 1 = all pairs trapped
ax.set_title("Tipping Point: Expansionists vs Trust Trap")
ax.legend(title="Contagion α")             # α=0 is baseline (no gossip); higher α = more belief sharing

# ── Save ──────────────────────────────────────────────────────────────────
plt.tight_layout()                          # prevent labels being cut off
plt.savefig("tipping_point.png", dpi=150)  # high-resolution PNG for the paper
print("Saved tipping_point.png")
