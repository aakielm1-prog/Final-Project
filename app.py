"""
app.py — Kydd Security Dilemma ABM · Solara Interface  (Mesa 3.x)
==================================================================
Provides the interactive web UI for exploring the model in real time.
Run with:
    solara run app.py

Solara works by defining reactive state variables and component functions.
When a reactive variable changes (e.g. a slider moves), Solara automatically
re-renders only the components that depend on it — no manual refresh needed.

Mesa 3.x changes from the standalone version
---------------------------------------------
Two lines changed in run_simulation():
  - model.run()  →  model.run_model()
    Mesa drives the step loop; run_model() calls step() until
    self.running = False (set when self.steps >= T).

  - results.set(history)  →  convert DataCollector DataFrame to dict
    model.get_history() returns a pandas DataFrame from DataCollector.
    We convert it to the {column: [values]} dict that ChartsPanel expects,
    and add a "round" key (0 … T-1) as the x-axis.

UI layout
---------
Page
├── ParameterPanel  (left sidebar — sliders, run button, summary table)
└── ChartsPanel     (right area  — four matplotlib figures)
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")   # use non-interactive backend — required for server-side rendering
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import solara
from model import KyddModel


# ═══════════════════════════════════════════════════════════════════════ #
#  Reactive state                                                         #
#  These variables are shared across all components.  When any of them   #
#  changes, every component that reads it is automatically re-rendered.  #
# ═══════════════════════════════════════════════════════════════════════ #

# ── Model parameters (bound to sliders in ParameterPanel) ────────────────
n_agents            = solara.reactive(195)   # total agents N
n_expansionists     = solara.reactive(30)    # number of always-defect agents
n_rounds            = solara.reactive(300)   # simulation length T
seed_val            = solara.reactive(42)    # RNG seed for reproducibility
g_bar_val           = solara.reactive(2.0)   # mean gain from exploitation
l_bar_val           = solara.reactive(2.0)   # mean loss from being exploited
c_bar_val           = solara.reactive(1.0)   # mean cost of conflict
phi_scale_val       = solara.reactive(1.0)   # first-mover advantage scale (0–1)
epsilon_bar_val     = solara.reactive(0.25)  # signal error rate (0.05–0.45)
contagion_alpha_val = solara.reactive(0.0)   # gossip / belief contagion strength (0–1)

# ── UI state (not model parameters) ──────────────────────────────────────
results       = solara.reactive(None)   # history dict from completed run; None = no run yet
summary_state = solara.reactive({})    # final-round summary dict for the sidebar table
is_running    = solara.reactive(False)  # True while model is executing — disables Run button
error_msg     = solara.reactive("")     # non-empty string = display a warning in the sidebar


# ═══════════════════════════════════════════════════════════════════════ #
#  Simulation runner                                                      #
# ═══════════════════════════════════════════════════════════════════════ #

def run_simulation() -> None:
    """
    Instantiate and run the model, then push results into reactive state.
    Called when the user clicks the Run button.

    Runs synchronously (blocks the UI thread) until all T rounds complete.
    is_running is set True at the start and False in the finally block so
    the button is always re-enabled even if an error occurs.
    """
    is_running.set(True)   # disable the Run button and show progress bar
    error_msg.set("")      # clear any previous error message

    try:
        # Build the model from current slider values
        model = KyddModel(
            N=n_agents.value,
            n_expansionists=n_expansionists.value,
            T=n_rounds.value,
            seed=seed_val.value,
            g_bar=g_bar_val.value,
            l_bar=l_bar_val.value,
            c_bar=c_bar_val.value,
            phi_scale=phi_scale_val.value,
            epsilon_bar=epsilon_bar_val.value,
            contagion_alpha=contagion_alpha_val.value,
        )

        # Mesa 3.x: run_model() calls step() in a loop until self.running = False.
        # The model sets self.running = False once self.steps >= T.
        model.run_model()

        # Mesa stores outcomes in a DataCollector DataFrame, not a plain dict.
        # get_history() retrieves it; to_dict(orient="list") converts each
        # column to a Python list so ChartsPanel can index it directly.
        # "round" is added as 0…T-1 to serve as the x-axis in all four panels.
        df = model.get_history()
        history = df.to_dict(orient="list")
        history["round"] = list(range(len(df)))  # x-axis: round numbers 0 to T-1

        # Push results into reactive state — triggers ChartsPanel to re-render
        results.set(history)
        # Push summary dict — triggers the sidebar summary table to update
        summary_state.set(model.summary())

    except Exception as exc:
        # Surface any model errors in the UI rather than crashing silently
        error_msg.set(f"Error: {exc}")
    finally:
        # Always re-enable the Run button, even if an error occurred
        is_running.set(False)


# ═══════════════════════════════════════════════════════════════════════ #
#  Sub-components                                                         #
# ═══════════════════════════════════════════════════════════════════════ #

@solara.component
def ParameterPanel() -> None:
    """
    Left-hand sidebar containing all parameter sliders, the Run button,
    and the final-round summary statistics table.

    Each SliderInt / SliderFloat is bound to a reactive variable.
    Solara automatically re-renders the label text when the slider moves.
    """

    solara.Markdown("## ⚙️ Parameters")

    # ── Population ───────────────────────────────────────────────────────
    solara.Markdown("**Population**")
    solara.SliderInt(
        label="Total Agents (N)",
        value=n_agents,       # bound to reactive — moving slider updates n_agents.value
        min=20, max=300, step=5,
    )

    # Compute the expansionist percentage for the live label
    # max(n_agents.value, 1) guards against division by zero if N somehow reaches 0
    n_exp_max = max(1, n_agents.value - 1)   # cannot have ALL agents be expansionists
    pct = 100.0 * n_expansionists.value / max(n_agents.value, 1)

    solara.Markdown(f"**🔴 Greedy Agents (Expansionists) — {pct:.1f}% of population**")
    solara.Markdown(
        "_Expansionists always defect, creating the security dilemma for cooperative agents._"
    )
    solara.SliderInt(
        label=f"Expansionists: {n_expansionists.value} / {n_agents.value}",
        value=n_expansionists,
        min=0, max=n_exp_max, step=1,
    )

    solara.Markdown("---")

    # ── Belief contagion ──────────────────────────────────────────────────
    # α = 0 reproduces the original Kydd model with no gossip.
    # α > 0 enables the belief contagion extension.
    solara.Markdown("**🔗 Belief Contagion  α** _(gossip about shared contacts)_")
    solara.Markdown(
        "_After each dyadic interaction, paired agents share beliefs about "
        "third parties both have previously met. "
        "Higher α → faster cascade propagation. "
        "0 = no gossip (original model); 0.2 = moderate social learning; "
        "1 = full belief swap each meeting._"
    )
    solara.SliderFloat(
        label=f"α = {contagion_alpha_val.value:.2f}",
        value=contagion_alpha_val,
        min=0.0, max=1.0, step=0.05,
    )

    solara.Markdown("---")

    # ── First-mover advantage ─────────────────────────────────────────────
    # φ = 0: no offensive advantage; thresholds are lower; cooperation easier.
    # φ = 1: full range of offensive advantage drawn for each agent.
    solara.Markdown("**⚔️ First-Mover Advantage  φ** _(exogenous, fixed per agent)_")
    solara.Markdown(
        "_How much an agent gains by striking first. Higher φ raises trust "
        "thresholds (harder to cooperate) and worsens the CD payoff. "
        "0 = no offensive advantage; 1 = full range._"
    )
    solara.SliderFloat(
        label=f"φ scale: {phi_scale_val.value:.2f}",
        value=phi_scale_val,
        min=0.0, max=1.0, step=0.05,
    )

    solara.Markdown("---")

    # ── Signal error rate ─────────────────────────────────────────────────
    # Controls how informative observed actions are for Bayesian updating.
    # Low ε̄ → defection strongly indicates expansionist type → fast learning.
    # High ε̄ → defection barely distinguishes types → slow or no learning.
    solara.Markdown("**🔭 Signal Error Rate  ε̄**")
    solara.Markdown(
        "_How noisy is information about agent types. Lower = sharper "
        "Bayesian updates; beliefs converge faster. "
        "0.5 = pure noise (no learning)._"
    )
    solara.SliderFloat(
        label=f"ε̄ = {epsilon_bar_val.value:.2f}",
        value=epsilon_bar_val,
        min=0.05, max=0.45, step=0.01,
    )

    solara.Markdown("---")

    # ── Simulation length and seed ────────────────────────────────────────
    solara.Markdown("**Simulation**")
    solara.SliderInt(
        label="Rounds (T)",
        value=n_rounds,
        min=50, max=1000, step=50,
    )
    solara.SliderInt(
        label="Random Seed",    # changing seed reruns with different initial conditions
        value=seed_val,
        min=0, max=999, step=1,
    )

    solara.Markdown("---")

    # ── Payoff distribution scales ────────────────────────────────────────
    # These set the log-normal means for g, l, and c draws.
    # Higher ḡ relative to l̄ and c̄ makes the system more aggressive;
    # higher c̄ makes mutual defection more costly.
    solara.Markdown("**Payoff Distribution Scales** _(log-normal means)_")
    solara.SliderFloat(
        label="Mean Gain  ḡ",       # mean value of gaining at opponent's expense
        value=g_bar_val,
        min=0.5, max=5.0, step=0.1,
    )
    solara.SliderFloat(
        label="Mean Loss  l̄",       # mean cost of being exploited
        value=l_bar_val,
        min=0.5, max=5.0, step=0.1,
    )
    solara.SliderFloat(
        label="Mean Conflict Cost  c̄",  # mean cost of mutual defection (war)
        value=c_bar_val,
        min=0.1, max=3.0, step=0.1,
    )

    solara.Markdown("---")

    # ── Run button ────────────────────────────────────────────────────────
    # Label switches to "Running…" and button is disabled while executing.
    # ProgressLinear shows an indeterminate progress bar during the run.
    solara.Button(
        label="▶  Run Simulation" if not is_running.value else "Running…",
        on_click=run_simulation,
        disabled=is_running.value,   # prevents double-clicking during execution
        color="primary",
    )
    if is_running.value:
        solara.ProgressLinear(True)  # indeterminate spinner — model doesn't report progress mid-run
    if error_msg.value:
        solara.Warning(error_msg.value)  # display any runtime error from the model

    # ── Final-round summary table ─────────────────────────────────────────
    # Only rendered after a successful run (stats dict is non-empty).
    # Values come from model.summary(), which reads the last DataCollector row.
    stats = summary_state.value
    if stats:
        solara.Markdown("---")
        solara.Markdown("**Final-Round Summary**")

        # Extract scalar descriptors for the table header rows
        ns            = stats.get("n_security_seekers", "—")
        ne            = stats.get("n_expansionists",    "—")
        pct_e         = stats.get("pct_expansionists",  0.0)
        mean_phi      = stats.get("mean_phi",           0.0)   # actual mean φ across agents
        eps_used      = stats.get("epsilon_bar",        0.0)
        alpha_used    = stats.get("contagion_alpha",    0.0)
        mean_contacts = stats.get("mean_contacts",      0.0)   # mean distinct partners met

        # Render as a Markdown table — Solara converts this to an HTML table
        solara.Markdown(
            f"| Metric | Value |\n"
            f"|--------|-------|\n"
            f"| Security Seekers | **{ns}** |\n"
            f"| Expansionists | **{ne}** ({pct_e:.1f}%) |\n"
            f"| Mean φ (actual) | **{mean_phi:.3f}** |\n"
            f"| Signal error ε̄ | **{eps_used:.2f}** |\n"
            f"| Contagion α | **{alpha_used:.2f}** |\n"
            f"| Mean contacts/agent | **{mean_contacts:.1f}** |\n"
            f"| S cooperation rate δ | **{stats.get('final_delta_t', 0):.3f}** |\n"
            f"| S–S mutual cooperation | **{stats.get('final_ss_coop_rate', 0):.3f}** |\n"
            f"| Exploitation rate | **{stats.get('final_se_exploit_rate', 0):.3f}** |\n"
            f"| Conflict rate | **{stats.get('final_conflict_rate', 0):.3f}** |\n"
            f"| Trust trap rate | **{stats.get('final_trust_trap_rate', 0):.3f}** |\n"
            f"| Mean P(S) about S | **{stats.get('final_mean_belief_S', 0):.3f}** |\n"
            f"| Belief std — S | **{stats.get('final_belief_std_S', 0):.3f}** |\n"
            f"| Mean P(S) about E | **{stats.get('final_mean_belief_E', 0):.3f}** |\n"
            f"| Belief std — E | **{stats.get('final_belief_std_E', 0):.3f}** |\n"
            f"| Mean payoff — S | **{stats.get('final_mean_payoff_S', 0):.2f}** |\n"
            f"| Mean payoff — E | **{stats.get('final_mean_payoff_E', 0):.2f}** |"
        )


@solara.component
def ChartsPanel() -> None:
    """
    Right-hand display area containing four matplotlib panels, each showing
    a different dimension of the simulation output over time.

    Panel A — Cooperation Rates: tracks whether S agents are cooperating
    Panel B — Belief Dynamics: tracks whether agents learn the true types
    Panel C — Trust Trap & Conflict: tracks pathological outcomes
    Panel D — Cumulative Payoffs: tracks welfare by type over time

    hist is None before the first run — shows an instruction message instead.
    After each run, results.value is updated and this component re-renders.
    """

    hist = results.value   # the history dict, or None if no run yet

    # Show placeholder message before any simulation has been run
    if hist is None:
        solara.Info(
            "Configure parameters in the sidebar and click ▶ Run Simulation."
        )
        return

    rounds = hist["round"]   # x-axis for all panels: [0, 1, 2, ..., T-1]

    # ── Consistent colour palette across all panels ───────────────────────
    C_BLUE   = "#1d6fa4"   # security seekers / S beliefs
    C_GREEN  = "#1a9850"   # S-S mutual cooperation
    C_RED    = "#d73027"   # expansionists / E beliefs / conflict
    C_PURPLE = "#6a3d9a"   # trust trap
    C_AMBER  = "#e07b00"   # exploitation

    # ── Figure layout ─────────────────────────────────────────────────────
    # 2×2 grid of subplots using GridSpec for fine-grained spacing control
    fig = plt.figure(figsize=(12, 8))
    fig.patch.set_facecolor("#f8f9fa")  # light grey figure background

    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        hspace=0.48,   # vertical space between rows
        wspace=0.38,   # horizontal space between columns
        left=0.07, right=0.97, top=0.91, bottom=0.09,  # outer margins
    )

    # Pull run metadata from summary for the figure title
    n_e   = summary_state.value.get("n_expansionists",  n_expansionists.value)
    n_tot = summary_state.value.get("n_agents",          n_agents.value)
    alpha = summary_state.value.get("contagion_alpha",   contagion_alpha_val.value)
    fig.suptitle(
        f"Kydd's Security Dilemma  ·  {n_e} expansionists / {n_tot} agents"
        f"  ·  contagion α = {alpha:.2f}",
        fontsize=11, fontweight="bold", color="#222",
    )

    def style(ax: plt.Axes, title: str, ylabel: str, ylim=None) -> None:
        """Apply consistent visual styling to a subplot axis."""
        ax.set_facecolor("#ffffff")
        ax.set_title(title, fontsize=10, fontweight="bold", pad=6, color="#1a1a2e")
        ax.set_xlabel("Round", fontsize=8, color="#555")
        ax.set_ylabel(ylabel, fontsize=8, color="#555")
        ax.tick_params(labelsize=7, colors="#555")
        ax.spines[["top", "right"]].set_visible(False)    # remove chart border lines
        ax.spines[["left", "bottom"]].set_color("#ccc")
        ax.grid(axis="y", alpha=0.3, linewidth=0.6)       # subtle horizontal grid
        if ylim is not None:
            ax.set_ylim(*ylim)

    # ── Panel A: Cooperation rates ────────────────────────────────────────
    # delta_t   = fraction of S agents who cooperated this round (all S agents)
    # ss_coop_rate = fraction of S-S dyads where BOTH cooperated (mutual cooperation)
    # The gap between the two lines shows how much S-E encounters suppress cooperation.
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(rounds, hist["delta_t"],      color=C_BLUE,  lw=1.8, label="S cooperation rate (δ)")
    ax.plot(rounds, hist["ss_coop_rate"], color=C_GREEN, lw=1.8, ls="--", label="S–S mutual cooperation")
    ax.legend(fontsize=7, framealpha=0.7)
    style(ax, "A · Cooperation Rates", "Rate", ylim=(-0.03, 1.03))

    # ── Panel B: Belief dynamics with ±1 std shaded bands ────────────────
    # Mean beliefs about S-types should rise toward 1 as agents learn.
    # Mean beliefs about E-types should fall toward 0 as defection signals accumulate.
    # The shaded ±1 std bands reveal whether beliefs are homogeneous (narrow band)
    # or heterogeneous across agent pairs (wide band — cascade still propagating).
    ax = fig.add_subplot(gs[0, 1])

    mb_s = np.array(hist["mean_belief_S"])   # mean posterior P(S) about S-type agents
    mb_e = np.array(hist["mean_belief_E"])   # mean posterior P(S) about E-type agents
    sd_s = np.array(hist["belief_std_S"])    # std-dev of beliefs about S-type agents
    sd_e = np.array(hist["belief_std_E"])    # std-dev of beliefs about E-type agents

    ax.plot(rounds, mb_s, color=C_BLUE, lw=1.8, label="Mean P(S) about S agents")
    ax.fill_between(
        rounds,
        np.clip(mb_s - sd_s, 0.0, 1.0),   # clip to valid probability range
        np.clip(mb_s + sd_s, 0.0, 1.0),
        alpha=0.15, color=C_BLUE, label="±1 std (S beliefs)",
    )

    ax.plot(rounds, mb_e, color=C_RED, lw=1.8, label="Mean P(S) about E agents")
    ax.fill_between(
        rounds,
        np.clip(mb_e - sd_e, 0.0, 1.0),
        np.clip(mb_e + sd_e, 0.0, 1.0),
        alpha=0.15, color=C_RED, label="±1 std (E beliefs)",
    )

    # Indifference line: agents with belief exactly 0.5 are on the fence
    ax.axhline(0.5, color="#999", ls=":", lw=0.9, label="0.5 — indifference")
    ax.legend(fontsize=6, framealpha=0.7)
    style(ax, "B · Belief Dynamics  (bands = ±1 std)",
          "Mean posterior P(type = S)", ylim=(-0.03, 1.03))

    # ── Panel C: Trust trap & conflict ────────────────────────────────────
    # trust_trap_rate = fraction of S-S pairs where BOTH are below threshold
    #                   (Kydd's core pathology: mutual defection despite shared
    #                    cooperative preferences)
    # conflict_rate   = fraction of ALL dyads ending in DD (mutual defection)
    # se_exploit_rate = fraction of S-E dyads where the S agent cooperated
    #                   (and was therefore exploited by the E agent)
    ax = fig.add_subplot(gs[1, 0])
    ax.fill_between(rounds, hist["trust_trap_rate"], alpha=0.15, color=C_PURPLE)  # shaded area under trust trap line
    ax.plot(rounds, hist["trust_trap_rate"], color=C_PURPLE, lw=1.8, label="Trust trap (S–S mutual D)")
    ax.plot(rounds, hist["conflict_rate"],   color=C_RED,    lw=1.8, ls="--", label="Overall conflict rate")
    ax.plot(rounds, hist["se_exploit_rate"], color=C_AMBER,  lw=1.8, ls=":", label="Exploitation (S by E)")
    ax.legend(fontsize=7, framealpha=0.7)
    style(ax, "C · Trust Trap & Conflict", "Rate", ylim=(-0.03, 1.03))

    # ── Panel D: Cumulative payoffs by type ───────────────────────────────
    # Shows the diverging welfare trajectories of S and E agents over time.
    # Expansionists accumulate positive payoffs by exploiting cooperators.
    # Security seekers accumulate negative payoffs from exploitation and conflict.
    # The reference line at 0 is the mutual-cooperation payoff (CC = 0).
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(rounds, hist["mean_payoff_S"], color=C_BLUE, lw=1.8, label="Security Seekers")
    ax.plot(rounds, hist["mean_payoff_E"], color=C_RED,  lw=1.8, label="Expansionists")
    ax.axhline(0, color="#bbb", ls=":", lw=0.8)   # CC = 0 reference
    ax.legend(fontsize=7, framealpha=0.7)
    style(ax, "D · Mean Cumulative Payoff by Type", "Cumulative payoff")

    # Render the completed figure into the Solara component
    solara.FigureMatplotlib(fig)
    plt.close(fig)   # release memory — critical in long-running Solara sessions


# ═══════════════════════════════════════════════════════════════════════ #
#  Root page                                                              #
#  This is the top-level Solara component that Solara renders at /.      #
# ═══════════════════════════════════════════════════════════════════════ #

@solara.component
def Page() -> None:
    """
    Root component: renders the page title/description and the two-column layout.
    Solara discovers this component automatically when running `solara run app.py`.
    """
    solara.Markdown(
        "# Kydd's Security Dilemma — ABM Simulator\n"
        "Agents are either **Security Seekers** (cooperate when trust is sufficient) "
        "or **Expansionists** (always defect). "
        "Adjust **Greedy Agents** to explore how the share of defectors "
        "drives the trust trap and cooperation collapse.  "
        "Use **Belief Contagion α** to enable gossip: paired agents share "
        "beliefs about common contacts, creating information cascades that "
        "propagate trust shocks across the population."
    )

    # Two-column layout: narrow sidebar on left, charts fill the rest
    with solara.Row(style="align-items: flex-start; gap: 24px;"):
        with solara.Column(style="min-width: 360px; max-width: 400px;"):
            ParameterPanel()   # sliders, run button, summary table
        with solara.Column(style="flex: 1; min-width: 0;"):
            ChartsPanel()      # four time-series plots
