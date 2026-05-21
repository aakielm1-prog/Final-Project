"""
agents.py — Kydd Security Dilemma ABM  (Mesa 3.x)
===================================================
Defines KyddAgent, a subclass of mesa.Agent.

Each agent represents a unitary state actor in the international system.
Agents are one of two types:
    S (Security Seeker)  — prefers cooperation but will defect if trust is too low
    E (Expansionist)     — always defects; gains from exploiting cooperators

Mesa 3.x changes from the standalone version
---------------------------------------------
- Inherits mesa.Agent instead of being a plain Python class.
- No agent_id argument: Mesa auto-assigns self.unique_id when the agent
  is created inside a model (super().__init__(model) handles registration).
- self.id is replaced everywhere by self.unique_id.
- step() is defined but left empty: this model's interaction logic lives
  entirely in KyddModel.step(), which handles dyadic pairing.  Mesa calls
  agent.step() during shuffle_do / do calls; we never invoke those here,
  but the method must exist for Mesa compatibility.
"""

from __future__ import annotations

import mesa
import numpy as np
from typing import Dict, Literal, Set


class KyddAgent(mesa.Agent):
    """
    Single agent in Kydd's Security Dilemma ABM.

    Parameters (drawn at initialization and fixed for the entire simulation)
    -----------------------------------------------
    g   : value of gaining at the opponent's expense (higher → more tempted to defect)
    l   : loss if opponent gains at this agent's expense (higher → more to fear)
    pi  : win probability if both defect (baseline military capability, ~0.5)
    phi : first-mover advantage (higher → striking first confers more benefit)
    c   : cost of conflict (higher → mutual defection is more painful)

    Type
    ----
    'S'  Security Seeker  — g_i ≤ g_i*, faces a genuine dilemma
    'E'  Expansionist     — g_i > g_i*, defection is always dominant

    Beliefs & thresholds
    --------------------
    beliefs[j]       : current posterior P(type_j = S | history), keyed by unique_id
                       starts as a random draw from U(0,1); updated each round
    thresholds[j]    : trust threshold m_ij; cooperate iff beliefs[j] >= m_ij
                       derived analytically from payoff parameters; fixed forever
    direct_contacts  : set of unique_ids this agent has directly interacted with;
                       only these are eligible for belief contagion gossip
    """

    def __init__(
        self,
        model: mesa.Model,
        g: float,
        l: float,
        pi: float,
        phi: float,
        c: float,
        agent_type: Literal["S", "E"],
    ) -> None:
        # Mesa 3.x: super().__init__(model) auto-assigns self.unique_id
        # and registers this agent in model.agents — no manual tracking needed
        super().__init__(model)

        # Fixed payoff parameters — drawn once at initialization, never changed
        self.g: float = g
        self.l: float = l
        self.pi: float = pi
        self.phi: float = phi
        self.c: float = c
        self.agent_type: str = agent_type   # 'S' = security seeker, 'E' = expansionist

        # Belief and threshold dictionaries, keyed by partner unique_id.
        # Populated in KyddModel._initialize_agents() before the first round.
        self.beliefs: Dict[int, float] = {}
        self.thresholds: Dict[int, float] = {}

        # Tracks which agents this agent has been directly paired with.
        # Starts empty — no prior interactions before round 1.
        # Grows by one entry per round this agent is paired and plays.
        self.direct_contacts: Set[int] = set()

        # Cumulative payoff across all rounds — used for Panel D in the UI
        self.cumulative_payoff: float = 0.0

    # ------------------------------------------------------------------ #
    # Mesa interface                                                        #
    # ------------------------------------------------------------------ #

    def step(self) -> None:
        """
        Required by Mesa but intentionally empty.
        All interaction logic is in KyddModel.step(), which pairs agents
        into dyads and resolves actions, payoffs, and belief updates there.
        Individual agent activation is not used in this model.
        """
        pass

    # ------------------------------------------------------------------ #
    # Payoff matrix                                                        #
    # ------------------------------------------------------------------ #

    def payoff_matrix(self, j_phi: float) -> tuple[float, float, float, float]:
        """
        Return (CC, CD, DC, DD) payoffs for this agent when facing an
        opponent whose first-mover advantage is j_phi.

        The four outcomes of the simultaneous-choice game:
            CC = mutual cooperation — normalized to 0 (the reference payoff)
            CD = this agent cooperates, opponent defects (worst case — exploited)
            DC = this agent defects, opponent cooperates (best case — exploits)
            DD = mutual defection (costly conflict for both sides)

        First-mover advantage φ enters asymmetrically:
            - j's φ worsens i's CD payoff (j can exploit the first-move gap)
            - i's own φ improves i's DC payoff (i gains from striking first)
        """
        CC = 0.0

        # CD: i cooperates, j defects.
        # i loses the φ_j advantage j gains from moving first, and bears
        # both the exploitation loss and the conflict cost.
        CD = (self.pi - j_phi) * self.g - (1.0 - self.pi + j_phi) * self.l - self.c

        # DC: i defects, j cooperates.
        # i benefits from its own first-mover advantage φ_i.
        DC = (self.pi + self.phi) * self.g - (1.0 - self.pi - self.phi) * self.l - self.c

        # DD: mutual defection — no first-mover advantage, just base conflict
        DD = self.pi * self.g - (1.0 - self.pi) * self.l - self.c

        return CC, CD, DC, DD

    # ------------------------------------------------------------------ #
    # Trust threshold                                                      #
    # ------------------------------------------------------------------ #

    def compute_threshold(self, j_phi: float) -> float:
        """
        Compute the trust threshold m_ij — the minimum belief that j is
        a security seeker required for i to prefer cooperating with j.

        Derived from the indifference condition EU_i(C) = EU_i(D):

            m_ij = (CD_i − DD_i) / (DC_i + CD_i − DD_i)

        Interpretation:
            m_ij close to 0 → i cooperates even with very low trust
            m_ij close to 1 → i needs near-certainty that j is cooperative
            m_ij = 1        → i never cooperates (expansionist boundary)

        This threshold is computed once at initialization and never updated —
        it reflects fixed payoff parameters, not beliefs.
        """
        _, CD, DC, DD = self.payoff_matrix(j_phi)
        denom = DC + CD - DD

        # Guard against division by zero (occurs at the expansionist boundary
        # where DC = 0, making cooperation never rational regardless of belief)
        if abs(denom) < 1e-12:
            return 1.0

        # Clip to [0, 1] — values outside this range are theoretically
        # impossible for valid security seekers but guard against floating-point drift
        return float(np.clip((CD - DD) / denom, 0.0, 1.0))

    # ------------------------------------------------------------------ #
    # Decision rule                                                        #
    # ------------------------------------------------------------------ #

    def decide(self, j_uid: int) -> str:
        """
        Return 'C' (cooperate) or 'D' (defect) toward agent j_uid.

        Expansionists always defect — defection is a dominant strategy for them
        regardless of beliefs, by construction (g > g*).

        Security seekers apply the threshold rule:
            cooperate iff beliefs[j] >= thresholds[j]
        If no belief or threshold exists for j (shouldn't happen after
        initialization), defaults to distrusting (b=0.5, m=1.0 → defect).
        """
        # Expansionists have no decision to make — always defect
        if self.agent_type == "E":
            return "D"

        # Retrieve current posterior belief and trust threshold for this partner
        b = self.beliefs.get(j_uid, 0.5)   # default 0.5 = maximum uncertainty
        m = self.thresholds.get(j_uid, 1.0) # default 1.0 = never cooperate (safe fallback)

        return "C" if b >= m else "D"

    # ------------------------------------------------------------------ #
    # Bayesian belief update                                               #
    # ------------------------------------------------------------------ #

    def update_belief(
        self,
        j_uid: int,
        observed_action: str,
        delta_t: float,
        epsilon_bar: float = 0.25,
    ) -> None:
        """
        Update posterior b_ij after directly observing j's action this round.
        Also registers j in direct_contacts for future contagion eligibility.

        Likelihood model:
            P(C | S) = delta_t      — security seekers cooperate at the population rate
            P(C | E) = 0            — expansionists never cooperate
            P(D | S) = 1 − delta_t  — security seekers sometimes defect
            P(D | E) = 1            — expansionists always defect

        Cooperation is a conclusive signal: only S-types cooperate, so
        observing cooperation drives the posterior to 1.0 immediately.

        Defection is ambiguous: both types defect, but at different rates.
        The Bayesian update uses delta_t — the current population-level
        S-cooperation rate — as the likelihood of defection given S-type.
        When delta_t is low (many S-agents defecting from fear), defection
        becomes less diagnostic and beliefs update more slowly.

        Parameters
        ----------
        j_uid           : unique_id of the observed agent
        observed_action : 'C' or 'D'
        delta_t         : fraction of S-type agents who cooperated this round
        epsilon_bar     : retained for API compatibility; not used in update logic
        """
        # Record this as a direct interaction — j is now gossip-eligible
        self.direct_contacts.add(j_uid)

        b = self.beliefs.get(j_uid, 0.5)  # current prior for this update

        if observed_action == "C":
            # Conclusive signal: P(C | E) = 0, so observing cooperation
            # proves j cannot be an expansionist → posterior jumps to 1
            self.beliefs[j_uid] = 1.0
        else:
            # Ambiguous signal: apply Bayes' rule
            p_d_s = 1.0 - delta_t  # likelihood of defecting given security seeker
            p_d_e = 1.0            # likelihood of defecting given expansionist (always 1)

            # Normalizing constant: P(D) = P(D|S)·P(S) + P(D|E)·P(E)
            denom = p_d_s * b + p_d_e * (1.0 - b)

            # Guard against degenerate case where belief is already 0
            self.beliefs[j_uid] = (p_d_s * b) / denom if denom >= 1e-12 else 0.0

    # ------------------------------------------------------------------ #
    # Belief contagion                                                     #
    # ------------------------------------------------------------------ #

    def share_beliefs(self, other: "KyddAgent", alpha: float) -> None:
        """
        Bilateral belief contagion with a dyad partner after interacting.

        After the direct Bayesian update (which covers only j's belief about i
        and i's belief about j), both agents partially pool their beliefs about
        every third party k they have both previously met directly.

        The update rule for each common contact k:
            b_i[k] ← (1−α)·b_i[k] + α·b_j[k]
            b_j[k] ← (1−α)·b_j[k] + α·b_i[k]

        This models gossip or reputation transmission: if i has learned k is
        untrustworthy, meeting j gives j a partial update on k even without
        j having directly observed k.  The cascade path is:
            k defects against i  →  i.beliefs[k] drops
            i meets j            →  j.beliefs[k] partially drops
            j meets m            →  m.beliefs[k] partially drops  …

        Parameters
        ----------
        other : the partner in this round's dyad (the gossip interlocutor)
        alpha : contagion strength ∈ [0, 1]
                0.0 → no gossip; original bilateral-only model
                0.3 → moderate social learning (beliefs shift 30% toward partner's)
                1.0 → complete belief swap (agents fully adopt each other's views)
        """
        # Skip entirely if contagion is disabled — avoids unnecessary computation
        if alpha <= 0.0:
            return

        # Find agents both have directly met, excluding each other.
        # Only direct contacts are gossip-eligible: this prevents trivial
        # homogenization from uninformed priors in early rounds.
        common: Set[int] = (
            (self.direct_contacts & other.direct_contacts)
            - {self.unique_id, other.unique_id}
        )

        # Nothing to share if no mutual acquaintances yet
        if not common:
            return

        # Snapshot beliefs BEFORE writing any updates.
        # Without this, the first agent's updated belief would contaminate
        # the second agent's update within the same call.
        old_self  = {k: self.beliefs[k]  for k in common if k in self.beliefs}
        old_other = {k: other.beliefs[k] for k in common if k in other.beliefs}

        for k in common:
            b_i = old_self.get(k)
            b_j = old_other.get(k)

            # Only update if both agents have a belief about k.
            # If one hasn't logged k yet (shouldn't happen after initialization
            # but defensive check), skip rather than injecting unknown data.
            if b_i is not None and b_j is not None:
                self.beliefs[k]  = (1.0 - alpha) * b_i + alpha * b_j
                other.beliefs[k] = (1.0 - alpha) * b_j + alpha * b_i

    # ------------------------------------------------------------------ #
    # Repr                                                                 #
    # ------------------------------------------------------------------ #

    def __repr__(self) -> str:
        return (
            f"KyddAgent(uid={self.unique_id}, type={self.agent_type}, "
            f"g={self.g:.3f}, l={self.l:.3f}, π={self.pi:.3f}, "
            f"φ={self.phi:.3f}, c={self.c:.3f}, "
            f"contacts={len(self.direct_contacts)})"
        )
