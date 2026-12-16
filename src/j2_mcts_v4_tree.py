"""V4-A search math. Only the parent owns tree state and reservations."""

from collections import Counter
from dataclasses import dataclass, field
from math import exp, isfinite, sqrt
from typing import Protocol

from src.j2_mcts import ACTION_ORDER, DT, MACRO_STEPS

DEFAULT_SPEED_TIME_SCALE = 100.
DEFAULT_FAIL_DECAY_SCALE = 20.


def check_c(c):
    if type(c) not in (int, float) or not isfinite(c) or c < 0:
        raise ValueError("c must be finite and non-negative")


def check_scales(speed_time_scale, fail_decay_scale):
    for name, seconds in (("speed_time_scale", speed_time_scale), ("fail_decay_scale", fail_decay_scale)):
        if name == "fail_decay_scale" and seconds is None:
            continue
        if type(seconds) not in (int, float) or not isfinite(seconds) or seconds <= 0:
            raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class Value:
    success: float
    failure: float

    def __post_init__(self):
        if not (0 <= self.success <= 1 and 0 <= self.failure <= 1):
            raise ValueError("Invalid S/F prediction")

    def earlier(self, seconds, speed_time_scale=DEFAULT_SPEED_TIME_SCALE,
                fail_decay_scale=DEFAULT_FAIL_DECAY_SCALE):
        if seconds < 0 or not isfinite(seconds):
            raise ValueError("Invalid elapsed simulation time")
        return Value(self.success * exp(-seconds / speed_time_scale),
                     self.failure if fail_decay_scale is None else self.failure * exp(-seconds / fail_decay_scale))

    def score(self, c):
        return self.success - c * self.failure


@dataclass(frozen=True)
class Outcome:
    """Only adjudicated task endings enter the tree. Interruptions have no Outcome."""
    reason: str
    arrived: bool
    hard: bool

    def __post_init__(self):
        if (not self.reason or type(self.arrived) is not bool or type(self.hard) is not bool
                or (self.arrived and self.hard)):
            raise ValueError("Invalid task outcome")

    @property
    def value(self):
        return Value(1., 0.) if self.arrived else Value(0., 1.)


class DrivingContract(Protocol):
    """Supplied explicitly by the experiment. No implicit observation or outcome defaults."""
    version: str
    obs_dim: int

    def observe(self, env, legal: tuple[bool, ...]) -> tuple[float, ...]:
        ...

    def outcome(self, env, terminal: dict | None) -> Outcome | None:
        """Check the initial root and every macro boundary. None means keep driving."""
        ...


MAX_DEPTH = 12  # Default for existing V4-A configurations.
EVALUATION_MICROSTEPS = 1200


@dataclass(frozen=True, kw_only=True)
class SearchOptions:
    """Also accepted without a search budget during expert replay."""
    speed_time_scale: float = DEFAULT_SPEED_TIME_SCALE
    fail_decay_scale: float | None = DEFAULT_FAIL_DECAY_SCALE
    reuse_visit_decay: float = .3

    def __post_init__(self):
        check_scales(self.speed_time_scale, self.fail_decay_scale)
        if type(self.reuse_visit_decay) not in (int, float) or not 0 < self.reuse_visit_decay <= 1:
            raise ValueError("reuse_visit_decay must be in (0, 1]")


@dataclass(frozen=True)
class SearchConfig(SearchOptions):
    workers: int
    searches: int
    microsteps: int
    c: float
    exploration: float
    virtual_loss: float
    batch_size: int
    wait_ms: float
    max_depth: int = MAX_DEPTH
    lc_rollout_macros: int = 0

    def __post_init__(self):
        super().__post_init__()
        check_c(self.c)
        if type(self.max_depth) is not int or self.max_depth < 1:
            raise ValueError("max_depth must be a positive integer")
        if type(self.lc_rollout_macros) is not int or self.lc_rollout_macros < 0:
            raise ValueError("lc_rollout_macros must be a non-negative integer")
        if any(type(x) is not int for x in (self.workers, self.searches, self.microsteps, self.batch_size)):
            raise ValueError("Search counts must be integers")
        if self.workers not in (8, 10, 12, 16, 32):
            raise ValueError("Expected 8/10/12/16/32 workers")
        if min(self.searches, self.batch_size) < 1 or self.microsteps < MACRO_STEPS:
            raise ValueError("Invalid search or inference budget")
        if self.lc_rollout_macros and self.microsteps > EVALUATION_MICROSTEPS:
            raise ValueError(f"Lane-change rollout budget cannot exceed {EVALUATION_MICROSTEPS} microsteps")
        for x in (self.exploration, self.virtual_loss, self.wait_ms):
            if not isfinite(x) or x < 0:
                raise ValueError("Search parameters must be finite and non-negative")


@dataclass
class Edge:
    prior: float
    n: int = 0
    w: float = 0.
    pending: int = 0
    child: "Node | None" = None
    terminal: Outcome | None = None
    sum_s: float = 0.
    sum_f: float = 0.

    @property
    def dead_end(self):
        if self.pending:
            return False
        return self.terminal.hard if self.terminal else bool(self.child and self.child.dead_end)

    @property
    def q(self):
        return self.w / self.n if self.n else 0.


@dataclass
class Node:
    fingerprint: str
    edges: dict[int, Edge]
    dead_end: bool = False

    @classmethod
    def expand(cls, fingerprint, legal, priors):
        if len(priors) != len(ACTION_ORDER) or len(legal) != len(priors):
            raise ValueError("Expected one mask and prior per action")
        if any(p < 0 or not isfinite(p) or (not allowed and p)
               for p, allowed in zip(priors, legal)) or abs(sum(priors) - 1.) > 1e-5:
            raise ValueError("Invalid masked policy")
        return cls(fingerprint, {i: Edge(p) for i, p in enumerate(priors) if legal[i]})

    def matches(self, fingerprint, legal):
        return (self.fingerprint == fingerprint and
                self.edges.keys() == {i for i, allowed in enumerate(legal) if allowed})

    def decay_visits(self, factor):
        """Discount a settled subtree once, bottom up. Return total outgoing visits."""
        total = 0
        for edge in self.edges.values():
            if edge.pending:
                raise RuntimeError("Cannot reuse a tree with pending visits")
            if not edge.n:
                continue
            # Some visits stopped at the child for leaf evaluation. Descents
            # are a lower bound, especially after rounding many siblings to 1.
            descents = edge.child.decay_visits(factor) if edge.child else 0
            n = max(1, round(edge.n * factor), descents)
            if n != edge.n:
                ratio = n / edge.n
                edge.sum_s *= ratio
                edge.sum_f *= ratio
                edge.w *= ratio
                edge.n = n
            total += n
        return total


@dataclass(frozen=True)
class RootNoise:
    epsilon: float = .15
    alpha: float = .3

    def __post_init__(self):
        if not 0 < self.epsilon <= 1 or not isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("Expected 0 < epsilon <= 1 and positive finite Dirichlet alpha")

    def mix(self, root, rng):
        """Draw once for this decision. Preserve the network priors in the reusable tree."""
        draw = rng.dirichlet([self.alpha] * len(root.edges))
        return {i: (1. - self.epsilon) * edge.prior + self.epsilon * float(p)
                for (i, edge), p in zip(root.edges.items(), draw)}


@dataclass
class Ticket:
    actions: tuple[int, ...]
    path: tuple[Edge, ...]
    lc_rollout_macros: int = 0

    @property
    def cost(self):
        return (len(self.path) + self.lc_rollout_macros) * MACRO_STEPS


@dataclass
class Search:
    root: Node
    config: SearchConfig
    root_priors: dict[int, float] | None = None
    pending: dict[int, Ticket] = field(default_factory=dict)
    depths: Counter = field(default_factory=Counter)
    action_depths: dict[int, Counter] = field(default_factory=dict)
    lc_rollout_steps: Counter = field(default_factory=Counter)
    spent: int = 0
    completed: int = 0
    reserved: int = 0
    dead_end_nodes: int = 0
    dead_end_max_propagation_depth: int = 0

    def release(self, key):
        ticket = self.pending.pop(key)
        self.reserved -= ticket.cost
        for edge in ticket.path:
            edge.pending -= 1
        return ticket

    def cancel_all(self):
        for key in list(self.pending):
            self.release(key)

    def complete(self, key, steps, *, outcome=None, child=None, value=None, rollout_steps=0):
        """Back up actual edge durations, including a shortened final macro."""
        ticket = self.release(key)
        if not 1 <= len(steps) <= len(ticket.path) or any(s != MACRO_STEPS for s in steps[:-1]):
            raise ValueError("Invalid simulated prefix")
        if not 0 <= steps[-1] <= MACRO_STEPS:
            raise ValueError("Invalid last macro duration")
        if (type(rollout_steps) is not int or not 0 <= rollout_steps <= ticket.lc_rollout_macros * MACRO_STEPS
                or (outcome is not None and rollout_steps)):
            raise ValueError("Invalid rollout duration for reserved path")
        path = ticket.path[:len(steps)]
        last = path[-1]
        if outcome is not None:
            value = outcome.value
            if last.child is not None or last.terminal not in (None, outcome):
                raise RuntimeError("Terminal disagrees with prior branch")
            last.terminal = outcome
        else:
            if len(steps) != len(ticket.path) or steps[-1] != MACRO_STEPS or not child or not value:
                raise ValueError("Incomplete leaf")
            if last.terminal or (last.child and last.child.fingerprint != child.fingerprint):
                raise RuntimeError("Replayed leaf disagrees with tree")
            last.child = last.child or child
            # The suffix estimates this leaf. It is neither a tree edge nor a proof.
            if rollout_steps:
                self.lc_rollout_steps[rollout_steps] += 1
                value = value.earlier(rollout_steps * DT, self.config.speed_time_scale, self.config.fail_decay_scale)
        for edge, count in reversed(list(zip(path, steps))):
            value = value.earlier(count * DT, self.config.speed_time_scale, self.config.fail_decay_scale)
            edge.n += 1
            edge.sum_s += value.success
            edge.sum_f += value.failure
            edge.w += value.score(self.config.c)
        # Proofs are independent of Q. Release this ticket before checking
        # siblings so that outstanding simulations cannot close a node.
        if last.dead_end:
            parents = [self.root, *(edge.child for edge in path[:-1])]
            for depth, parent in enumerate(reversed(parents), 1):
                if parent.dead_end or not all(e.dead_end for e in parent.edges.values()):
                    break
                parent.dead_end = True
                self.dead_end_nodes += 1
                self.dead_end_max_propagation_depth = max(self.dead_end_max_propagation_depth, depth)
        self.spent += sum(steps) + rollout_steps
        self.completed += 1
        self.depths[len(steps)] += 1
        self.action_depths.setdefault(ticket.actions[0], Counter())[len(steps)] += 1

    def reserve(self, key):
        if key in self.pending:
            raise ValueError("Duplicate search key")
        cfg = self.config
        available = (cfg.microsteps - self.spent - self.reserved) // MACRO_STEPS
        if self.root.dead_end or available < 1 or self.completed + len(self.pending) >= cfg.searches:
            return None
        ticket = self._select(self.root, available)
        if ticket is not None:
            self.pending[key] = ticket
            self.reserved += ticket.cost
            for edge in ticket.path:
                edge.pending += 1
        return ticket

    def _select(self, node, remaining, depth=0):
        cfg = self.config
        scale = cfg.exploration * sqrt(max(1, sum(e.n + e.pending for e in node.edges.values())))

        def score(i):
            edge = node.edges[i]
            total = edge.n + edge.pending
            q = (edge.w - cfg.virtual_loss * edge.pending) / total if total else 0.
            prior = self.root_priors[i] if depth == 0 and self.root_priors is not None else edge.prior
            return q + scale * prior / (1 + total)

        if depth == 0:
            # Dispatch missing first visits before PUCT. In-flight visits can
            # overlap with descent through already expanded root actions.
            missing = (i for i, edge in node.edges.items()
                       if not edge.n and not edge.pending and not edge.dead_end)
            first = max(missing, key=score, default=None)
            if first is not None:
                extra = min(cfg.lc_rollout_macros, remaining - 1) if ACTION_ORDER[first][1] else 0
                return Ticket((first,), (node.edges[first],), extra)

        for i in sorted(node.edges, key=score, reverse=True):
            edge = node.edges[i]
            if edge.dead_end:
                continue
            if edge.child is None or depth + 1 == self.config.max_depth:
                if edge.pending:
                    continue
                return Ticket((i,), (edge,))
            if remaining > 1:
                suffix = self._select(edge.child, remaining - 1, depth + 1)
                if suffix:
                    return Ticket((i, *suffix.actions), (edge, *suffix.path))
        return None

    def decision(self):
        edges = self.root.edges
        valid = {i: e for i, e in edges.items() if e.n and not e.dead_end}
        total = sum(e.n for e in valid.values())
        visits = [valid[i].n if i in valid else 0 for i in range(len(ACTION_ORDER))]
        selected = max(valid, key=lambda i: (valid[i].n, valid[i].q, -i), default=None)
        return dict(action=selected, pi=[n / total for n in visits] if total else None,
                    lc_rollout_steps=dict(self.lc_rollout_steps),
                    visits=visits, completed=self.completed, microsteps=self.spent,
                    dead_end=self.root.dead_end, dead_end_nodes=self.dead_end_nodes,
                    dead_end_max_propagation_depth=self.dead_end_max_propagation_depth,
                    dead_end_root_actions=sum(e.dead_end for e in edges.values()),
                    dead_end_removed_visits=sum(e.n for e in edges.values() if e.dead_end),
                    dead_end_early_stop=(self.root.dead_end and self.completed < self.config.searches
                                         and self.spent + MACRO_STEPS <= self.config.microsteps),
                    depths=dict(self.depths), selected_depths=dict(self.action_depths.get(selected, {})),
                    coverage=sum(e.n > 0 for e in edges.values()) / max(1, len(edges)),
                    root_stats={i: dict(n=e.n, q=e.q, prior=e.prior,
                                        search_prior=self.root_priors[i] if self.root_priors is not None else e.prior,
                                        rejected=e.dead_end)
                                for i, e in edges.items()})
