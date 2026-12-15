"""Decision-local V4-B scoring and root scheduling. No simulator or model imports."""

from math import ceil, exp, log, log2

from src.j2_mcts import MACRO_STEPS


def mixed_value(root, c):
    """Appendix D, excluding proven failures from the conditional policy."""
    seen = [e for e in root.edges.values() if e.n and not e.dead_end]
    mass = sum(e.prior for e in seen)
    estimate = root.value.score(c)
    if not mass:
        return estimate
    n = sum(e.n for e in seen)
    return (estimate + n * sum(e.prior * e.q for e in seen) / mass) / (1 + n)


def scores(search):
    cfg = search.config
    live = {i: e for i, e in search.root.edges.items() if not e.dead_end}
    scale = (cfg.c_visit + max((e.n for e in live.values()), default=0)) * cfg.c_scale
    mix = mixed_value(search.root, cfg.c) if cfg.q_shrinkage or cfg.policy_target == "completed_q" else None
    ranking, targets = {}, {}
    for i, e in live.items():
        prior = log(max(e.prior, 1e-30))
        if e.n:
            q = e.q
            if cfg.q_shrinkage:
                q = (e.w + cfg.q_shrinkage * mix) / (e.n + cfg.q_shrinkage)
            ranking[i] = prior + search.gumbel.get(i, 0.) + scale * q
        if cfg.policy_target == "completed_q":
            # Distil raw search values, never the exploration draw or decision-only shrinkage.
            targets[i] = prior + scale * (e.q if e.n else mix)
    return ranking, targets, mix


def improved_policy(targets, size):
    peak = max(targets.values())
    weights = {i: exp(x - peak) for i, x in targets.items()}
    total = sum(weights.values())
    return [weights.get(i, 0.) / total for i in range(size)]


class Halving:
    """Keep elimination separate from proofs. Barriers include outstanding inference."""

    def __init__(self, search):
        self.active = [i for i, e in search.root.edges.items() if not e.dead_end]
        self.history = []
        self.covering = any(search.first_rollout(i) for i in self.active)
        self.prefix = {}
        self._begin(search)

    def _begin(self, search):
        cfg = search.config
        self.start = {i: search.root.edges[i].n for i in self.active}
        self.verify = bool(cfg.verify_fraction and len(self.active) <= 2)
        self.final = len(self.active) <= 2
        self.step_limit = cfg.microsteps
        self.count_limit = cfg.searches
        if not self.final:
            phases = ceil(log2(len(self.active))) - int(bool(cfg.verify_fraction))
            for name, used, budget in (("step_limit", search.spent, cfg.microsteps),
                                       ("count_limit", search.completed, cfg.searches)):
                screening = int(budget * (1 - cfg.verify_fraction))
                setattr(self, name, used + max(0, screening - used) // phases)
        self.history.append(dict(actions=self.active.copy(), verify=self.verify,
                                 start_steps=search.spent, start_count=search.completed,
                                 step_limit=self.step_limit, count_limit=self.count_limit))

    def candidates(self, valid):
        # An eliminated action can still be feasible if all finalists later fail.
        return [i for i in self.active if i in valid] or list(valid)

    def select(self, search):
        edges = search.root.edges
        cfg = search.config
        while True:
            live = [i for i in self.active if not edges[i].dead_end]
            if not live:
                if search.pending:
                    return None
                self.active = [i for i, e in edges.items() if not e.dead_end]
                if not self.active:
                    return None
                self._begin(search)
                continue
            # Only the first sweep of each phase can borrow from later screening.
            # Inherited straight edges can require more than one macro each.
            first = (self.covering and not self.final
                     and any(not edges[i].pending and edges[i].n == self.start[i] for i in live))
            ceiling = int(cfg.microsteps * (1 - cfg.verify_fraction)) if first else self.step_limit
            left = (ceiling - search.spent - search.reserved) // MACRO_STEPS
            if left > 0 and search.completed + len(search.pending) < self.count_limit:
                def order(i):
                    e = edges[i]
                    prior = log(max(e.prior, 1e-30)) + search.gumbel.get(i, 0.)
                    return (e.n - self.start[i] + e.pending, -prior, i)

                ordered = sorted(live, key=order)
                for i in ordered:
                    # During verification advance one principal path per finalist,
                    # waiting for its leaf before choosing the next continuation.
                    if self.verify and edges[i].pending:
                        continue
                    if search.pending and order(i)[0] > order(ordered[0])[0]:
                        break
                    prefix = self.prefix.get(i, ()) if self.verify else ()
                    room = left
                    if first:
                        # An unusually deep inherited line cannot starve low-prior LC actions.
                        protected = sum(1 + n for j in live if j != i and (n := search.first_rollout(j)))
                        room = max(1, left - protected)
                    ticket = search._descend(i, edges[i], room, 0, prefix)
                    if ticket is not None:
                        if first:
                            self.step_limit = max(self.step_limit, search.spent + search.reserved + ticket.cost)
                            self.history[-1]["step_limit"] = self.step_limit
                        return ticket
            if search.pending or self.final:
                return None
            ranked, _, _ = scores(search)
            if any(i not in ranked or edges[i].n == self.start[i] for i in live):
                if (self.covering and cfg.verify_fraction and all(i in ranked for i in live)
                        and search.completed > 0 and len(self.history) > 1):
                    # All survivors already have a comparison. Never spend the
                    # verification reserve on an extra screening sweep.
                    self.history[-1]["partial_rescreen"] = True
                    live.sort(key=lambda i: (-ranked[i], -edges[i].n, i))
                    self.active = live[:2]
                    self._begin(search)
                    continue
                # A small phase budget cannot justify eliminating unseen actions.
                # Spend the remaining budget evenly and decide from completed visits.
                self.final = True
                self.step_limit, self.count_limit = cfg.microsteps, cfg.searches
                self.history[-1]["incomplete"] = True
                continue
            live.sort(key=lambda i: (-ranked[i], -edges[i].n, i))
            self.active = live[:max(2, (len(live) + 1) // 2)]
            self._begin(search)
