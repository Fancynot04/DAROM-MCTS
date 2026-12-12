from dataclasses import replace
from random import Random
from types import SimpleNamespace

import pytest

from src.envs.control import parse_action
from src import j2_mcts as mcts
from src.j2_mcts import FALLBACK, Node, SearchConfig, advance_macro, safety_root, select_root
from src.j2_mcts_safety import BrakingMotion, FEASIBLE, INFEASIBLE, INSUFFICIENT, maximum_closure


def test_bounded_cost_ranks_arrival_above_reachable_and_failed_rollouts():
    settings = SearchConfig()
    scores = [
        settings.score(6., "Arrived")[0],
        settings.score(6., None, 200., 0, 100.)[0],
        settings.score(6., None, 200., 2, 30., .25)[0],
        settings.score(6., "Missed Exit")[0],
    ]
    assert scores == pytest.approx([.994, .4463703704, .3676203704, -1.])
    assert all(a > b for a, b in zip(scores, scores[1:]))


@pytest.mark.parametrize(("legal_count", "waves"), ((1, []), (5, [5]), (9, [8]), (15, [8, 7])))
@pytest.mark.parametrize("ttc_exposure", (False, True))
def test_frozen_v3b_parallel_first_visits_keep_order_and_uct_values(monkeypatch, legal_count, waves, ttc_exposure):
    legal = mcts.ACTION_ORDER[:legal_count]
    env = SimpleNamespace(active_steps={mcts.EGO: 0}, has_pre_action_missed_exit=lambda: False)
    monkeypatch.setattr(mcts, "legal_actions", lambda *_: legal)
    monkeypatch.setattr(mcts, "root_state", lambda _: "root")
    monkeypatch.setattr(mcts, "probe_backup", lambda *args: evidence(FEASIBLE, args[2]))

    def simulate(_collector, root, _legal, cfg, _rng, _times, counts, _partition, *, first=None):
        if first is None:
            action, expanded = mcts.select_action(root, legal, cfg)
        else:
            assert first not in root.children
            action, expanded = first, True
        actions = [action] if expanded else [action, legal[-1]]
        counts["future_calls"] += 1
        return dict(tree_actions=actions, value=float(legal.index(action)), outcome="Horizon",
                    first_macro_terminal=None), {}

    monkeypatch.setattr(mcts, "simulate_iteration", simulate)

    class InlineFork:
        def __init__(self):
            self.live = SimpleNamespace(env=env)
            self.waves = []

        def run(self, evaluate, _deadline):
            return evaluate(self.live)

        def run_many(self, evaluations, _deadline):
            self.waves.append(len(evaluations))
            return list(reversed([evaluate(self.live) for evaluate in reversed(evaluations)]))

        def metrics(self):
            return {}

    cfg = replace(SearchConfig.driving_variant("v3-b"), ttc_exposure=ttc_exposure)
    before, serial = mcts.search(env, None, [], cfg, Random(42), fork=InlineFork())
    worker = InlineFork()
    after, parallel = mcts.search(env, None, [], cfg, Random(42), fork=worker, fork_workers=8)
    assert before == after
    assert worker.waves == waves
    assert parallel["root_batch"]["completed_trials"] == sum(waves)
    for key in ("iterations", "first_expansion_order", "simulations", "actions", "depth", "fallback", "error"):
        assert serial[key] == parallel[key]


def test_ttc_exposure_is_opt_in_and_caps_the_rollout_penalty():
    baseline = SearchConfig.driving_variant("v3-b")
    assert not baseline.ttc_exposure
    assert baseline.manifest()["safety_parameters"] is None
    config = replace(baseline, ttc_exposure=True)
    assert config.manifest()["safety_parameters"] == dict(threshold_s=1.5, scale_s=1., max_penalty=.04)
    assert not mcts.supports_fork_config(replace(config, rollout="random"), 8)

    front = mcts.FrontTtc()
    for ttc in (None, 1.5, .75, .75):
        front.observe(ttc)
    assert front.measured_steps == 3
    assert front.below_threshold_steps == 2
    assert front.adjust(.5, "Horizon") == pytest.approx(.496)
    for _ in range(12):
        front.observe(0.)
    assert front.adjust(.5, "Horizon") == pytest.approx(.46)
    assert front.adjust(-1., "Collision") == -1.


def test_root_filters_only_hard_failures_proven_inside_the_first_macro():
    common = (-2., 0.)
    alternate = (1., 0.)
    root = Node(children={common: Node(visits=3, total_value=-2.), alternate: Node(visits=2, total_value=1.)})
    root.children[common].later_failures["Collision"] = 2
    assert select_root(root) == (common, None)
    root.children[common].first_macro_failures["Collision"] = 1
    assert select_root(root) == (alternate, None)
    root.children[alternate].first_macro_failures["Missed Exit"] = 1
    assert select_root(root) == (FALLBACK, "all_visited_rejected")


def test_q_priority_changes_only_the_statistic_order():
    braking, cruising, rejected = FALLBACK, (0., 0.), (2., 0.)
    root = Node(children={cruising: Node(visits=3, total_value=.6), braking: Node(visits=1, total_value=.3),
                          rejected: Node(visits=1, total_value=.9)})
    root.children[rejected].first_macro_failures["Collision"] = 1
    assert select_root(root) == (cruising, None)
    assert select_root(root, "q") == (braking, None)


def evidence(status, backup, *, backup_steps=10, reason=None):
    terminal = None if reason is None else dict(reason=reason, effective_time=1.5)
    return dict(status=status, backup_action=backup, terminal=terminal, first_steps=5,
                backup_steps=backup_steps, min_observed_gap_m=2., min_observed_ttc_s=1.)


def test_root_filters_by_backup_and_audit_preserves_the_operating_decision():
    unlikely, risky, blocked = (-2., 0.), (2., 0.), (0., 5.)
    root = Node(children={risky: Node(visits=6, total_value=3.), FALLBACK: Node(visits=5, total_value=-5.),
                          unlikely: Node(visits=1, total_value=.1), blocked: Node(visits=8, total_value=5.)})
    root.children[FALLBACK].later_failures["Collision"] = 5
    root.children[blocked].first_macro_failures["Collision"] = 1
    root.children[blocked].first_failure = dict(reason="Collision", effective_time=.4)

    def probe(action, backup):
        assert action != blocked
        if action == risky:
            return evidence(INSUFFICIENT, backup, reason="Collision")
        return evidence(FEASIBLE, backup)

    settings = SearchConfig.driving_variant("v3-b")
    action, fallback, rows, calls = safety_root(root, tuple(root.children), settings, probe, audit=True)
    assert (action, fallback, calls) == (FALLBACK, None, 2)
    assert rows[blocked]["status"] == INFEASIBLE
    assert rows[risky]["status"] == INSUFFICIENT
    assert rows[unlikely]["status"] == FEASIBLE
    assert rows[FALLBACK]["status"] == FEASIBLE


def test_risk_minimization_uses_the_tested_path_and_is_explicit():
    cruising = (0., 0.)
    root = Node(children={cruising: Node(visits=10, total_value=5.), FALLBACK: Node(visits=1, total_value=-1.)})

    def probe(action, backup):
        return evidence(INSUFFICIENT, backup, backup_steps=20 if action == FALLBACK else 7, reason="Collision")

    action, fallback, rows, _ = safety_root(root, tuple(root.children), SearchConfig.driving_variant("v3-b"), probe)
    assert (action, fallback) == (FALLBACK, "risk_minimization")
    assert all(row["status"] == INSUFFICIENT for row in rows.values())


def test_extended_grid_retains_the_original_backup_and_can_resume_with_stronger_braking():
    stronger = (-5., 0.)
    root = Node(children={FALLBACK: Node(visits=3, total_value=1.), stronger: Node(visits=2, total_value=.1)})
    v3b = SearchConfig.driving_variant("v3-b")
    v3c = SearchConfig.driving_variant("v3-c")
    assert len(v3c.action_order) == len(v3b.action_order) + 3
    assert tuple(a for a in v3c.action_order if a[0] != -5.) == v3b.action_order

    def probe(action, backup):
        return evidence(FEASIBLE if (action, backup) == (FALLBACK, stronger) else INSUFFICIENT, backup)

    action, _, rows, calls = safety_root(root, tuple(root.children), v3c, probe)
    assert action == FALLBACK and calls <= v3c.backup.max_probes
    assert [row["backup_action"] for row in rows[FALLBACK]["probes"]] == [FALLBACK, stronger]


def test_peak_closure_accounts_for_delay_and_an_early_relative_speed_reversal():
    stopped = BrakingMotion(0., 0., 1.)
    assert maximum_closure(BrakingMotion(10., 0., 4., .1), stopped) == pytest.approx(13.5)
    # A faster-braking follower stops behind the moving leader, but closes 2 m first.
    assert maximum_closure(BrakingMotion(10., 0., 5.), BrakingMotion(6., 0., 1.)) == pytest.approx(2.)


class Collector:
    def __init__(self, stop=None, before_action=False):
        self.actions = []
        self.stop = stop
        self.before_action = before_action
        self.env = SimpleNamespace(control_state=lambda ego: SimpleNamespace(lateral_decision_due=True),
                                   decision_frame=self.decision_frame)

    def decision_frame(self):
        return SimpleNamespace(observation=SimpleNamespace(simulation_time=123.))

    def step(self, frame, raw):
        self.actions.append(raw)
        terminal = self.stop == len(self.actions)
        return SimpleNamespace(advanced=not terminal or not self.before_action, done=terminal, info=dict(
            terminal_reason="Missed Exit" if terminal else None, simulation_time=123.1,
        ))


@pytest.mark.parametrize("lateral,direction", [(-5., -1), (0., 0), (5., 1)])
def test_macro_sends_lateral_once_and_longitudinal_at_every_microstep(lateral, direction):
    collector = Collector()
    history = []
    steps, terminal = advance_macro(collector, (-2., lateral), history=history)
    assert steps == 5 and terminal is None
    assert collector.actions == history == [(-2., lateral)] + [(-2., 0.)] * 4
    assert [parse_action(action)[1] for action in history] == [direction, 0, 0, 0, 0]


def test_macro_counts_only_real_advances_on_pre_action_terminal():
    collector = Collector(stop=3, before_action=True)
    history = []
    steps, terminal = advance_macro(collector, (-2., 0.), history=history)
    assert steps == len(history) == 2
    assert len(collector.actions) == 3
    assert terminal["reason"] == "Missed Exit"
    assert terminal["before_action"]
    assert terminal["effective_time"] == 123.
