from dataclasses import replace
from math import exp

import pytest
import torch

from src.j2_mcts_v4_tree import MAX_DEPTH, Node, Outcome, Search, SearchConfig, Value


def tree(c=1, size=3, searches=128, steps=1200):
    config = SearchConfig(8, searches, steps, c, 1.2, 1., 4, 2.)
    return Search(node(size), config)


def node(size=1, fingerprint="root"):
    return Node.expand(fingerprint, [i < size for i in range(15)],
                       [1 / size if i < size else 0 for i in range(15)])


def test_search_parameters_and_discount_defaults():
    cfg = tree(c=.2).config
    assert (cfg.speed_time_scale, cfg.fail_decay_scale, cfg.reuse_visit_decay) == (100., 20., .3)
    for c in (0, 0., .2, 1, 2.5):
        assert tree(c=c).config.c == c
        assert Value(.5, .2).earlier(80).score(c) == pytest.approx(.5 * exp(-.8) - c * .2 * exp(-4))
    assert replace(cfg, reuse_visit_decay=1).reuse_visit_decay == 1
    for field in ("c", "speed_time_scale", "fail_decay_scale", "reuse_visit_decay"):
        invalid = [-1, float("inf"), float("nan"), True, "0.2", None]
        if field == "fail_decay_scale":
            invalid.remove(None)
        if field != "c":
            invalid.append(0)
        if field == "reuse_visit_decay":
            invalid.append(1.01)
        for value in invalid:
            with pytest.raises(ValueError, match=field):
                replace(cfg, **{field: value})


@pytest.mark.parametrize("tau", [250., 150., 100., 60.])
def test_success_tau_matches_training_and_two_edge_backup(tau, tmp_path):
    import json
    from types import SimpleNamespace
    from src.j2_mcts_v4_train import examples

    cfg = replace(tree().config, speed_time_scale=tau)
    s = Search(node(), cfg)
    s.reserve(1)
    s.complete(1, [5], child=node(), value=Value(.8, .3))
    first = s.root.edges[0].w
    assert first == pytest.approx(.8 * exp(-.5/tau) - .3 * exp(-.5/20))
    s.reserve(2)
    s.complete(2, [5, 2], outcome=Outcome("Arrived", True, False))
    summary = dict(version="fixture", stage="collect", duration_s=.7, parent_hash="h", c=1,
                   outcome=dict(reason="Arrived", arrived=True, hard=False))
    row = dict(applied=True, elapsed_s=0., obs=[1.], action=0, legal=[True]*15, pi=[1.]+[0.]*14)
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    (tmp_path / "decisions.jsonl").write_text(json.dumps(row))
    contract = SimpleNamespace(version="fixture", obs_dim=1)
    sample, = examples(tmp_path, contract, "collect", "h", 1, speed_time_scale=tau)
    assert sample[3] == pytest.approx((exp(-.7/tau), 0.))
    assert sample[4] == 1.
    assert s.root.edges[0].w - first == pytest.approx(sample[3][0])


def test_scales_reject_incompatible_search_and_replay(tmp_path):
    from src.agents.j2_mcts_v4 import PolicyValue, load_model
    from src.j2_mcts_v4_train import ReplayWindow

    path = tmp_path / "legacy.pt"
    torch.save(dict(version="v", obs_dim=1, model=PolicyValue(1).state_dict()), path)
    load_model(path, "v", 1, expected_tau_s=250)
    with pytest.raises(ValueError, match="success_tau_s"):
        load_model(path, "v", 1, expected_tau_s=60)
    with pytest.warns(UserWarning, match="undiscounted"):
        load_model(path, "v", 1, expected_tau_s=250, expected_fail_decay_scale=20)
    torch.save(dict(version="v", obs_dim=1, model=PolicyValue(1).state_dict(),
                    speed_time_scale=100, fail_decay_scale=20), path)
    with pytest.raises(ValueError, match="fail_decay_scale"):
        load_model(path, "v", 1, expected_tau_s=100, expected_fail_decay_scale=15)
    pool = ReplayWindow(2)
    pool.append([torch.zeros(1)], "v", .2, "h")
    with pytest.raises(ValueError, match="objective"):
        pool.append([torch.zeros(1)], "v", .2, "h", speed_time_scale=60)
    with pytest.raises(ValueError, match="objective"):
        pool.append([torch.zeros(1)], "v", .2, "h", fail_decay_scale=12)


@pytest.mark.parametrize("reason", ["Collision", "Emergency Braking", "Missed Exit", "Stalled", "Timeout"])
@pytest.mark.parametrize("stage", ["expert", "collect"])
def test_failure_weights_follow_remaining_time(tmp_path, stage, reason):
    import json
    from types import SimpleNamespace
    from src.j2_mcts_v4_train import examples

    contract = SimpleNamespace(version="fixture", obs_dim=1)
    parent, c = (None, None) if stage == "expert" else ("parent", .2)
    summary = dict(version=contract.version, stage=stage, duration_s=80., parent_hash=parent, c=c,
                   outcome=dict(reason=reason, arrived=False, hard=reason not in ("Stalled", "Timeout")))
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    row = dict(applied=True, obs=[1.], action=0, legal=[True]*15, pi=[1.]+[0.]*14, verified=True)
    times = (0., 60., 79.5)
    (tmp_path / "decisions.jsonl").write_text(
        "".join(json.dumps(dict(row, elapsed_s=t)) + "\n" for t in times))
    for kwargs in ({}, {"fail_decay_scale": 12.}, {"fail_decay_scale": None}):
        samples = list(examples(tmp_path, contract, stage, parent, c, **kwargs))
        assert len(samples) == len(times)
        for t, (_, _, pi, target, weight) in zip(times, samples):
            tau = kwargs.get("fail_decay_scale", 20.)
            decay = 1. if tau is None else exp(-(80 - t) / tau)
            assert target == pytest.approx((0., decay))
            assert weight == pytest.approx(decay)
            assert pi == row["pi"]


def test_two_edge_backup_discounts_both_values_by_actual_elapsed_time():
    cfg = replace(tree(c=.2).config, speed_time_scale=75., fail_decay_scale=12.)
    search = Search(node(), cfg)
    search.reserve(0)
    search.complete(0, [5], child=node(), value=Value(.9, .4))
    edge = search.root.edges[0]
    assert edge.q == pytest.approx(.9 * exp(-.5/75) - .2 * .4 * exp(-.5/12))
    search.reserve(1)
    search.complete(1, [5, 2], outcome=Outcome("Stalled", False, False))
    child = edge.child.edges[0]
    assert child.q == pytest.approx(-.2 * exp(-.2/12))
    assert edge.sum_s == pytest.approx(.9 * exp(-.5/75))
    assert edge.sum_f == pytest.approx(.4 * exp(-.5/12) + exp(-.7/12))
    assert edge.q == pytest.approx((edge.sum_s - .2 * edge.sum_f)/2)


def test_first_failure_filter_and_no_fallback():
    s = tree(size=2)
    a, b = s.reserve(0), s.reserve(1)
    assert a.actions != b.actions
    assert s.decision()["pi"] is None
    s.complete(1, [2], outcome=Outcome("failure", False, True))
    s.complete(0, [4], outcome=Outcome("failure", False, True))
    assert s.decision()["action"] is s.decision()["pi"] is None
    assert s.completed == 2 and s.spent == 6 and not s.reserved
    assert s.decision()["coverage"] == 1.


def test_lc_rollout_only_reserves_unvisited_root_lane_changes():
    cfg = tree().config
    assert cfg.lc_rollout_macros == 0
    for bad in (-1, True, 2.5, "5", None):
        with pytest.raises(ValueError, match="lc_rollout_macros"):
            replace(cfg, lc_rollout_macros=bad)
    with pytest.raises(ValueError, match="1200"):
        replace(cfg, lc_rollout_macros=5, microsteps=1201)
    search = Search(node(3), replace(cfg, lc_rollout_macros=5))
    straight, right, left = [search.reserve(i) for i in range(3)]
    assert [t.actions for t in (straight, right, left)] == [(0,), (1,), (2,)]
    assert [t.cost for t in (straight, right, left)] == [5, 30, 30]
    assert search.reserved == 65 and search.reserve(3) is None
    child = node(2)
    child.edges[0].terminal = Outcome("Collision", False, True)
    search.complete(1, [5], child=child, value=Value(.5, .2), rollout_steps=25)
    deeper = search.reserve(3)
    assert deeper.actions == (1, 1) and deeper.cost == 10 and not deeper.lc_rollout_macros
    search.cancel_all()
    assert search.spent == 30 and not search.reserved
    # An inherited visit at the depth cap may be evaluated again, without a suffix.
    reused = Search(child, replace(search.config, max_depth=1))
    first = reused.reserve(0)
    assert first.cost == 30
    reused.complete(0, [5], child=node(), value=Value(.5, .1), rollout_steps=25)
    assert Search(child, reused.config).reserve(0).cost == 5


def test_lc_rollout_concurrent_reservations_and_actual_budget():
    search = Search(node(3), replace(tree().config, lc_rollout_macros=5))
    search.spent = 1142
    assert [search.reserve(i).cost for i in range(3)] == [5, 30, 20]
    assert search.spent + search.reserved == 1197 and search.reserve(3) is None
    search.complete(2, [5], child=node(), value=Value(0, 1), rollout_steps=7)
    assert search.spent == 1154 and search.reserved == 35
    assert search.reserve(3).actions == (2, 0)
    assert search.spent + search.reserved == 1199
    search.complete(1, [5], child=node(), value=Value(.8, .1), rollout_steps=25)
    search.complete(0, [5], outcome=Outcome("Collision", False, True))
    search.complete(3, [5, 5], child=node(), value=Value(.9, 0))
    assert search.spent == 1199 and not search.reserved and search.reserve(4) is None
    assert search.depths == {1: 3, 2: 1}
    limited = Search(node(2), replace(search.config, microsteps=10))
    limited.reserve(0)
    assert limited.reserve(1).lc_rollout_macros == 0
    with pytest.raises(ValueError, match="rollout duration"):
        limited.complete(1, [5], child=node(), value=Value(1, 0), rollout_steps=1)


@pytest.mark.parametrize("stop,reason,expected_steps", [
    (1, "Collision", 2), (2, "Collision", 7), (3, "Arrived", 12), (None, None, 30),
])
def test_lc_rollout_worker_and_backup(monkeypatch, stop, reason, expected_steps):
    from types import SimpleNamespace as NS
    from src import j2_mcts, j2_mcts_v4_runtime as runtime
    from src.j2_mcts_v4_contract import contract

    actions, requests = [], []
    env = NS(has_pre_action_missed_exit=lambda: False)
    live = NS(env=env)

    def advance(worker, action):
        assert worker is live
        actions.append(action)
        return (2, {"reason": reason}) if len(actions) == stop else (5, None)

    # Different legal masks and observations at the real leaf and at the endpoint.
    def legal(_):
        i = 1 if len(actions) <= 1 else 0
        return (runtime.ACTION_ORDER[i],)

    def predict(request):
        requests.append(request)
        assert request[:3] == (0, (1.,), mask)
        if stop is None:
            assert request[3] == ((6.,), (True,) + (False,)*14)
        else:
            assert len(request) == 3

    mask = (False, True) + (False,)*13
    model = NS(send=predict, recv=lambda: [(0, list(map(float, mask)), (.8, .4))])
    jobs = {}
    driver = NS(obs_dim=1, observe=lambda *_: (len(actions),), outcome=contract.outcome)

    def dispatch(key, path, extra):
        assert path == (1,) and extra == 5
        jobs[1] = key, runtime.simulate(live, path, driver, extra)

    branches = NS(model=model, jobs=jobs, dispatch=dispatch, receive=jobs.pop, cancel=jobs.clear)
    monkeypatch.setattr(runtime, "ready", lambda connections, _: [connections[-1]])
    monkeypatch.setattr(runtime, "legal_actions", legal)
    monkeypatch.setattr(runtime, "advance_macro", advance)
    monkeypatch.setattr(runtime, "root_state", lambda _: str(len(actions)))
    monkeypatch.setattr(j2_mcts, "reference_acceleration", lambda _: -1.8 if len(actions) == 1 else .9)
    cfg = replace(tree(searches=1, c=.2).config, lc_rollout_macros=5, speed_time_scale=75, fail_decay_scale=12)
    search = Search(Node.expand("root", mask, list(map(float, mask))), cfg)
    row = runtime.run_search(search, branches)
    expected = [runtime.ACTION_ORDER[1], (-2., 0.)] + [(1., 0.)]*4
    assert actions == expected[:stop]
    assert row["microsteps"] == expected_steps and row["depths"] == {1: 1}
    assert not search.reserved and not search.pending
    edge = search.root.edges[1]
    if stop == 1:
        assert not requests and edge.terminal.hard and row["dead_end"] and row["action"] is None
    else:
        assert len(requests) == 1 and row["action"] == 1 and not row["dead_end"]
        assert edge.terminal is None and edge.child.matches("1", mask)
        assert edge.child.edges[1].n == 0 and edge.child.edges[1].child is None
    s, f = (.8, .4) if stop is None else ((1., 0.) if reason == "Arrived" else (0., 1.))
    seconds = expected_steps / 10
    assert edge.sum_s == pytest.approx(s * exp(-seconds/75))
    assert edge.sum_f == pytest.approx(f * exp(-seconds/12))
    assert edge.q == pytest.approx(edge.sum_s - .2 * edge.sum_f)


def test_deeper_failure_with_unvisited_sibling_keeps_ancestor():
    s = tree(size=1)
    s.reserve(1)
    child = node(2)
    s.complete(1, [5], child=child, value=Value(.8, .1))
    assert s.reserve(2).actions == (0, 0)
    s.complete(2, [5, 2], outcome=Outcome("collision", False, True))
    assert s.decision()["action"] == 0
    assert child.edges[0].terminal.hard
    assert s.root.edges[0].w == pytest.approx(.8 * exp(-.5/100) - .1 * exp(-.5/20) - exp(-.7/20))
    assert s.spent == 12


def test_depth_limit_and_subtree_reuse():
    s = tree(size=1)
    for k in range(15):
        ticket = s.reserve(k)
        assert len(ticket.actions) == min(k + 1, MAX_DEPTH)
        s.complete(k, [5] * len(ticket.path), child=node(1, str(len(ticket.path))), value=Value(1, 0))
    assert s.depths[12] == 4
    child = s.root.edges[0].child
    assert child.matches("1", [True] + [False] * 14)
    assert not child.matches("changed", [True] + [False] * 14)
    assert not child.matches("1", [True] * 15)
    assert child.edges[0].n == 14


def test_reserve_release_budget_and_timeout():
    s = tree(size=15, steps=15)
    for k in range(3):
        assert s.reserve(k)
    assert s.reserve(3) is None
    s.complete(2, [0], outcome=Outcome("early", False, True))
    assert s.reserve(4)
    s.cancel_all()
    assert s.reserved == 0 and not s.pending and s.completed == 1
    assert all(e.pending == 0 for e in s.root.edges.values())
    s = tree(searches=1)
    assert s.reserve(1) and not s.reserve(2)
    s.complete(1, [3], outcome=Outcome("arrived", True, False))
    assert not s.reserve(3)
    assert s.root.edges[0].q == pytest.approx(exp(-.3/100))


def test_no_duplicate_outstanding_leaf_and_tie_break():
    s = tree(size=2)
    tickets = [s.reserve(i) for i in range(2)]
    assert not s.reserve(2)
    for i in (1, 0):
        s.complete(i, [5], child=node(), value=Value(.5, 0))
    assert s.decision()["action"] == 0
    assert s.decision()["pi"][:2] == [.5, .5]
    tickets[1].path[0].w += .01
    assert s.decision()["action"] == 1


def test_fresh_root_dispatches_all_first_visits_then_descends_while_pending():
    s = tree(size=3)
    s.root_priors = {0: 1., 1: 0., 2: 0.}
    assert s.reserve(0).actions == (0,)
    assert s.reserve(1).actions == (1,)
    s.complete(0, [5], child=node(2), value=Value(1., 0.))
    # The free slot must cover action 2 even though action 0 now has high Q.
    assert s.reserve(2).actions == (2,)
    s.complete(2, [2], outcome=Outcome("Collision", False, True))
    assert s.reserve(3).actions == (0, 0)  # Action 1 is still awaiting inference.
    assert s.completed == 2 and s.reserved == 15 and s.spent == 7
    assert s.decision()["coverage"] == pytest.approx(2/3)
    assert s.reserve(4).actions == (0, 1)
    assert s.reserve(5) is None  # All remaining leaves are in flight.
    s.complete(3, [5, 5], child=node(), value=Value(.8, 0.))
    s.complete(1, [5], child=node(), value=Value(0., 1.))
    assert s.decision()["coverage"] == 1.
    assert s.decision()["pi"][:3] == pytest.approx([2/3, 1/3, 0.])
    s.cancel_all()
    assert s.spent == 22 and not s.reserved and not s.pending


@pytest.mark.parametrize("searches,steps", [(1, 1200), (128, 5), (128, 1200)])
def test_reused_root_prioritizes_first_dispatch_without_waiting(searches, steps):
    s = tree(size=3, searches=searches, steps=steps)
    inherited = s.root.edges[0]
    inherited.n, inherited.w, inherited.child = 80, 68., node()
    s.root_priors = {0: .99, 1: 0., 2: .01}
    assert s.reserve(0).actions == (2,)
    if searches == 1 or steps == 5:
        s.complete(0, [5], child=node(), value=Value(.5, 0.))
        assert s.reserve(1) is None
        assert s.decision()["coverage"] == pytest.approx(2/3)
        assert s.decision()["action"] == 0 and not s.root.dead_end
    else:
        assert s.reserve(1).actions == (1,)
        assert s.reserve(2).actions == (0, 0)
        assert s.completed == 0 and s.reserved == 20
        s.complete(1, [5], child=node(), value=Value(.4, 0.))
        s.complete(0, [5], child=node(), value=Value(.5, 0.))
        assert s.decision()["coverage"] == 1.
        s.cancel_all()
    assert (inherited.n, inherited.w) == (80, 68.)
    assert s.spent == 5 * s.completed and not s.reserved


def test_reuse_discounts_only_inherited_visits_before_search(monkeypatch):
    from types import SimpleNamespace
    from src import j2_mcts_v4_runtime as runtime

    root = node(4)
    a, b, c, empty = root.edges.values()
    a.child = node(2)
    left, right = a.child.edges.values()
    left.child = node(2)
    x, y = left.child.edges.values()
    c.terminal = Outcome("Collision", False, True)
    for edge, n, success, failure in [(a, 30, .6, .4), (b, 2, .9, .1), (c, 5, 0., 1.),
                                     (left, 3, .7, .3), (right, 10, .8, .2), (x, 1, .5, .4), (y, 1, .4, .5)]:
        edge.n, edge.sum_s, edge.sum_f, edge.w = n, n*success, n*failure, n*(success - .2*failure)
    edges = [a, b, c, left, right, x, y]
    means = [(e.sum_s/e.n, e.sum_f/e.n, e.q) for e in edges]

    def run(search, *_):
        assert search.root is root and search.completed == search.spent == 0
        # Two child actions with N=1 force the incoming edge to retain at least 2.
        assert [e.n for e in edges] == [9, 1, 2, 2, 3, 1, 1]
        for e, expected in zip(edges, means):
            assert (e.sum_s/e.n, e.sum_f/e.n, e.q) == pytest.approx(expected)
        assert empty.n == 0 and search.reserve(0).actions == (3,)
        search.complete(0, [5], child=node(), value=Value(1., 0.))
        return search.decision()

    monkeypatch.setattr(runtime, "run_search", run)
    state = runtime.State("root", (), (True,)*4 + (False,)*11)
    branches = SimpleNamespace(started=0, reaped=0, peak_inflight=0)
    row, child = runtime.plan(state, root, tree(c=.2).config, branches)
    assert row["reused"] and child is a.child and row["completed"] == 1
    assert row["visits"][:4] == [9, 1, 0, 1] and row["action"] == 0
    assert row["pi"][:4] == pytest.approx([9/11, 1/11, 0., 1/11])


@pytest.mark.parametrize("fingerprint,size", [("different", 2), ("root", 1)])
def test_mismatched_subtree_is_not_discounted_or_reused(monkeypatch, fingerprint, size):
    from types import SimpleNamespace
    from src import j2_mcts_v4_runtime as runtime

    root = node(2)
    root.edges[0].n, root.edges[0].w = 20, 12.
    state = runtime.State(fingerprint, (), tuple(i < size for i in range(15)))
    model = SimpleNamespace(send=lambda _: None, recv=lambda: [(-1, [1.] + [0.]*14, None)])
    branches = SimpleNamespace(model=model, started=0, reaped=0, peak_inflight=0)
    monkeypatch.setattr(runtime, "ready", lambda *_: None)
    monkeypatch.setattr(runtime, "run_search", lambda search, *_: search.decision())
    row, child = runtime.plan(state, root, tree().config, branches)
    assert not row["reused"] and child is None and not any(row["visits"])
    assert (root.edges[0].n, root.edges[0].w) == (20, 12.)


def test_invalid_prior():
    with pytest.raises(ValueError):
        Node.expand("root", [True] + [False]*14, [.5, .5] + [0.]*13)


def test_training_noise_is_reproducible_and_only_uses_legal_moves():
    from numpy.random import default_rng
    from src.j2_mcts_v4 import training_noise
    from src.j2_mcts_v4_tree import RootNoise

    legal = [i in (1, 7, 13) for i in range(15)]
    root = Node.expand("root", legal, [float(i == 7) for i in range(15)])
    job = dict(stage="collect", training_seed=42, round=2, seed=44001, root_noise={})
    noise = training_noise(job)
    mixed = noise(root)
    draw = default_rng([42, 2, 44001]).dirichlet([.3] * 3)
    assert list(mixed) == [1, 7, 13]
    assert list(mixed.values()) == pytest.approx([.15 * draw[0], .85 + .15 * draw[1], .15 * draw[2]])
    assert sum(mixed.values()) == pytest.approx(1.)
    assert training_noise(job)(root) == mixed
    assert noise(root) != mixed
    for change in [dict(round=3), dict(seed=44002), dict(training_seed=43)]:
        assert training_noise(dict(job, **change))(root) != mixed
    for stage in ("expert", "evaluate"):
        assert training_noise(dict(job, stage=stage)) is None
    for invalid in [dict(alpha=0.), dict(alpha=float("inf")), dict(epsilon=1.1), dict(epsilon=-.1)]:
        with pytest.raises(ValueError):
            RootNoise(**invalid)


def test_reused_root_noise_changes_selection_but_not_network_priors_or_descendants(monkeypatch):
    from types import SimpleNamespace
    from src import j2_mcts_v4_runtime as runtime

    root = node(2)
    # With both first visits inherited, root noise can affect PUCT immediately.
    root.edges[0].child = node()
    root.edges[0].n = 1
    root.edges[0].w = .1
    root.edges[1].child = node(2)
    root.edges[1].n = 2
    root.edges[1].w = .2
    state = runtime.State("root", (), (True, True) + (False,)*13)
    branches = SimpleNamespace(started=0, reaped=0, peak_inflight=0)
    draws = []

    def noise(current):
        draws.append(current)
        return {0: 0., 1: 1.}

    def run(search, *_):
        # Root follows the perturbed prior. The equal-prior child still takes action 0.
        assert search.reserve(0).actions == (1, 0)
        search.cancel_all()
        return search.decision()

    monkeypatch.setattr(runtime, "run_search", run)
    cfg = replace(tree().config, reuse_visit_decay=1.)
    row, child = runtime.plan(state, root, cfg, branches, root_noise=noise)
    assert draws == [root] and row["reused"] and child is root.edges[1].child
    assert row["root_stats"][1]["search_prior"] == 1.
    assert row["root_stats"][1]["prior"] == root.edges[1].prior == .5
    assert root.edges[1].n == 2 and root.edges[1].w == .2
    assert Search(root, tree().config).reserve(1).actions == (0, 0)


def test_partial_labeled_expert_and_joint_round(tmp_path):
    import json
    from types import SimpleNamespace
    from src.experiment_tracking import sha256
    from src.j2_mcts_v4_train import examples, fit, FitConfig
    from src.j2_mcts_v4_runtime import inference

    contract = SimpleNamespace(version="fixture", obs_dim=2)
    folder = tmp_path / "expert"
    folder.mkdir()
    summary = dict(version=contract.version, stage="expert", duration_s=80., c=None, parent_hash=None,
                   outcome=dict(reason="success", arrived=True, hard=False))
    record = dict(obs=[1., 0.], legal=[True]*2 + [False]*13, elapsed_s=0., applied=True, action=1,
                  verified=True, pi=None)
    rows = [record, dict(record, elapsed_s=.5, verified=False)]
    info = folder / "summary.json"
    info.write_text(json.dumps(summary))
    decisions = folder / "decisions.jsonl"
    decisions.write_text("".join(json.dumps(r)+"\n" for r in rows))
    data = list(examples(folder, contract, "expert", None, None))
    assert data[0][2][1] == 1 and not any(data[1][2])
    assert data[0][3] == pytest.approx((exp(-80/100), 0)) and data[0][4] == 1.
    config = FitConfig("SGD", .001, 1, 2, (1., 1., 1.), 42)
    initial = fit([folder], tmp_path / "warm", contract, config)
    with inference(initial, tree().config, contract) as conn:
        conn.send((4, record["obs"], record["legal"]))
        assert conn.poll(10)
        (key, policy, values), = conn.recv()
        assert key == 4 and sum(policy) == pytest.approx(1.) and sum(policy[2:]) == 0
        assert all(0 < x < 1 for x in values)
    info.write_text(json.dumps(dict(summary, outcome=None)))
    assert not list(examples(folder, contract, "expert", None, None))
    summary.update(stage="collect", c=1, parent_hash=sha256(initial))
    info.write_text(json.dumps(summary))
    decisions.write_text(json.dumps(dict(record, pi=policy))+"\n")
    updated = fit([folder], tmp_path / "joint", contract, config, parent=initial, c=1)
    assert sha256(initial) != sha256(updated)
    from src.j2_mcts_v4_train import ReplayWindow
    single = fit([folder], tmp_path / "single", contract, config, parent=initial, c=1,
                 replay=ReplayWindow(1))
    original = torch.load(updated, weights_only=True)["model"]
    assert all(torch.equal(original[k], v) for k, v in torch.load(single, weights_only=True)["model"].items())
    with pytest.raises(ValueError, match="Mixed model"):
        list(examples(folder, contract, "collect", sha256(initial), 0))


def test_s_weighted_mean_keeps_policy_and_f_unchanged():
    from src.agents.j2_mcts_v4 import PolicyValue

    model = PolicyValue(1)
    with torch.no_grad():
        model.value.weight.zero_()
        model.value.bias.zero_()
    obs, legal = torch.ones(2, 1), torch.ones(2, 15, dtype=torch.bool)
    pi = torch.eye(2, 15)
    targets = torch.tensor([[.6, 0.], [0., exp(-2)]])
    policy, _, failure = model.losses(obs, legal, pi, targets)
    p, s, f = model.losses(obs, legal, pi, targets, torch.tensor([1., exp(-2)]))
    assert torch.equal(policy, p) and torch.equal(failure, f)
    assert s.item() == pytest.approx((.1**2 + exp(-2)*.5**2) / (1 + exp(-2)))
    assert f.item() == pytest.approx((.5**2 + (.5-exp(-2))**2)/2)
    for weights in [torch.zeros(2), torch.full((2,), 1.e-40)]:
        model.zero_grad()
        _, s, _ = model.losses(obs, legal, pi, targets, weights)
        assert s.item() == pytest.approx(.13 if weights.sum() else 0.)
        s.backward()
        assert torch.isfinite(model.value.weight.grad).all()


def test_value_only_gradient_with_mask():
    from src.agents.j2_mcts_v4 import PolicyValue

    model = PolicyValue(3)
    masks = torch.eye(2, 15, dtype=torch.bool)
    terms = model.losses(torch.zeros(2, 3), masks, torch.zeros(2, 15), torch.zeros(2, 2))
    sum(terms).backward()
    assert terms[0] == 0 and not model.policy.weight.grad.any()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_lc_rollout_mixed_batch_keeps_leaf_policy_and_endpoint_value():
    from types import SimpleNamespace as NS
    from src.agents.j2_mcts_v4 import serve

    straight = (True,) + (False,)*14
    change = (False, True) + (False,)*13
    messages = iter([(7, (.1,), change, ((.6,), straight)), (3, (.2,), straight),
                     (1, (.3,), straight, ((.9,), change)), None])
    replies = []
    conn = NS(send=replies.append, recv=lambda: next(messages), poll=lambda _: True)

    class Model(torch.nn.Module):
        def forward(self, obs, legal):
            assert len(obs) == 5
            return torch.zeros_like(legal, dtype=torch.float).masked_fill(~legal, -torch.inf), torch.cat((obs, 1-obs), 1)

    serve(conn, Model(), 3, 1)
    ready, batch = replies
    assert ready == "ready"
    for (key, policy, value), (expected, mask, s) in zip(batch, [(7, change, .6), (3, straight, .2),
                                                                (1, straight, .9)], strict=True):
        assert key == expected and policy == list(mask)
        assert value == pytest.approx((s, 1-s))


@pytest.mark.parametrize("extra,budget", [(0, 120), (5, 1200)])
def test_async_tree_with_out_of_order_results_and_real_batches(tmp_path, extra, budget):
    import os
    from types import SimpleNamespace
    from src.agents.j2_mcts_v4 import PolicyValue
    from src.j2_mcts_v4_runtime import Simulation, State, inference, plan

    class FakeBranches:
        def __init__(self, conn):
            self.model = conn
            self.jobs = {}
            self.started = self.reaped = self.peak_inflight = 0

        def dispatch(self, key, actions, lc_rollout_macros):
            r, w = os.pipe()
            os.close(w)
            self.jobs[r] = key, actions, lc_rollout_macros
            self.started += 1
            self.peak_inflight = max(self.peak_inflight, len(self.jobs))

        def receive(self, fd):
            # Return the newest pending path first to exercise ticket matching.
            fd = next(reversed(self.jobs))
            key, actions, macros = self.jobs.pop(fd)
            os.close(fd)
            leaf = State(str(actions), (1., 0.), (True,)*15)
            endpoint = ((0., 1.), (True,) + (False,)*14) if macros else None
            return key, Simulation([5]*len(actions), leaf=leaf, rollout_steps=5*macros, rollout_input=endpoint)

        def cancel(self):
            for fd in self.jobs:
                os.close(fd)
            self.jobs.clear()

    contract = SimpleNamespace(version="fake", obs_dim=2)
    path = tmp_path / "initial.pt"
    torch.save(dict(model=PolicyValue(2).state_dict(), version="fake", obs_dim=2,
                    speed_time_scale=100, fail_decay_scale=20), path)
    config = replace(tree(steps=budget, searches=128 if extra else 32).config, lc_rollout_macros=extra)
    with inference(path, config, contract) as conn:
        branches = FakeBranches(conn)
        row, child = plan(State("root", (1., 0.), (True,)*15), None, config, branches)
    assert row["completed"] == row["forks"] == sum(row["visits"])
    assert 0 < row["microsteps"] <= budget and row["peak_inflight"] <= config.workers
    # All ten legal lane changes get exactly one suffix with the full budget.
    tree_steps = sum(5 * depth * n for depth, n in row["depths"].items())
    assert row["microsteps"] == tree_steps + 10 * extra * 5
    assert not branches.jobs and child is not None


def test_no_valid_action_aborts_without_command_or_outcome(monkeypatch, tmp_path):
    import io
    from contextlib import nullcontext
    from types import SimpleNamespace
    import src.j2_mcts_v4 as entry
    from src.j2_mcts_v4_runtime import State

    env = SimpleNamespace(j2_world=SimpleNamespace(runtime={}),
                          controllers={"ego": SimpleNamespace(execution=SimpleNamespace(_episode_id="id"))})
    monkeypatch.setattr(entry, "episode_writers", lambda _: ())
    monkeypatch.setattr(entry, "inference", lambda *a: nullcontext(None))
    monkeypatch.setattr(entry, "capture", lambda *a: State("root", (1.,), (True,)*15))
    monkeypatch.setattr(entry, "plan", lambda *a: (dict(action=None, pi=None), None))
    monkeypatch.setattr(entry, "advance_macro", lambda *a, **kw: pytest.fail("unexpected command"))
    contract = SimpleNamespace(outcome=lambda *args: None)
    result = entry.drive(SimpleNamespace(env=env), tmp_path, contract, dict(stage="evaluate", checkpoint="test"),
                         tree().config, io.StringIO(), io.StringIO())
    assert result["disposition"] == "no_valid_action" and result["outcome"] is None
    assert result["latency"]["submissions"] == 0


def test_interrupt_releases_every_reservation():
    from types import SimpleNamespace
    from src.j2_mcts_fork import ForkDeadline
    from src.j2_mcts_v4_runtime import run_search

    search = tree()
    closed = []
    branches = SimpleNamespace(model=None, jobs={}, cancel=lambda: closed.append(True))
    with pytest.raises(ForkDeadline):
        run_search(search, branches, deadline=0.)
    assert closed and not search.pending and not search.reserved
    assert not any(edge.pending for edge in search.root.edges.values())


def test_contract_controls_observation_dimension_and_outcome(monkeypatch):
    from types import SimpleNamespace
    import src.j2_mcts_v4_runtime as runtime

    contract = SimpleNamespace(obs_dim=2, observe=lambda env, legal: (env, sum(legal)),
                               outcome=lambda env, terminal: None)
    monkeypatch.setattr(runtime, "root_state", lambda env: "same")
    monkeypatch.setattr(runtime, "legal_actions", lambda env: runtime.ACTION_ORDER[:3])
    state = runtime.capture(9, contract)
    assert state.obs == (9., 3.)
    with pytest.raises(RuntimeError, match="Unclassified"):
        runtime.adjudicate(9, {"reason": "unknown"}, contract)
    contract.outcome = lambda env, terminal: Outcome("custom", True, False)
    assert runtime.adjudicate(9, None, contract).arrived
    contract.obs_dim = 3
    with pytest.raises(ValueError):
        runtime.capture(9, contract)


@pytest.mark.parametrize("c", [1, 0, .2])
def test_evaluation_repeats_paired_traffic_without_noise(tmp_path, monkeypatch, c):
    import json
    from types import SimpleNamespace
    import src.j2_mcts_v4 as entry

    monkeypatch.setattr(entry, "contract_for", lambda name: SimpleNamespace(version="stub", obs_dim=2))
    from threading import Barrier
    both_budgets = Barrier(2, timeout=5)
    calls = []

    def launch(folder):
        job = json.loads(folder.with_suffix(".json").read_text())
        if job["seed"] == 10:
            both_budgets.wait()
        limit = job["search"]["searches"]
        assert folder.parent.name == f"search-{limit}" and entry.training_noise(job) is None
        assert job["search"] == dict(expected, searches=limit)
        calls.append((limit, job["seed"], job["parent_hash"]))
        folder.mkdir()
        summary = dict(seed=job["seed"], outcome={"arrived": True}, disposition="Arrived",
                       metrics={"collision_frames": 0})
        (folder / "summary.json").write_text(json.dumps(summary))
        records = [dict(applied=False)]
        if job["seed"] == 10:
            records.extend([dict(applied=True, submitted_wall_s=.5, completed=limit, microsteps=limit * 5),
                            dict(applied=True, submitted_wall_s=.501, completed=limit // 2, microsteps=1200)])
        else:
            records.append(dict(applied=True, submitted_wall_s=.3, completed=limit, microsteps=limit * 5))
        (folder / "decisions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))

    monkeypatch.setattr(entry, "launch", launch)
    fixture = tmp_path / "traffic.json"
    fixture.write_text(json.dumps({"tier": "Medium", "files": {"10": {}, "20": {}}}))
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"frozen")
    expected = entry.asdict(tree(c=c).config)
    defaults = {"speed_time_scale", "fail_decay_scale", "reuse_visit_decay"}
    if c == .2:
        defaults.add("c")
    spec = dict(stage="evaluate", contract="fixture", seeds=[10, 20], traffic_index=str(fixture),
                traffic="archive", binary="binary", environments=1, checkpoint=str(checkpoint),
                search={k: v for k, v in expected.items() if k not in defaults})
    entry.run(spec, tmp_path / "run")
    limits = [128, 64]
    assert sorted(calls) == sorted((limit, seed, entry.sha256(checkpoint)) for limit in limits for seed in (10, 20))
    assert not (tmp_path / "run/search-32").exists()
    timing = json.loads((tmp_path / "run/timing.json").read_text())
    assert timing["searches"] == limits and timing["wall_s"] > 0 and timing["episodes_per_budget"] == 2
    assert timing["parent_hash"] == entry.sha256(checkpoint)
    assert spec["search"]["searches"] == 128
    recorded = json.loads((tmp_path / "run/manifest.json").read_text())["spec"]
    assert recorded["evaluation_searches"] == limits and recorded["search"] == expected
    for limit in limits:
        report = json.loads((tmp_path / f"run/search-{limit}/results.json").read_text())
        assert report["search"]["searches"] == limit and report["search"]["c"] == c
        assert report["mean_completed_searches"] == (limit * 2.5) / 3
        assert report["mean_microsteps"] == (limit * 10 + 1200) / 3
        assert report["reached_search_limit_fraction"] == 2 / 3
        assert report["latency"] == dict(submissions=3, p95_s=.501, p99_s=.501, max_s=.501,
                                         within_500ms_fraction=2/3, over_500ms=1, over_500ms_fraction=1/3)
    with pytest.raises(ValueError, match="only supported"):
        entry.run(dict(spec, root_noise=dict(epsilon=.15, alpha=.3)), tmp_path / "bad")
    with pytest.raises(ValueError, match="128"):
        entry.run(dict(spec, search=dict(spec["search"], searches=64)), tmp_path / "sweep")


@pytest.mark.parametrize("search,speed,fail", [({}, 100, 20), ({"success_tau_s": 60}, 60, 20),
                                               ({"speed_time_scale": 90, "fail_decay_scale": 14}, 90, 14)])
def test_expert_records_effective_scales_without_search_budget(tmp_path, monkeypatch, search, speed, fail):
    import json
    from types import SimpleNamespace
    from src import j2_mcts_v4 as entry

    index = tmp_path / "traffic.json"
    index.write_text(json.dumps({"tier": "Medium", "files": {"1": {}}}))
    spec = dict(stage="expert", expert="teacher", contract="fixture", seeds=[1], traffic_index=str(index),
                traffic="archive", binary="binary", environments=1,
                fit=dict(optimizer="Adam", lr=.001, epochs=1, batch_size=2, weights=[1., 1., 1.], seed=42))
    if search:
        spec["search"] = search
    monkeypatch.setattr(entry, "contract_for", lambda _: SimpleNamespace(version="v", obs_dim=1))
    monkeypatch.setattr(entry, "collect", lambda *args: [])
    scales = {}
    monkeypatch.setattr(entry, "fit", lambda *args, **kwargs: scales.update(kwargs))
    entry.run(spec, tmp_path / "run")
    manifest = json.loads((tmp_path / "run/manifest.json").read_text())
    assert scales == dict(speed_time_scale=speed, fail_decay_scale=fail)
    assert manifest["spec"]["search"] == dict(scales, c=.2, reuse_visit_decay=.3)


def test_latency_distinguishes_tail_from_deadline_misses():
    from src.j2_mcts_v4 import latency

    assert latency([])["within_500ms_fraction"] is None
    stats = latency([.7] + [.501] * 4 + [.5] * 95)
    assert stats["p95_s"] == .5 and stats["p99_s"] == .501 and stats["max_s"] == .7
    assert stats["over_500ms"] == 5 and stats["within_500ms_fraction"] == .95


@pytest.mark.parametrize("c", [0, 1])
def test_iteration_saves_effective_noise_and_uses_separate_rounds(tmp_path, monkeypatch, c):
    import json
    from src import j2_mcts_v4 as entry

    index = tmp_path / "traffic.json"
    index.write_text(json.dumps({"tier": "Medium", "files": {"44001": {}}}))
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"initial")
    spec = dict(stage="iterate", contract="src.j2_mcts_v4_contract", seeds=[44001], traffic_index=str(index),
                traffic="archive", binary="binary", environments=1, checkpoint=str(checkpoint), rounds=2,
                search=entry.asdict(tree(c=c).config),
                fit=dict(optimizer="Adam", lr=.001, epochs=1, batch_size=2, weights=[1., 1., 1.], seed=42))
    draws = []

    def collect(job, folder, seeds, *_):
        assert job["stage"] == "collect" and job["training_seed"] == 42
        assert job["round"] == len(draws) + 1 and job["search"]["c"] == c
        draws.append(entry.training_noise(dict(job, seed=seeds[0]))(node(3)))
        return []

    monkeypatch.setattr(entry, "collect", collect)
    monkeypatch.setattr(entry, "fit", lambda *args, **kwargs: checkpoint)
    entry.run(spec, tmp_path / "run")
    manifest = json.loads((tmp_path / "run" / "manifest.json").read_text())
    assert manifest["spec"]["root_noise"] == dict(alpha=.3, epsilon=.15)
    assert manifest["spec"]["replay_rounds"] == 10
    assert manifest["spec"]["replay_round_decay"] == 1.0
    assert manifest["spec"]["policy_window_rounds"] == 10
    assert len(draws) == 2 and draws[0] != draws[1]


@pytest.mark.parametrize("invalid", [0, -1, 1.5, True, "10"])
def test_invalid_replay_window(invalid):
    from src.j2_mcts_v4_train import ReplayWindow
    with pytest.raises(ValueError, match="replay_rounds"):
        ReplayWindow(invalid)


def test_replay_options_validate_before_collection(tmp_path):
    import json
    from src import j2_mcts_v4 as entry

    index = tmp_path / "traffic.json"
    index.write_text(json.dumps({"tier": "Medium", "files": {"1": {}}}))
    spec = dict(stage="iterate", contract="src.j2_mcts_v4_contract", seeds=[1], traffic_index=str(index),
                traffic="archive", binary="binary", environments=1, replay_volume=10,
                fit=dict(optimizer="Adam", lr=.001, epochs=1, batch_size=2, weights=[1., 1., 1.], seed=42))
    for key, invalid in (
        ("replay_round_decay", [None, 0, -1., 1.01, float("inf"), float("nan"), "0.9", True]),
        ("policy_window_rounds", [0, -1, 1.0, 1.5, "1", True]),
    ):
        for value in invalid:
            with pytest.raises(ValueError, match=key):
                entry.run(dict(spec, **{key: value}), tmp_path / "bad")
    with pytest.raises(ValueError, match="replay_rounds"):
        entry.run(dict(spec, replay_rounds=3), tmp_path / "bad")
    spec.pop("replay_volume")
    for options in ({}, {"replay_rounds": 3}):
        with pytest.raises(ValueError, match="replay_volume"):
            entry.run(dict(spec, replay_round_decay=.9, **options), tmp_path / "bad")
    for stage in ("expert", "evaluate"):
        for option in (dict(replay_round_decay=1.), dict(policy_window_rounds=None)):
            with pytest.raises(ValueError, match="iterate"):
                entry.run(dict(spec, stage=stage, **option), tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("window", [None, 1])
def test_iteration_replay_keeps_joint_targets_and_fixed_training_budget(tmp_path, monkeypatch, window):
    import json
    from types import SimpleNamespace
    from src.agents.j2_mcts_v4 import PolicyValue
    from src.experiment_tracking import sha256
    from src.j2_mcts_v4_train import FitConfig, ReplayWindow, fit

    contract = SimpleNamespace(version="fixture", obs_dim=1)
    config = FitConfig("SGD", .001, 2, 3, (1., 1., 1.), 42)
    checkpoint = tmp_path / "initial.pt"
    torch.save(dict(version="fixture", obs_dim=1, model=PolicyValue(1).state_dict(),
                    speed_time_scale=100, fail_decay_scale=20), checkpoint)
    replay = ReplayWindow(2, replay_round_decay=1., policy_window_rounds=window)
    original = PolicyValue.losses
    seen = []

    def observe(self, obs, legal, pi, targets, s_weights):
        expected = torch.where(obs[:, 0] < 20, targets[:, 1], 1.)
        torch.testing.assert_close(s_weights, expected)
        seen.extend(zip(obs[:, 0].tolist(), pi.tolist(), targets.tolist()))
        return original(self, obs, legal, pi, targets, s_weights)

    monkeypatch.setattr(PolicyValue, "losses", observe)
    for step in range(1, 4):
        folder = tmp_path / str(step)
        folder.mkdir()
        dead = step == 1
        summary = dict(version="fixture", stage="collect", duration_s=3.5 if dead else 4.,
                       c=1, parent_hash=sha256(checkpoint),
                       outcome=dict(reason="DeadEnd" if dead else "Arrived", arrived=not dead, hard=False))
        (folder / "summary.json").write_text(json.dumps(summary))
        with (folder / "decisions.jsonl").open("w") as stream:
            for i in range(8):
                terminal = dead and i == 7
                row = dict(obs=[step * 10 + i], legal=[True]*15, applied=not terminal,
                           elapsed_s=i/2, action=None if terminal else step, dead_end=terminal,
                           pi=None if terminal else [float(j == step) for j in range(15)])
                print(json.dumps(row), file=stream)
        seen.clear()
        checkpoint = fit([folder], folder / "update", contract, config,
                         parent=checkpoint, c=1, replay=replay)
        report = json.loads(checkpoint.with_name("training.json").read_text())
        stats = report["replay"]
        assert (report["samples"], report["policy_samples"]) == (8, 7 if dead else 8)
        assert stats["policy_window_rounds"] == window and stats["replay_round_decay"] == 1.
        assert stats["pool_samples"] == min(step, 2) * 8
        assert [s["round"] for s in stats["sources"]] == list(range(max(1, step-1), step+1))
        assert stats["sources"][-1]["parent_hash"] == summary["parent_hash"]
        assert len(seen) == 16 and len(stats["epochs"]) == 2
        for epoch, counts in enumerate(stats["epochs"]):
            rows = seen[epoch*8:(epoch+1)*8]
            assert len({x for x, _, _ in rows}) == counts["samples"] == 8
            assert counts["historical_samples"] == sum(x < step*10 for x, _, _ in rows)
            assert counts["failure_samples"] == sum(x < 20 for x, _, _ in rows)
            assert counts["policy_samples"] == sum(x != 17 and (window is None or x >= step*10)
                                                   for x, _, _ in rows)
        assert {int(x)//10 for x, _, _ in seen} == {step, max(1, step-1)}
        for x, pi, target in seen:
            valid = x != 17 and (window is None or x >= step*10)
            assert sum(pi) == valid
            if valid:
                assert pi[int(x)//10] == 1
            if x < 20:
                assert target == pytest.approx([0., exp(-(3.5 - x%10/2)/20)])
            else:
                assert target == pytest.approx([exp(-(4 - x%10/2)/100), 0.])
    with pytest.raises(ValueError, match="Mixed"):
        replay.append([], contract.version, 0, "wrong-group")


def test_decay_one_preserves_original_draw_and_generator_state():
    from src.j2_mcts_v4_train import ReplayWindow

    replay = ReplayWindow(volume=3, replay_round_decay=1.)
    old = 0
    for step, n in enumerate((3, 7, 2, 5), 1):
        replay.append([torch.arange(n)], "v", .2, str(step))
        actual = torch.Generator().manual_seed(42 + step)
        reference = torch.Generator().manual_seed(42 + step)
        prior = torch.randperm(old, generator=reference)[:2*n]
        expected = torch.cat((prior, torch.arange(old, old+n)))
        expected = expected[torch.randperm(len(expected), generator=reference)]
        assert torch.equal(replay.draw(actual), expected)
        assert torch.equal(actual.get_state(), reference.get_state())
        old += n


def test_decayed_history_caps_early_draws_and_favors_recent_samples():
    from src.j2_mcts_v4_train import ReplayWindow

    def draw(seed):
        pool = ReplayWindow(volume=10, replay_round_decay=.5)
        for step in range(5):
            pool.append([torch.arange(512)], "v", 1, str(step))
        ids = pool.draw(torch.Generator().manual_seed(seed)).tolist()
        # Even though the budget covers all 2048 old rows, their weight sums to 480.
        assert len(ids) == len(set(ids)) == 512 + 480
        assert sorted(i for i in ids if i >= 2048) == list(range(2048, 2560))
        counts = [s["cumulative_draws"] for s in pool.sources]
        assert counts == [sum(i // 512 == r for i in ids) for r in range(5)]
        assert counts[3] > 5 * counts[0]
        return ids

    assert draw(43) == draw(43) != draw(44)


@pytest.mark.parametrize("volume,decay,expected", [(10, .01, 0), (10, .25, 2), (2, .95, 1), (1, .9, 0)])
def test_decayed_history_rounding_and_volume_limit(volume, decay, expected):
    from src.j2_mcts_v4_train import ReplayWindow

    pool = ReplayWindow(volume=volume, replay_round_decay=decay)
    pool.append([torch.arange(10)], "v", 1, "first")
    pool.append([torch.arange(1)], "v", 1, "second")
    ids = pool.draw(torch.Generator().manual_seed(42))
    assert len(ids) == expected + 1 and (ids == 10).sum() == 1


@pytest.mark.parametrize("batch_size", [5, 1])
def test_policy_window_gradients_and_value_only_updates(tmp_path, monkeypatch, batch_size):
    import json
    from types import SimpleNamespace
    from src import j2_mcts_v4_train as train

    contract = SimpleNamespace(version="v", obs_dim=1)
    config = train.FitConfig("Adam", .001, 1, batch_size, (1., 1., 1.), 42)
    replay = train.ReplayWindow(volume=10, replay_round_decay=1., policy_window_rounds=2)
    # Three expired states, one recent state and one new state, all with the same input.
    for n, action in [(3, 1), (1, 0)]:
        pi = torch.zeros(n, 15)
        pi[:, action] = 1.
        replay.append([torch.ones(n, 1), torch.ones(n, 15, dtype=torch.bool), pi,
                       torch.tensor([[1., 0.]]).repeat(n, 1), torch.ones(n), torch.zeros(n, dtype=torch.bool)],
                      "v", .2, "previous")
    parent = tmp_path / "parent"
    parent.write_bytes(b"fixture")
    summary = dict(stage="collect", version="v", c=.2, duration_s=.5, parent_hash=train.sha256(parent),
                   outcome=dict(reason="Arrived", arrived=True, hard=False))
    row = dict(applied=True, elapsed_s=0., obs=[1.], legal=[True]*15, action=0, pi=[1.] + [0.]*14)
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    (tmp_path / "decisions.jsonl").write_text(json.dumps(row))
    model = train.PolicyValue(1)
    monkeypatch.setattr(train, "load_model", lambda *args, **kwargs: model)
    original_step = torch.optim.Adam.step
    value_only = []

    def check_step(optimizer):
        old_policy = model.policy.bias.detach().clone()
        old_value = model.value.bias.detach().clone()
        masked = model.policy.bias.grad is None
        if not masked:
            # Both valid rows select action zero. Their mean gradient equals a single row's.
            with torch.no_grad():
                logits, _ = model(torch.ones(1, 1), torch.ones(1, 15, dtype=torch.bool))
                expected = logits[0].softmax(0)
                expected[0] -= 1.
            torch.testing.assert_close(model.policy.bias.grad, expected)
        original_step(optimizer)
        if masked:
            assert model.policy.weight.grad is None
            assert torch.equal(model.policy.bias, old_policy)
            assert torch.isfinite(model.value.bias).all() and (model.value.bias != old_value).all()
        value_only.append(masked)

    monkeypatch.setattr(torch.optim.Adam, "step", check_step)
    train.fit([tmp_path], tmp_path / "update", contract, config, parent=parent, c=.2, replay=replay)
    assert sum(value_only) == (3 if batch_size == 1 else 0)
    assert replay.history[0][2][:, 1].tolist() == [1., 1., 1.]
    report = json.loads((tmp_path / "update/training.json").read_text())
    assert (report["samples"], report["policy_samples"]) == (1, 1)
    epoch, = report["replay"]["epochs"]
    assert (epoch["samples"], epoch["policy_samples"]) == (5, 2)


def test_full_history_volume_and_seed_rotation():
    from src.j2_mcts_v4 import training_schedule
    from src.j2_mcts_v4_train import ReplayWindow

    seeds = list(range(46101, 46301))
    schedule = training_schedule(seeds, 60, 10, 42)
    assert schedule == training_schedule(seeds, 60, 10, 42)
    assert len(schedule) == 60 and all(len(s) == 10 for s in schedule)
    assert schedule[:20] != schedule[20:40]
    for start in (0, 20, 40):
        assert sorted(s for group in schedule[start:start + 20] for s in group) == seeds
    with pytest.raises(ValueError):
        training_schedule(seeds, 60, 13, 42)
    with pytest.raises(ValueError):
        ReplayWindow(volume=0)
    replay = ReplayWindow(volume=10, replay_round_decay=1., policy_window_rounds=None)
    total = draws = 0
    for step in range(1, 61):
        n = 3 + step % 3
        replay.append([torch.arange(n)], "version", 1, str(step))
        ids = replay.draw(torch.Generator().manual_seed(42 + step)).tolist()
        assert len(ids) == len(set(ids)) == n + min(total, 9 * n)
        assert sorted(i for i in ids if i >= total) == list(range(total, total + n))
        total += n
        draws += len(ids)
    assert len(replay.history) == 60 and sum(s["cumulative_draws"] for s in replay.sources) == draws


def test_deep_search_respects_budget_and_records_selected_paths():
    from src.j2_mcts_v4 import decision_metrics

    config = replace(tree().config, max_depth=20)
    with pytest.raises(ValueError, match="max_depth"):
        replace(config, max_depth=0)
    search = Search(node(1), config)
    for k in range(21):
        ticket = search.reserve(k)
        depth = min(20, k + 1)
        assert len(ticket.path) == depth
        search.complete(k, [5]*depth, child=node(1, str(depth)), value=Value(1, 0))
    assert search.spent == 1150 and search.reserve(21) is None
    result = search.decision()
    assert result["selected_depths"] == result["depths"] and result["depths"][20] == 2
    stats = decision_metrics([dict(result, submitted_wall_s=.1)], vars(config))
    assert stats["max_depth"] == 20 and stats["beyond_12_fraction"] == 1
    assert stats["reached_depth_limit_fraction"] == 1
    assert stats["mean_selected_depth"] == pytest.approx(230/21)


def test_fr_configs_and_default_policy_window():
    import json
    from pathlib import Path
    from src.j2_mcts_v4_train import ReplayWindow

    replay = ReplayWindow(volume=10)
    for step in range(11):
        replay.append([torch.arange(2)], "v", .2, str(step))
    assert replay.policy_start() == 2
    assert (replay.replay_round_decay, replay.policy_window_rounds) == (.9, 10)
    for run in ("smoke", "train", "eval"):
        path = Path(__file__).resolve().parents[1] / "conf" / f"j2-mcts-v4-a-dp-fr-{run}.json"
        spec = json.loads(path.read_text())
        assert {"speed_time_scale", "fail_decay_scale", "reuse_visit_decay", "c"} <= spec["search"].keys()
        from src.j2_mcts_v4_schedule import configure
        search = SearchConfig(**configure(spec)["search"])
        assert search.lc_rollout_macros == 5
        assert (search.c, search.reuse_visit_decay, search.speed_time_scale, search.fail_decay_scale) == (.2, .3, 100, 20)
        if run == "eval":
            assert spec["checkpoint"] == "outputs/train-c0.2/round-300/update/model.pt"
            assert not {"replay_round_decay", "policy_window_rounds"} & spec.keys()
        else:
            assert spec["checkpoint"] == "inputs/new_initial_100s.pt"
            assert spec["replay_volume"] == replay.volume
            if run == "smoke":
                assert spec["replay_round_decay"] == replay.replay_round_decay
                assert spec["policy_window_rounds"] == replay.policy_window_rounds
            else:
                assert spec["replay_round_decay"] ** 5 == pytest.approx(.9)
                assert spec["policy_window_rounds"] == 50


@pytest.mark.parametrize("options,history,valid", [
    ({}, 2, 3),
    (dict(replay_round_decay=.75, policy_window_rounds=1), 2, 1),
    (dict(replay_round_decay=1., policy_window_rounds=None), 3, 4),
])
def test_full_replay_training_with_isolated_validation(tmp_path, monkeypatch, options, history, valid):
    import json
    from pathlib import Path
    from types import SimpleNamespace
    from src import j2_mcts_v4 as entry
    from src.agents.j2_mcts_v4 import PolicyValue

    contract = SimpleNamespace(version="fixture", obs_dim=2)
    monkeypatch.setattr(entry, "contract_for", lambda name: contract)
    initial = tmp_path / "initial.pt"
    torch.save(dict(version="fixture", obs_dim=2, model=PolicyValue(2).state_dict(),
                    speed_time_scale=80, fail_decay_scale=12), initial)
    index = tmp_path / "index.json"
    index.write_text(json.dumps(dict(tier="Medium", files={str(i): {} for i in [1, 2, 3, 22001]})))
    state = dict(seed=4, obs=[1., 0.], legal=[True]*15)
    probes = tmp_path / "fixed.json"
    probes.write_text(json.dumps(dict(version="fixture", states=[
        dict(state, lead_s=1, failed=True), dict(state, lead_s=1, failed=False), dict(state, side=2)])))
    spec = dict(stage="iterate", contract="fixture", seeds=[1, 2], traffic_index=str(index),
                traffic="archive", binary="binary", environments=2, checkpoint=str(initial),
                rounds=4, episodes_per_round=1, replay_volume=10, probes=str(probes),
                **options,
                validation=dict(every=2, seeds=[3]),
                search=dict(vars(tree(c=.2).config), max_depth=20, speed_time_scale=80,
                            fail_decay_scale=12, reuse_visit_decay=.6),
                fit=dict(optimizer="Adam", lr=.0003, epochs=1, batch_size=2, weights=[1., 1., 1.], seed=42))
    for seed in (1, 22001, 99):
        with pytest.raises(ValueError, match="Validation"):
            entry.run(dict(spec, validation=dict(every=1, seeds=[seed])), tmp_path / "bad")
    with pytest.raises(ValueError, match="epochs"):
        entry.run(dict(spec, fit=dict(spec["fit"], epochs=5)), tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    validations = []

    def launch(folder):
        job = json.loads(folder.with_suffix(".json").read_text())
        assert job["search"]["max_depth"] == 20
        assert job["search"] == spec["search"]
        checkpoint = torch.load(job["checkpoint"], weights_only=True)
        assert checkpoint["speed_time_scale"] == 80 and checkpoint["fail_decay_scale"] == 12
        assert entry.sha256(job["checkpoint"]) == job["parent_hash"]
        if job["stage"] == "evaluate":
            assert job["seed"] == 3 and "root_noise" not in job
            assert Path(job["checkpoint"]) == folder.parent.parent / "update/model.pt"
            validations.append(folder.parent.parent.name)
        else:
            assert job["seed"] != 3 and job["stage"] == "collect"
        folder.mkdir()
        summary = dict(stage=job["stage"], seed=job["seed"], version=contract.version, duration_s=.5,
                       parent_hash=job["parent_hash"], c=.2, disposition="Arrived", metrics={"collision_frames": 0},
                       outcome=dict(reason="Arrived", arrived=True, hard=False))
        (folder / "summary.json").write_text(json.dumps(summary))
        row = dict(state, elapsed_s=0., action=1, pi=[0., 1.] + [0.]*13, applied=True, submitted_wall_s=.3,
                   microsteps=5, completed=1, depths={1: 1}, selected_depths={1: 1}, coverage=.5,
                   root_stats={1: {"n": 1}})
        (folder / "decisions.jsonl").write_text(json.dumps(row))

    monkeypatch.setattr(entry, "launch", launch)
    entry.run(spec, tmp_path / "run")
    assert validations == ["round-2", "round-4"]
    timing = json.loads((tmp_path / "run/timing.json").read_text())
    assert len(timing["rounds"]) == 4 and len(timing["validation"]) == 2
    assert all(r["collect_s"] >= 0 and r["fit_and_save_s"] >= 0 for r in timing["rounds"])
    assert all(v["wall_s"] >= 0 for v in timing["validation"])
    total = 0
    for i in range(1, 5):
        rd = tmp_path / f"run/round-{i}"
        record = json.loads((rd / "update/training.json").read_text())
        assert record["gradient_steps"] == "auto"
        assert record["updates"] == sum(e["updates"] for e in record["replay"]["epochs"])
        total += record["updates"]
        assert record["cumulative_updates"] == total == timing["rounds"][i-1]["cumulative_updates"]
        comparison = record["next_batch"]
        assert comparison["after_hash"] == record["parent_hash"]
        assert len(comparison["after"]["episodes"]) == 1
        if i == 1:
            assert comparison["before"] is None and comparison["delta"] is None
        else:
            assert comparison["before_hash"] == previous["parent_hash"]
            assert comparison["after_hash"] == previous["model_hash"]
            for key in ("policy_kl", "success_mse", "failure_mse"):
                assert comparison["delta"][key] == pytest.approx(
                    comparison["after"]["mean"][key] - comparison["before"]["mean"][key])
        previous = record
    assert total == timing["cumulative_updates"]
    update = tmp_path / "run/round-4/update"
    recorded = json.loads((tmp_path / "run/manifest.json").read_text())["spec"]
    assert recorded["search"] == spec["search"]
    training = json.loads((update / "training.json").read_text())
    assert (training["speed_time_scale"], training["fail_decay_scale"], training["c"]) == (80, 12, .2)
    stats = training["replay"]
    for key, default in (("replay_round_decay", .9), ("policy_window_rounds", 10)):
        assert recorded[key] == stats[key] == options.get(key, default)
    assert stats["pool_samples"] == 4
    epoch, = stats["epochs"]
    assert epoch["historical_samples"] == history
    assert epoch["policy_samples"] == valid
    if history == 3:
        assert [s["cumulative_draws"] for s in stats["sources"]] == [4, 3, 2, 1]
    report = json.loads((update / "probes.json").read_text())["current"]
    assert report["risk"][0]["f_auroc"] == .5 and len(report["lateral"]) == 1
    assert report["kl_previous_to_current"] is not None
    assert json.loads((update.parent / "validation/results.json").read_text())["lateral_visit_fraction"] == 1


def test_j2_live_observation_and_mask_are_read_only(monkeypatch):
    from types import SimpleNamespace as NS
    from src.envs.j2_common import EGO_ROUTE, FROZEN_NET
    from src.envs.observation import RouteGoal
    from src.envs.route_lane_plan import RouteLaneNetwork
    from src.envs.stalled import StalledDetector
    from src.j2_mcts_v4 import contract_for
    from src import j2_mcts_v4_contract as plugin, j2_mcts_v4_runtime as runtime

    network = RouteLaneNetwork(FROZEN_NET)
    plan = network.plan(EGO_ROUTE, "passenger")
    detector = StalledDetector(3.)
    detector.clear_progress.extend([.5] * 80)
    detector.pending_progress.append(7.)
    detector.block_started = 0.
    ctl = NS(request=None, physical_request=None, request_phase="none", physical_phase="idle",
             lateral_position=0., lateral_speed=0., remaining_nominal_time=None, recovery_ready=False,
             road="E77", lateral_decision_due=True)
    vehicle = NS(getAngle=lambda _: 0., getIDList=lambda: ("ego", "front", "other", "teleport"),
                 getPosition=lambda key: {"other": (-2., 10.)}[key], getLaneIndex=lambda _: 1,
                 getRoadID=lambda _: "E77", getSpeed=lambda _: 16.)
    env = NS(control_state=lambda _: ctl, world=NS(conn=NS(vehicle=vehicle)), active_steps={"ego": 500},
             max_active_steps=2500, stall_detectors={"ego": detector}, _route_lane_position=lambda _: (3, 0),
             route_lane_plans={"ego": plan}, route_goals={"ego": RouteGoal("D3", 50.)}, lane_network=network)
    ego = dict(min_lane_changes_signed=0, lane_position_m=100., speed_mps=10., lane=0, road="E77",
               lane_id="E77_0", route_index=3, xy_m=(0., 0.), acceleration_mps2=-2.)
    front = dict(vehicle_id="front", net_gap_m=20., relative_speed_mps=-3.)
    lanes = dict(current=dict(front=[front], rear=[]), left=dict(front=[], rear=[]),
                 right=dict(front=None, rear=None))
    monkeypatch.setattr(plugin, "sample", lambda _: dict(ego=ego, lanes=lanes, teleports=["teleport"]))
    monkeypatch.setattr(runtime, "root_state", lambda _: "same")
    contract = contract_for("src.j2_mcts_v4_contract")
    state = runtime.capture(env, contract)
    assert state == runtime.capture(env, contract)
    assert len(state.obs) == contract.obs_dim == 204
    assert state.obs[15:21] == pytest.approx((.2, -.1, 1., 0., 0., 0.))
    assert state.obs[27:33] == (0., 0., -1.) * 2
    assert state.obs[33:38] == pytest.approx((.2, .1, .2, .2, 1.))
    assert not any(state.obs[38:183])
    assert state.obs[183:198] == state.legal == (True, False, True) * 5
    split_distance = float(network.lanes["E77"][0]["length"]) - 100.
    assert state.obs[198:] == pytest.approx((-.4, split_distance / 1000, .8, .8, .4, 1.))
    assert detector.pending_progress == [7.] and len(detector.clear_progress) == 80


@pytest.mark.parametrize("reason,arrived,hard", [
    ("Arrived", True, False), ("Collision", False, True), ("Emergency Braking", False, True),
    ("Missed Exit", False, True), ("Timeout", False, False), ("Stalled", False, False),
])
def test_j2_task_outcomes_take_precedence_over_boundary_check(reason, arrived, hard):
    from src.j2_mcts_v4_contract import contract
    from src.j2_mcts_v4_runtime import adjudicate

    end = adjudicate(None, {"reason": reason}, contract)
    assert end == Outcome(reason, arrived, hard)
    assert end.value == (Value(1, 0) if arrived else Value(0, 1))


def test_branch_exit_is_terminal_on_the_causing_edge(monkeypatch):
    from types import SimpleNamespace as NS
    from src import j2_mcts_v4_runtime as runtime
    from src.j2_mcts_v4_contract import contract

    env = NS(missed=False, has_pre_action_missed_exit=lambda: env.missed)

    def advance(*args):
        assert not env.missed
        env.missed = True
        return 5, None

    monkeypatch.setattr(runtime, "legal_actions", lambda _: runtime.ACTION_ORDER)
    monkeypatch.setattr(runtime, "advance_macro", advance)
    monkeypatch.setattr(runtime, "capture", lambda *_: pytest.fail("terminal leaf must not be evaluated"))
    result = runtime.simulate(NS(env=env), (0, 1), contract)
    assert result.steps == [5] and result.outcome == Outcome("Missed Exit", False, True) and result.leaf is None
    s = tree(size=1)
    s.reserve(0)
    s.complete(0, result.steps, outcome=result.outcome)
    assert s.decision()["action"] is None
    with pytest.raises(RuntimeError, match="Unclassified"):
        runtime.adjudicate(env, {"reason": "UnknownRemoval"}, contract)


def test_already_missed_exit_precedes_first_search(monkeypatch, tmp_path):
    from io import StringIO
    from types import SimpleNamespace as NS
    from src import j2_mcts_v4 as entry
    from src.j2_mcts_v4_contract import contract

    env = NS(j2_world=NS(runtime={}), controllers={"ego": NS(execution=NS(_episode_id="id"))},
             has_pre_action_missed_exit=lambda: True)
    monkeypatch.setattr(entry, "episode_writers", lambda _: ())
    monkeypatch.setattr(entry, "inference", lambda *a: pytest.fail("cannot search a terminal root"))
    stream = StringIO()
    result = entry.drive(NS(env=env), tmp_path, contract, dict(stage="collect"), tree().config, stream, None)
    assert result["outcome"] == dict(reason="Missed Exit", arrived=False, hard=True)
    assert result["duration_s"] == 0 and stream.getvalue() == ""


@pytest.mark.parametrize("stage", ["collect", "expert"])
def test_exit_at_macro_boundary_preserves_labels_without_extra_action(monkeypatch, tmp_path, stage):
    from contextlib import nullcontext
    import json
    from types import SimpleNamespace as NS
    from src import j2_mcts_v4 as entry
    from src.j2_mcts_v4_contract import contract
    from src.j2_mcts_v4_runtime import State
    from src.j2_mcts_v4_train import examples

    env = NS(j2_world=NS(runtime={}), controllers={"ego": NS(execution=NS(_episode_id="id"))},
             active_steps={"ego": 0}, world=NS(conn=NS(simulation=NS(getTime=lambda: 100.5))))
    env.has_pre_action_missed_exit = lambda: env.active_steps["ego"] == 5
    job = dict(stage=stage, expert=str(tmp_path), seed=44, checkpoint="test",
               root_noise={}, training_seed=42, round=1)
    marker = dict(step=5, applied=True, fallback="terminal_before_decision",
                  terminal=dict(before_action=True, effective_time=100.5, reason="Missed Exit"))

    def teacher(*args):
        yield dict(step=0, selected=entry.ACTION_ORDER[0], terminal=None,
                   backup_safety=dict(selected_status=entry.FEASIBLE))
        yield marker

    def advance(*args, **kwargs):
        assert env.active_steps["ego"] == 0
        env._action_submitted("ego")
        env.active_steps["ego"] += 5
        return 5, None

    monkeypatch.setattr(entry, "teacher_actions", teacher)
    monkeypatch.setattr(entry, "advance_macro", advance)
    monkeypatch.setattr(entry, "episode_writers", lambda _: ())
    monkeypatch.setattr(entry, "inference", lambda *a: nullcontext(None))
    monkeypatch.setattr(entry, "Branches", lambda *a: None)
    monkeypatch.setattr(entry, "capture", lambda *a: State("root", (0.,)*204, (True,)*15))
    monkeypatch.setattr(entry, "plan", lambda *a: (dict(action=0, pi=[1.] + [0.]*14), None))
    with (tmp_path / "decisions.jsonl").open("w") as stream:
        result = entry.drive(NS(env=env), tmp_path, contract, job, tree().config, stream, None)
    assert result["disposition"] == "Missed Exit" and result["duration_s"] == .5
    assert result["latency"]["submissions"] == 1
    assert json.loads((tmp_path / "decisions.jsonl").read_text())["boundary_outcome"]["hard"]
    result.update(stage=stage, version=contract.version, parent_hash=None, c=None)
    (tmp_path / "summary.json").write_text(json.dumps(result))
    sample, = examples(tmp_path, contract, stage, None, None)
    assert sample[3] == pytest.approx((0., exp(-.5/20)))
    assert sample[4] == pytest.approx(exp(-.5/20))
    with pytest.raises(ValueError, match="pre-action exit"):
        entry.verify_teacher_end(iter([dict(marker, step=6)]), env, Outcome("Missed Exit", False, True), None)


@pytest.mark.parametrize("c", [0, 1])
def test_parallel_proof_continues_to_root_only_after_last_completion(c):
    s = tree(c=c, size=1)
    s.reserve(0)
    s.complete(0, [5], child=node(2), value=Value(0, 1))
    assert s.reserve(1).actions == (0, 0)
    assert s.reserve(2).actions == (0, 1)
    s.complete(2, [5, 1], outcome=Outcome("Collision", False, True))
    assert not s.root.dead_end and s.pending and not s.reserve(3)
    s.complete(1, [5, 3], outcome=Outcome("Missed Exit", False, True))
    row = s.decision()
    assert row["dead_end"] and row["dead_end_early_stop"]
    assert row["dead_end_nodes"] == row["dead_end_max_propagation_depth"] == 2
    assert row["action"] is row["pi"] is None
    assert not s.reserve(4) and not s.reserved and not s.pending
    assert s.root.edges[0].w == pytest.approx(-c * sum(exp(-t/20) for t in (.5, .6, .8)))


def test_dead_subtree_removed_from_policy_and_future_search():
    s = tree()
    a, b, d = s.root.edges.values()
    a.n, b.n, d.n = 79, 32, 16
    a.child = node()
    a.w = 79.
    assert s.reserve(1).actions == (0, 0)
    s.complete(1, [5, 2], outcome=Outcome("Emergency Braking", False, True))
    row = s.decision()
    assert row["dead_end_removed_visits"] == row["root_stats"][0]["n"] == 80
    assert row["dead_end_root_actions"] == 1 and not row["dead_end"]
    assert row["action"] == 1 and row["pi"][:3] == pytest.approx([0, 2/3, 1/3])
    for search in (s, Search(s.root, s.config)):
        assert {search.reserve(i).actions for i in (2, 3)} == {(1,), (2,)}
        search.cancel_all()


@pytest.mark.parametrize("reason", ["Timeout", "Stalled", "Arrived"])
def test_nonhard_terminal_and_budget_do_not_prove_failure(reason):
    s = tree(size=1, searches=1)
    s.reserve(0)
    s.complete(0, [5], outcome=Outcome(reason, reason == "Arrived", False))
    assert not s.root.dead_end and s.decision()["action"] == 0
    s = tree(size=2, searches=1)
    s.reserve(0)
    s.complete(0, [5], outcome=Outcome("Collision", False, True))
    assert not s.root.dead_end and s.decision()["pi"] is None


@pytest.mark.parametrize("prefix", [0, 1])
def test_dead_end_value_only_final_state(tmp_path, monkeypatch, prefix):
    import json
    from contextlib import nullcontext
    from types import SimpleNamespace as NS
    from src import j2_mcts_v4 as entry
    from src.j2_mcts_v4_runtime import State
    from src.j2_mcts_v4_train import examples

    env = NS(j2_world=NS(runtime={}), controllers={"ego": NS(execution=NS(_episode_id="id"))})
    contract = NS(outcome=lambda *args: None, version="test", obs_dim=1)
    s = tree(size=1)
    s.reserve(0)
    s.complete(0, [1], outcome=Outcome("Collision", False, True))
    rows = iter([dict(action=0, pi=[1.] + [0.]*14)] * prefix + [s.decision()])
    monkeypatch.setattr(entry, "episode_writers", lambda _: ())
    monkeypatch.setattr(entry, "inference", lambda *a: nullcontext(None))
    monkeypatch.setattr(entry, "capture", lambda *a: State("root", (1.,), (True,) + (False,)*14))
    monkeypatch.setattr(entry, "plan", lambda *a: (next(rows), None))

    def advance(*args, **kwargs):
        env._action_submitted("ego")
        return 5, None

    monkeypatch.setattr(entry, "advance_macro", advance)
    job = dict(stage="collect", checkpoint="test", seed=1, training_seed=1, round=1, root_noise={})
    with (tmp_path / "decisions.jsonl").open("w") as stream:
        result = entry.drive(NS(env=env), tmp_path, contract, job, s.config, stream, None)
    assert result["disposition"] == "DeadEnd" and result["latency"]["submissions"] == prefix
    result.update(stage="collect", version="test", parent_hash="p", c=1)
    (tmp_path / "summary.json").write_text(json.dumps(result))
    samples = list(examples(tmp_path, contract, "collect", "p", 1))
    assert [sum(x[2]) for x in samples] == [1.] * prefix + [0.]
    assert samples[-1][3:] == ((0., 1.), 1.)
    if prefix:
        assert samples[0][3] == pytest.approx((0., exp(-.5/20)))
        assert samples[0][4] == pytest.approx(exp(-.5/20))


def test_lc5_250_recipe_and_no_failure_discount():
    import json
    from pathlib import Path
    from src.j2_mcts_v4_train import FitConfig

    conf = Path(__file__).resolve().parents[1] / "conf"
    expert, train = [json.loads((conf / f"j2-mcts-v4-a-lc5-250-{stage}.json").read_text())
                     for stage in ("expert", "train")]
    for spec in (expert, train):
        assert FitConfig(**spec["fit"]).obs198_dropout == .5
        assert spec["search"]["fail_decay_scale"] is None
        assert (spec["search"]["speed_time_scale"], spec["search"]["c"]) == (250, .5)
    assert "checkpoint" not in expert and expert["seeds"] == list(range(48101, 48151))
    assert train["seeds"] == list(range(46101, 46301))
    assert train["validation"] == dict(every=25, seeds=list(range(46401, 46411)))
    assert (train["rounds"], train["episodes_per_round"], train["save_replay"]) == (300, 2, True)
    from src.j2_mcts_v4_schedule import configure
    cfg = SearchConfig(**configure(train)["search"])
    assert (cfg.lc_rollout_macros, cfg.reuse_visit_decay, cfg.searches, cfg.microsteps, cfg.max_depth) == (
        5, .3, 128, 1200, 20)
    search = Search(node(3), cfg)
    for i in range(3):
        assert search.reserve(i).actions == (i,)
    for i, count, leaf in ((1, 25, Value(.8, .3)), (2, 7, Value(0., 1.))):
        search.complete(i, [5], child=node(), value=leaf, rollout_steps=count)
        edge = search.root.edges[i]
        assert edge.sum_f == leaf.failure and not edge.dead_end
        assert edge.q == pytest.approx(leaf.success * exp(-(.5 + count * .1)/250) - .5 * leaf.failure)
    assert search.decision()["lc_rollout_steps"] == {25: 1, 7: 1}


def test_obs198_training_only_does_not_modify_input_or_probes(tmp_path):
    import json
    from src.agents.j2_mcts_v4 import PolicyValue
    from src.j2_mcts_v4_contract import contract
    from src.j2_mcts_v4_train import FitConfig, FixedProbes

    config = FitConfig("Adam", .001, 1, 256, (1, 1, 1), 42)
    for bad in (-.1, 1.01, True, None, float("nan")):
        with pytest.raises(ValueError, match="obs198_dropout"):
            replace(config, obs198_dropout=bad)
    model = PolicyValue(204)
    model.obs198_dropout = .5
    model.mask_rng = torch.Generator().manual_seed(123)
    obs = torch.ones(512, 204)
    legal = torch.ones(512, 15, dtype=torch.bool)
    inputs = []
    model.shared.register_forward_pre_hook(lambda _, args: inputs.append(args[0].clone()))
    model(obs, legal)
    ref = obs.clone()
    ref[torch.rand(512, generator=torch.Generator().manual_seed(123)) < .5, 198] = 0
    assert torch.equal(inputs[0], ref) and obs.eq(1).all()
    assert 0 < model.masked_rows < 512
    state = model.mask_rng.get_state()
    path = tmp_path / "probe.json"
    row = dict(seed=1, obs=obs[0].tolist(), legal=legal[0].tolist(), failed=True, lead_s=1.)
    path.write_text(json.dumps(dict(version=contract.version, states=[row])))
    FixedProbes(path, contract).measure(model)
    assert model.training and torch.equal(inputs[-1], obs[:1])
    model.eval()(obs, legal)
    assert torch.equal(state, model.mask_rng.get_state()) and torch.equal(inputs[-1], obs)


def test_archived_expert_then_iterate_with_raw_replay_and_undiscounted_inference(tmp_path):
    import json
    from src import j2_mcts_v4 as entry
    from src.agents.j2_mcts_v4 import load_model
    from src.j2_mcts_v4_contract import contract

    cfg = entry.FitConfig("SGD", .001, 1, 64, (1, 1, 1), 42, .5)
    archive = tmp_path / "archive"
    folder = archive / "expert" / "1"
    folder.mkdir(parents=True)
    version = contract.version
    entry.atomic_json(archive / "manifest.json", dict(spec=dict(stage="expert", seeds=[1]), version=version,
                      obs_dim=204, actions=entry.ACTION_ORDER, input_hash="test"))
    summary = dict(seed=1, stage="expert", version=version, c=None, parent_hash=None, duration_s=32.,
                   outcome=dict(reason="Collision", arrived=False, hard=True))
    entry.atomic_json(folder / "summary.json", summary)
    row = dict(applied=True, action=0, verified=True, pi=[1.] + [0.]*14, obs=[1.]*204, legal=[True]*15)
    raw = "".join(json.dumps(dict(row, elapsed_s=i*.5)) + "\n" for i in range(64))
    (folder / "decisions.jsonl").write_text(raw)
    scales = dict(speed_time_scale=250, fail_decay_scale=None)
    spec = dict(stage="expert", contract="src.j2_mcts_v4_contract", fit=vars(cfg), seeds=[1],
                expert_archive=str(archive), search=dict(c=.5, **scales))
    entry.run(spec, tmp_path / "warm")
    initial = tmp_path / "warm/initial/model.pt"
    assert json.loads((tmp_path / "warm/manifest.json").read_text())["spec"]["fit"]["obs198_dropout"] == .5
    assert (folder / "decisions.jsonl").read_text() == raw
    with pytest.raises(ValueError, match="fail_decay_scale"):
        load_model(initial, version, 204, expected_fail_decay_scale=20)
    with entry.inference(initial, replace(tree(c=.5).config, **scales), contract) as conn:
        conn.send((1, row["obs"], row["legal"]))
        assert conn.recv()[0][0] == 1
    replay = entry.ReplayWindow(volume=10)
    entry.atomic_json(tmp_path / "summary.json", dict(summary, stage="collect", c=.5,
                                                     parent_hash=entry.sha256(initial)))
    (tmp_path / "decisions.jsonl").write_text(raw)
    ckpt = entry.fit([tmp_path], tmp_path / "update", contract, cfg, parent=initial, c=.5, replay=replay, **scales)
    for step, path in enumerate((initial, ckpt)):
        log = json.loads((path.parent / "training.json").read_text())
        assert log["mask_seed"] == cfg.dropout_seed + step and 0 < log["masked_rows"] < 64
        assert log["model_hash"] == entry.sha256(path)
    replay.save(tmp_path / "replay.pt", entry.sha256(ckpt))
    state = torch.load(tmp_path / "replay.pt", weights_only=True)
    assert state["history"][0][0].eq(1).all() and state["history"][0][4].eq(1).all()
    assert state["objective"] == (version, .5, 250, None)


@pytest.mark.parametrize("env,workers", [(2, 16), (3, 10), (4, 8), (2, 12)])
def test_resource_envelope(env, workers):
    from src.j2_mcts_v4_schedule import configure
    search = vars(replace(tree().config, workers=workers))
    spec = dict(stage="iterate", search=search, environments=env, validation={})
    settings = configure(spec)
    assert settings["concurrent_environments"] == env and settings["async_validation"]
    assert settings["search"] == search and "max_search_workers" not in spec
    assert not configure(dict(spec, async_validation=False))["async_validation"]
    assert not configure(dict(spec, environments=1))["async_validation"]
    with pytest.raises(ValueError, match="max_search_workers"):
        configure(dict(spec, max_search_workers=env * workers - 1))


def test_formal_concurrency_includes_both_budgets():
    from src.j2_mcts_v4_schedule import configure
    spec = dict(stage="evaluate", search={"c": 1})
    result = configure(spec)
    assert result["evaluation_searches"] == [128, 64]
    assert result["parallel_budgets"] and result["concurrent_environments"] == 2
    assert result["search"]["workers"] == 16
    for change in (dict(evaluation_searches=[128, 64, 32]), dict(environments=2),
                   dict(environments=True), dict(environments=0), dict(max_search_workers=31),
                   dict(parallel_budgets=False)):
        with pytest.raises(ValueError):
            configure(dict(spec, **change))


def test_async_development_shares_slots_and_drains():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, Lock
    from src.j2_mcts_v4_schedule import TrainingSchedule
    started, train, finished = Event(), Event(), Event()
    active = set()
    lock = Lock()

    def launch(key):
        with lock:
            active.add(key)
            assert len(active) <= 2
        if key == "dev":
            started.set()
            assert train.wait(5)
            finished.set()
        else:
            train.set()
        with lock:
            active.remove(key)

    def collect(job, folder, seeds, index, environments, run_episode):
        assert environments == 1 and job == {"checkpoint": "frozen"}
        run_episode("dev")

    with TrainingSchedule(dict(environments=2, async_validation=True), launch) as tasks:
        tasks.validate(collect, {"checkpoint": "frozen"}, None, [3], {})
        assert started.wait(5)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(tasks.episode, ["train", "branch"]))
    assert finished.is_set() and not active


def test_validation_and_budget_failures_propagate(tmp_path):
    from src.j2_mcts_v4_schedule import TrainingSchedule, evaluate

    def fail(*args, **kwargs):
        raise RuntimeError("failed episode")

    with pytest.raises(RuntimeError, match="failed episode"):
        with TrainingSchedule(dict(environments=2, async_validation=True), fail) as tasks:
            tasks.validate(fail, {}, None, [], {})
    with pytest.raises(RuntimeError, match="failed episode"):
        evaluate(fail, fail, dict(search={}), dict(environments=1, seeds=[1]), tmp_path, {})
    assert not (tmp_path / "timing.json").exists()


def test_published_pairs_keep_model_settings_and_holdout():
    import json
    from pathlib import Path
    from src.j2_mcts_v4_schedule import configure

    recipes = list((Path(__file__).resolve().parents[1] / "conf").glob("j2-mcts-v4-*-train.json"))
    assert recipes
    for path in recipes:
        formal = path.with_name(path.name.replace("-train.json", "-eval.json"))
        train, evaluation = [configure(json.loads(p.read_text())) for p in (path, formal)]
        assert train["stage"] == "iterate" and evaluation["stage"] == "evaluate"
        assert train["search"] == evaluation["search"]
        cfg = SearchConfig(**train["search"])
        assert (cfg.searches, cfg.microsteps, cfg.max_depth, cfg.workers) == (128, 1200, 20, 16)
        assert train["environments"] == evaluation["concurrent_environments"] == 2
        assert train["async_validation"] and len(train["checkpoint_hash"]) == 64
        assert train["seeds"] == list(range(46101, 46301))
        assert train["validation"] == dict(every=25, seeds=list(range(46401, 46411)))
        assert train["episodes_per_round"] == 2 and train["gradient_steps"] == "auto"
        assert train["rounds"] == 300
        assert train["fit"]["epochs"] == 1 and train["fit"]["batch_size"] == 256
        assert train["fit"]["optimizer"] == "Adam" and train["fit"]["lr"] == .0003
        from src.j2_mcts_v4 import training_schedule
        seeds = train["seeds"]
        new = training_schedule(seeds, train["rounds"], train["episodes_per_round"], train["fit"]["seed"])
        old = training_schedule(seeds, 60, 10, train["fit"]["seed"])
        assert [x for batch in new for x in batch] == [x for batch in old for x in batch]
        assert train["replay_volume"] == 10
        assert train["policy_window_rounds"] * train["episodes_per_round"] == 100
        assert train["replay_round_decay"] ** 5 == pytest.approx(.9)
        assert evaluation["checkpoint"].endswith(f"/round-{train['rounds']}/update/model.pt")
        assert evaluation["seeds"] == list(range(22001, 22051))
        assert evaluation["evaluation_searches"] == [128, 64]


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, None, "2"])
def test_gradient_steps_rejects_invalid_budget(bad):
    from src.j2_mcts_v4_schedule import configure

    with pytest.raises(ValueError, match="gradient_steps"):
        configure(dict(stage="iterate", gradient_steps=bad, fit=dict(epochs=1)))


def test_fixed_steps_and_fresh_batch_scoring(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from src.agents.j2_mcts_v4 import PolicyValue
    from src.experiment_tracking import sha256
    from src.j2_mcts_v4_schedule import configure
    from src.j2_mcts_v4_train import FitConfig, ReplayWindow, fit

    with pytest.raises(ValueError, match="gradient_steps"):
        configure(dict(stage="evaluate", gradient_steps=2))
    with pytest.raises(ValueError, match="epochs"):
        configure(dict(stage="iterate", gradient_steps=2, fit=dict(epochs=2)))
    cfg = configure(dict(stage="iterate", gradient_steps=3, fit=dict(epochs=1)))
    assert cfg["gradient_steps"] == 3
    contract = SimpleNamespace(version="test", obs_dim=2)
    path = tmp_path / "init.pt"
    torch.save(dict(model=PolicyValue(2).state_dict(), version="test", obs_dim=2,
                    speed_time_scale=100., fail_decay_scale=20.), path)
    replay = ReplayWindow(volume=10)
    config = FitConfig("Adam", .0003, 1, 2, (1., 1., 1.), 42)
    original = torch.optim.Adam.step
    steps = []

    def step(self, *args, **kwargs):
        steps.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, "step", step)
    for i, budget in enumerate([3, 1], 1):
        folder = tmp_path / str(i)
        folder.mkdir()
        summary = dict(stage="collect", seed=i, version="test", duration_s=1.,
                       parent_hash=sha256(path), c=1, outcome=dict(reason="Arrived", arrived=True, hard=False))
        (folder / "summary.json").write_text(json.dumps(summary))
        row = dict(obs=[1., 0.], legal=[True]*15, pi=[1.] + [0.]*14, applied=True, action=0)
        (folder / "decisions.jsonl").write_text("\n".join(json.dumps(dict(row, elapsed_s=t)) for t in [0., .5]))
        path = fit([folder], folder / "update", contract, config, parent=path, c=1, replay=replay,
                   gradient_steps=budget)
        report = json.loads(path.with_name("training.json").read_text())
        epoch, = report["replay"]["epochs"]
        assert report["updates"] == budget == epoch["updates"]
        assert report["cumulative_updates"] == len(steps)
        assert epoch["new_samples"] == epoch["samples"] == budget * 2
        assert sum(s["cumulative_draws"] for s in replay.sources) == len(steps) * 2
        score = report["next_batch"]
        assert score["after"]["episodes"][0]["seed"] == i
        if i == 1:
            initial = score["after"]["mean"]
        else:
            assert score["before"]["mean"] == initial
            assert score["after"]["mean"] != initial
    assert steps[0] is steps[2] and steps[2] is not steps[3]


def test_frequency_replay_window_and_repeated_draw_counts():
    from src.j2_mcts_v4_train import ReplayWindow

    pool = ReplayWindow(volume=10, replay_round_decay=.9 ** .2, policy_window_rounds=50)
    for i in range(51):
        pool.append([torch.arange(2)], "v", 1, str(i))
    assert pool.policy_start() == 2
    rng = torch.Generator().manual_seed(43)
    limited = pool.draw(rng, sample_count=2)
    assert sorted(limited.tolist()) == [100, 101]
    extended = pool.draw(rng, sample_count=47)
    assert len(extended) == 47
    counts = torch.bincount(torch.cat((limited, extended)), minlength=102)
    assert [s["cumulative_draws"] for s in pool.sources] == counts.reshape(51, 2).sum(1).tolist()
