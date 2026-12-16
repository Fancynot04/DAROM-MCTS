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


def test_return_keeps_failure_undiscounted():
    assert Value(1., 0.).earlier(80).success == pytest.approx(.726149)
    for c in (0, 1):
        assert Value(0., 1.).earlier(80).score(c) == -c
        assert Value(.5, .2).earlier(.3).score(c) == pytest.approx(.5 * exp(-.3/250) - c * .2)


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


def test_deeper_failure_with_unvisited_sibling_keeps_ancestor():
    s = tree(size=1)
    s.reserve(1)
    child = node(2)
    s.complete(1, [5], child=child, value=Value(.8, .1))
    assert s.reserve(2).actions == (0, 0)
    s.complete(2, [5, 2], outcome=Outcome("collision", False, True))
    assert s.decision()["action"] == 0
    assert child.edges[0].terminal.hard
    assert s.root.edges[0].w == pytest.approx(.8 * exp(-.5/250) - .1 - 1)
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
    assert s.root.edges[0].q == pytest.approx(exp(-.3/250))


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
    root.edges[1].child = node(2)
    root.edges[1].n = 1
    root.edges[1].w = .1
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
    row, child = runtime.plan(state, root, tree().config, branches, root_noise=noise)
    assert draws == [root] and row["reused"] and child is root.edges[1].child
    assert row["root_stats"][1]["search_prior"] == 1.
    assert row["root_stats"][1]["prior"] == root.edges[1].prior == .5
    assert root.edges[1].n == 1 and root.edges[1].w == .1
    assert Search(root, tree().config).reserve(1).actions == (0,)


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
    assert data[0][-1] == pytest.approx((exp(-80/250), 0))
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


def test_value_only_gradient_with_mask():
    from src.agents.j2_mcts_v4 import PolicyValue

    model = PolicyValue(3)
    masks = torch.eye(2, 15, dtype=torch.bool)
    terms = model.losses(torch.zeros(2, 3), masks, torch.zeros(2, 15), torch.zeros(2, 2))
    sum(terms).backward()
    assert terms[0] == 0 and not model.policy.weight.grad.any()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("mode", ["puct", "halving"])
def test_async_tree_with_out_of_order_results_and_real_batches(tmp_path, mode):
    from dataclasses import replace
    import os
    from types import SimpleNamespace
    from src.agents.j2_mcts_v4 import PolicyValue
    from src.j2_mcts_v4_runtime import Simulation, State, inference, plan

    class FakeBranches:
        def __init__(self, conn):
            self.model = conn
            self.jobs = {}
            self.started = self.reaped = self.peak_inflight = 0

        def dispatch(self, key, actions, macros, verify):
            r, w = os.pipe()
            os.close(w)
            self.jobs[r] = key, actions, macros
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
    torch.save(dict(model=PolicyValue(2).state_dict(), version="fake", obs_dim=2), path)
    config = tree(steps=120, searches=32).config
    if mode == "halving":
        config = replace(config, root_mode=mode, verify_fraction=.4, microsteps=1200,
                         searches=128, q_shrinkage=4., policy_target="completed_q", lc_rollout_macros=5)
    with inference(path, config, contract) as conn:
        branches = FakeBranches(conn)
        row, child = plan(State("root", (1., 0.), (True,)*15), None, config, branches)
    assert row["completed"] == row["forks"] == sum(row["visits"])
    assert 0 < row["microsteps"] <= config.microsteps and row["peak_inflight"] <= config.workers
    if mode == "halving":
        assert row["lc_rollouts"] == 10
        assert row["microsteps"] == 250 + sum(5*d*n for d, n in row["depths"].items())
        assert row["phases"][-1]["verify"] and child.value is not None
        assert sum(row["pi"]) == pytest.approx(1.)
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


@pytest.mark.parametrize("c", [1, 0])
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
        assert job["search"] == dict(spec["search"], searches=limit)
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
    spec = dict(stage="evaluate", contract="fixture", seeds=[10, 20], traffic_index=str(fixture),
                traffic="archive", binary="binary", environments=1, checkpoint=str(checkpoint),
                search=entry.asdict(tree(c=c).config))
    entry.run(spec, tmp_path / "run")
    limits = [128, 64]
    assert sorted(calls) == sorted((limit, seed, entry.sha256(checkpoint)) for limit in limits for seed in (10, 20))
    assert not (tmp_path / "run/search-32").exists()
    timing = json.loads((tmp_path / "run/timing.json").read_text())
    assert timing["searches"] == limits and timing["wall_s"] > 0 and timing["episodes_per_budget"] == 2
    assert timing["parent_hash"] == entry.sha256(checkpoint)
    assert spec["search"]["searches"] == 128
    assert json.loads((tmp_path / "run/manifest.json").read_text())["spec"]["evaluation_searches"] == limits
    for limit in limits:
        report = json.loads((tmp_path / f"run/search-{limit}/results.json").read_text())
        assert report["search"]["searches"] == limit and report["search"]["c"] == c
        assert report["mean_completed_searches"] == (limit * 2.5) / 3
        assert report["mean_microsteps"] == (limit * 10 + 1200) / 3
        assert report["reached_search_limit_fraction"] == 2 / 3
        assert report["latency"] == dict(submissions=3, p50_s=.5, p95_s=.501, p99_s=.501, max_s=.501,
                                         within_500ms_fraction=2/3, over_500ms=1, over_500ms_fraction=1/3)
    with pytest.raises(ValueError, match="only supported"):
        entry.run(dict(spec, root_noise=dict(epsilon=.15, alpha=.3)), tmp_path / "bad")
    with pytest.raises(ValueError, match="128"):
        entry.run(dict(spec, search=dict(spec["search"], searches=64)), tmp_path / "sweep")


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
    assert len(draws) == 2 and draws[0] != draws[1]


@pytest.mark.parametrize("invalid", [0, -1, 1.5, True, "10"])
def test_invalid_replay_window(invalid):
    from src.j2_mcts_v4_train import ReplayWindow
    with pytest.raises(ValueError, match="replay_rounds"):
        ReplayWindow(invalid)


def test_iteration_replay_keeps_joint_targets_and_fixed_training_budget(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from src.agents.j2_mcts_v4 import PolicyValue
    from src.experiment_tracking import sha256
    from src.j2_mcts_v4_train import FitConfig, ReplayWindow, fit

    contract = SimpleNamespace(version="fixture", obs_dim=1)
    config = FitConfig("SGD", .001, 2, 3, (1., 1., 1.), 42)
    checkpoint = tmp_path / "initial.pt"
    torch.save(dict(version="fixture", obs_dim=1, model=PolicyValue(1).state_dict()), checkpoint)
    replay = ReplayWindow(2)
    original = PolicyValue.losses
    seen = []

    def observe(self, obs, legal, pi, targets):
        seen.extend(zip(obs[:, 0].tolist(), pi.tolist(), targets.tolist()))
        return original(self, obs, legal, pi, targets)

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
        assert stats["pool_samples"] == min(step, 2) * 8
        assert [s["round"] for s in stats["sources"]] == list(range(max(1, step-1), step+1))
        assert stats["sources"][-1]["parent_hash"] == summary["parent_hash"]
        assert len(seen) == 16 and len(stats["epochs"]) == 2
        for epoch, counts in enumerate(stats["epochs"]):
            rows = seen[epoch*8:(epoch+1)*8]
            assert len({x for x, _, _ in rows}) == counts["samples"] == 8
            assert counts["historical_samples"] == sum(x < step*10 for x, _, _ in rows)
            assert counts["failure_samples"] == sum(x < 20 for x, _, _ in rows)
            assert counts["policy_samples"] == sum(x != 17 for x, _, _ in rows)
        assert {int(x)//10 for x, _, _ in seen} == {step, max(1, step-1)}
        for x, pi, target in seen:
            assert sum(pi) == (x != 17)
            if x != 17:
                assert pi[int(x)//10] == 1
            if x < 20:
                assert target == [0., 1.]
            else:
                assert target == pytest.approx([exp(-(4 - x%10/2)/250), 0.])
    with pytest.raises(ValueError, match="Mixed"):
        replay.append([], contract.version, 0, "wrong-group")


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
    replay = ReplayWindow(volume=10)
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
    from dataclasses import replace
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


def test_full_replay_training_with_isolated_validation(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from types import SimpleNamespace
    from src import j2_mcts_v4 as entry
    from src.agents.j2_mcts_v4 import PolicyValue

    contract = SimpleNamespace(version="fixture", obs_dim=2)
    monkeypatch.setattr(entry, "contract_for", lambda name: contract)
    initial = tmp_path / "initial.pt"
    torch.save(dict(version="fixture", obs_dim=2, model=PolicyValue(2).state_dict()), initial)
    index = tmp_path / "index.json"
    index.write_text(json.dumps(dict(tier="Medium", files={str(i): {} for i in [1, 2, 3, 22001]})))
    state = dict(seed=4, obs=[1., 0.], legal=[True]*15)
    probes = tmp_path / "fixed.json"
    probes.write_text(json.dumps(dict(version="fixture", states=[
        dict(state, lead_s=1, failed=True), dict(state, lead_s=1, failed=False), dict(state, side=2)])))
    spec = dict(stage="iterate", contract="fixture", seeds=[1, 2], traffic_index=str(index),
                traffic="archive", binary="binary", environments=2, checkpoint=str(initial),
                rounds=4, episodes_per_round=1, replay_volume=10, probes=str(probes),
                validation=dict(every=2, seeds=[3]), search=dict(vars(tree().config), max_depth=20),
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
        assert entry.sha256(job["checkpoint"]) == job["parent_hash"]
        if job["stage"] == "evaluate":
            assert job["seed"] == 3 and "root_noise" not in job
            assert Path(job["checkpoint"]) == folder.parent.parent / "update/model.pt"
            validations.append(folder.parent.parent.name)
        else:
            assert job["seed"] != 3 and job["stage"] == "collect"
        folder.mkdir()
        summary = dict(stage=job["stage"], seed=job["seed"], version=contract.version, duration_s=.5,
                       parent_hash=job["parent_hash"], c=1, disposition="Arrived", metrics={"collision_frames": 0},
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
    stats = json.loads((update / "training.json").read_text())["replay"]
    assert stats["pool_samples"] == 4 and stats["epochs"][0]["historical_samples"] == 3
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
    steps, end, leaf = result.steps, result.outcome, result.leaf
    assert steps == [5] and end == Outcome("Missed Exit", False, True) and leaf is None
    s = tree(size=1)
    s.reserve(0)
    s.complete(0, steps, outcome=end)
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
    assert sample[-1] == (0., 1.)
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
    assert s.root.edges[0].w == -3 * c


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
    assert all(x[3] == (0., 1.) for x in samples)


def scored_tree(size=3, **kwargs):
    from dataclasses import replace
    root = node(size)
    root.value = Value(.6, .1)
    config = replace(tree().config, **dict({"root_mode": "halving"}, **kwargs))
    return Search(root, config)


def test_score_changes_decision_and_shrinkage_keeps_raw_q():
    s = scored_tree(2, root_mode="score")
    a, b = s.root.edges.values()
    a.n, a.w, a.prior = 20, 10., .9
    b.n, b.w, b.prior = 1, .6, .1
    assert Search(s.root, tree().config).decision()["action"] == 0
    assert s.decision()["action"] == 1
    row = Search(s.root, scored_tree(root_mode="score", q_shrinkage=4).config).decision()
    assert row["mixed_value"] == pytest.approx((.5 + 21*.51)/22)
    assert row["action"] == 0 and b.q == .6
    assert row["root_stats"][1]["inherited"] == 1 and row["root_stats"][1]["new"] == 0


def test_completed_policy_excludes_proofs_and_noise_but_keeps_unvisited():
    s = scored_tree(4, policy_target="completed_q", c_scale=.1)
    a, b, unseen, dead = s.root.edges.values()
    a.n, a.w, b.n, b.w = 3, 1.5, 1, .4
    dead.n, dead.w, dead.terminal = 50, 50., Outcome("collision", False, True)
    row = s.decision()
    assert row["mixed_value"] == pytest.approx((.5 + 4*.45)/5)
    assert row["action"] == 0 and row["pi"][2] > 0
    assert sum(row["pi"]) == pytest.approx(1.) and not any(row["pi"][3:])
    s.gumbel = {1: 10., 2: 100., 3: 200.}
    assert s.decision()["action"] == 1 and s.decision()["pi"] == row["pi"]
    assert s.decision()["root_stats"][3]["rejected"] and unseen.n == 0


def test_gumbel_draws_repeat_and_leave_priors_alone():
    from src.j2_mcts_v4 import training_noise
    job = dict(stage="collect", seed=1, training_seed=42, round=2,
               search={"root_mode": "halving"}, root_noise={"gumbel_scale": 1.})
    draw, root = training_noise(job), node()
    first = draw(root)
    assert first == training_noise(job)(root) and first != draw(root)
    assert root.edges[0].prior == 1. and training_noise(dict(job, stage="evaluate")) is None


@pytest.mark.parametrize("size,steps,limit", [(15, 1200, 128), (3, 5, 8), (4, 450, 2), (1, 78, 10)])
def test_halving_budgets_and_no_repeat_inflight(size, steps, limit):
    s = scored_tree(size, microsteps=steps, searches=limit, max_depth=20, verify_fraction=.4)
    key = 0
    while True:
        while s.reserve(key):
            key += 1
            assert s.spent + s.reserved <= steps and s.completed + len(s.pending) <= limit
            assert len({t.actions for t in s.pending.values()}) == len(s.pending)
        if not s.pending:
            break
        for k, t in reversed(list(s.pending.items())):
            s.complete(k, [5]*len(t.path), child=node(10, str(t.actions)), value=Value(.6, .1))
    row = s.decision()
    assert row["action"] is not None and row["microsteps"] <= steps
    assert row["completed"] <= limit and not row["dead_end"]
    if size == 15:
        assert [len(p["actions"]) for p in row["phases"]] == [15, 8, 4, 2]
        assert row["phases"][-1]["start_steps"] <= 720
        assert row["phases"][-1]["verify"] and max(row["selected_depths"]) >= 7
        assert row["coverage"] == 1. and row["action"] in row["finalists"]


def test_proven_finalists_reopen_eliminated_actions():
    s = scored_tree(4, searches=8, microsteps=200, verify_fraction=.4)
    for i in range(4):
        assert s.reserve(i).actions == (i,)
    for i in (3, 1, 2):
        s.complete(i, [5], child=node(), value=Value(.5, .1))
    assert s.reserve(4) is None  # Wait for the barrier.
    s.complete(0, [5], child=node(), value=Value(.5, .1))
    assert s.reserve(4).actions == (0, 0)
    assert s.reserve(5).actions == (1, 0)
    for i in (4, 5):
        s.complete(i, [5, 2], outcome=Outcome("collision", False, True))
    assert not s.root.dead_end and s.decision()["action"] == 2
    assert s.reserve(6).actions == (2, 0)
    assert s.reserve(7).actions == (3, 0)
    for i in (6, 7):
        s.complete(i, [5, 3], outcome=Outcome("collision", False, True))
    assert s.root.dead_end and s.decision()["action"] is s.decision()["pi"] is None


def test_frozen_comparison_separates_cohorts_and_matches_arrivals(tmp_path, monkeypatch):
    import json
    import src.j2_mcts_v4 as entry
    index = tmp_path / "traffic.json"
    index.write_text(json.dumps({"tier": "Medium", "files": {"10": {}, "20": {}}}))
    checkpoint = tmp_path / "model"
    checkpoint.write_bytes(b"frozen")
    calls = []

    def launch(folder):
        job = json.loads(folder.with_suffix(".json").read_text())
        arm = folder.parent.name
        assert job["stage"] == "evaluate" and entry.training_noise(job) is None
        assert job["parent_hash"] == entry.sha256(checkpoint)
        cfg = SearchConfig(**job["search"])
        assert cfg.verify_fraction == (.4 if arm in "DE" else 0.)
        assert cfg.q_shrinkage == (4 if arm == "E" else 0.)
        calls.append((job["seed"], arm))
        folder.mkdir()
        arrived = job["seed"] == 20 or arm == "E"
        entry.atomic_json(folder / "summary.json", dict(seed=job["seed"], outcome=dict(arrived=arrived),
                          duration_s=8 if arm == "E" else 9, disposition="Arrived" if arrived else "DeadEnd",
                          metrics=dict(collision_frames=0, requested=3, submitted=2, physical_completed=1)))
        row = dict(applied=True, elapsed_s=5, action=0, completed=1, microsteps=5, submitted_wall_s=.1,
                   depths={1: 1}, selected_depths={1: 1}, root_stats={0: dict(n=1, q=.3, rejected=False)})
        (folder / "decisions.jsonl").write_text(json.dumps(row) + "\n")

    monkeypatch.setattr(entry, "launch", launch)
    spec = dict(stage="compare", traffic_index=str(index), traffic="archive", binary="bin", environments=1,
                seeds=[10, 20], first_count=1, contract="src.j2_mcts_v4_contract", checkpoint=str(checkpoint),
                search=vars(tree().config), comparison=dict(verify_fraction=.4, q_shrinkage=4.))
    entry.run(spec, tmp_path / "out")
    assert calls == [(s, arm) for s in (10, 20) for arm in "ABCDE"]
    result = json.loads((tmp_path / "out/through-group-2.json").read_text())
    assert result["E"]["recovered"] == [10] and result["E"]["paired_delta_s"] == -1
    assert result["A"]["episodes"][0]["before_dead_end"][0]["q_rank"] == 1
    assert result["E"]["physical_completed"] == 2


@pytest.mark.parametrize("options", [
    {"root_mode": "unknown"}, {"policy_target": "other"}, {"verify_fraction": 1},
    {"root_mode": "score", "verify_fraction": .4}, {"q_shrinkage": -1}, {"c_scale": float("nan")},
])
def test_invalid_root_options(options):
    with pytest.raises(ValueError):
        scored_tree(**options)


def test_halving_counts_new_visits_on_reuse_and_releases_on_cancel():
    s = scored_tree(4)
    s.root.edges[0].n = 99
    warm = Search(s.root, s.config)
    for i in range(4):
        assert warm.reserve(i).actions == (i,)
    warm.cancel_all()
    assert not warm.pending and warm.reserved == 0
    assert all(e.pending == 0 for e in warm.root.edges.values())
    assert warm.decision()["root_stats"][0]["new"] == 0


@pytest.mark.parametrize("tau,expected", [(1., .25), (.5, .1)])
def test_visit_sampling_keeps_target_and_reuses_actual_child(monkeypatch, tau, expected):
    from types import SimpleNamespace
    from src import j2_mcts_v4_runtime as runtime
    from src.j2_mcts_v4 import sample_visits

    root = node(3)
    for i, n in enumerate([3, 1, 9]):
        root.edges[i].n = n
        root.edges[i].child = node(1, str(i))
    root.edges[2].child.dead_end = True
    state = runtime.State("root", (), (True,)*3 + (False,)*12)
    branches = SimpleNamespace(started=0, reaped=0, peak_inflight=0)

    def draw(size, p):
        assert size == 15 and p[1] == pytest.approx(expected)
        assert not any(p[2:])
        return 1

    monkeypatch.setattr(runtime, "run_search", lambda search, *_: search.decision())
    row, child = runtime.plan(state, root, tree().config, branches,
                              sampler=lambda r: sample_visits(r, tau, SimpleNamespace(choice=draw)))
    assert row["greedy_action"] == 0 and row["action"] == 1 and child is root.edges[1].child
    assert row["pi"][:2] == [.75, .25]


def test_training_exploration_options():
    from src.j2_mcts_v4 import exploration_options
    assert exploration_options({}) == {"visit_temperature": 0, "branch_probability": 0}
    for invalid in ({"visit_temperature": -1}, {"branch_probability": 1.1},
                    {"visit_temperature": 1, "search": {"root_mode": "halving"}}):
        with pytest.raises(ValueError):
            exploration_options(invalid)


def test_branch_restores_exact_root_and_excludes_intervention(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from src import j2_mcts_v4 as entry
    from src.j2_mcts_v4_train import examples
    from src.j2_mcts_v4_runtime import State

    legal = [True]*5 + [False]*10
    root = dict(applied=True, action=0, fingerprint="match", legal=legal, elapsed_s=.5, obs=[1.],
                visits=[3, 1, 0, 0, 4]+[0]*10, root_stats={"1": {"rejected": False}})
    rows = [dict(root, visits=[0]*15, advanced=5), root]
    branch = entry.choose_branch(iter(rows), entry.default_rng(9))
    assert branch["step"] == 1 and branch["alternative"] == 1
    root["root_stats"]["1"]["rejected"] = True
    assert entry.choose_branch(rows, entry.default_rng(9)) is None
    root["root_stats"]["1"]["rejected"] = False
    source = tmp_path / "main.jsonl"
    source.write_text("".join(json.dumps(r)+"\n" for r in rows))
    branch.update(source=str(source), sha256=entry.sha256(source))
    monkeypatch.setattr(entry, "advance_macro", lambda *_: (5, None))
    monkeypatch.setattr(entry, "adjudicate", lambda *_: None)
    monkeypatch.setattr(entry, "capture", lambda *_: State("match", (1.,), tuple(legal)))
    live, contract = SimpleNamespace(env=None), SimpleNamespace(version="v", obs_dim=1)
    entry.restore_branch(live, contract, dict(branch=branch))
    with pytest.raises(RuntimeError, match="mismatch"):
        entry.restore_branch(live, contract, dict(branch=dict(branch, fingerprint="bad")))
    entry.atomic_json(tmp_path/"summary.json", dict(stage="collect", version="v", parent_hash="m", c=1,
                      branch=branch, outcome=dict(reason="Arrived", hard=False, arrived=True), duration_s=2.))
    forced = dict(root, action=1, forced_branch=True, pi=None)
    after = dict(root, elapsed_s=1., pi=[1.]+[0.]*14)
    (tmp_path/"decisions.jsonl").write_text(json.dumps(forced)+"\n"+json.dumps(after)+"\n")
    provenance = []
    samples = list(examples(tmp_path, contract, "collect", "m", 1, provenance=provenance))
    assert len(samples) == 1 and samples[0][-1] == pytest.approx((exp(-1/250), 0))
    assert provenance[0]["branch_step"] == 1 and provenance[0]["samples"] == 1


@pytest.mark.parametrize("warm", [False, True])
def test_lc5_low_prior_first_sweep_and_reuse(warm):
    from src.j2_mcts import ACTION_ORDER
    root = node(15)
    root.value = Value(.8, .1)
    changes = {i for i, a in enumerate(ACTION_ORDER) if a[1]}
    for i, e in root.edges.items():
        e.prior = 1e-20 if i in changes else .2
        if warm:
            e.n, e.w, e.child = 3, .9, node(5, str((i,)))
            e.child.value = Value(.45, .3)
    cfg = scored_tree(15, microsteps=1200, searches=128, max_depth=20, verify_fraction=.4,
                      lc_rollout_macros=5, policy_target="completed_q", q_shrinkage=4).config
    s = Search(root, cfg, gumbel={i: -30 for i in changes})
    k = 0
    while True:
        while t := s.reserve(k):
            assert s.spent + s.reserved <= 1200
            assert bool(t.lc_rollout_macros) == (k < 15 and t.actions[0] in changes)
            k += 1
        if not s.pending:
            break
        for key, t in reversed(list(s.pending.items())):
            s.complete(key, [5]*len(t.path), child=node(5, str(t.actions)), value=Value(.45, .3),
                       rollout_steps=5*t.lc_rollout_macros, endpoint=Value(.9, .2) if t.lc_rollout_macros else None)
    row = s.decision()
    assert [len(p["actions"]) for p in row["phases"]] == [15, 8, 4, 2]
    assert row["phases"][-1]["verify"] and row["phases"][-1]["start_steps"] <= 720
    assert set(row["lc_backups"]) == changes and sum(row["pi"]) == pytest.approx(1)
    for i in changes:
        assert row["lc_backups"][i]["q"] == pytest.approx(.9*exp(-3/250)-.2)
        assert root.edges[i].child.value == Value(.45, .3)
        assert row["root_stats"][i]["inherited"] == (3 if warm else 0)


def test_lc5_actual_cost_and_dead_end_mask():
    s = scored_tree(3, microsteps=1200, searches=128, verify_fraction=.4,
                    lc_rollout_macros=5, policy_target="completed_q")
    assert [s.reserve(k).cost for k in range(3)] == [5, 30, 30]
    s.complete(0, [5], child=node(), value=Value(.4, .2))
    s.complete(1, [2], outcome=Outcome("Collision", False, True))
    s.complete(2, [5], child=node(), value=Value(.8, .1), rollout_steps=2, endpoint=Value(0., 1.))
    row = s.decision()
    assert row["microsteps"] == 14 and s.reserved == 0
    assert row["pi"][1] == 0 and row["pi"][2] > 0
    assert not s.root.edges[2].dead_end and s.root.edges[2].q == -1.
    with pytest.raises(ValueError):
        replace(s.config, speed_time_scale=100)
    with pytest.raises(ValueError):
        replace(s.config, fail_decay_scale=20)


def test_eplus_replay_resume(tmp_path):
    from src.j2_mcts_v4_train import ReplayWindow
    pool = ReplayWindow(volume=10)
    for n in range(1, 31):
        pool.append([torch.arange(n)], "eplus", 1, str(n))
        pool.draw(torch.Generator().manual_seed(42+n))
    path = tmp_path / "replay.pt"
    pool.save(path, "r30")
    other = ReplayWindow(volume=10)
    with pytest.raises(ValueError):
        other.restore(path, "wrong", 30, "eplus", 1)
    other.restore(path, "r30", 30, "eplus", 1)
    for obj in (pool, other):
        obj.append([torch.arange(31)], "eplus", 1, "r30")
    assert torch.equal(pool.draw(torch.Generator().manual_seed(73)), other.draw(torch.Generator().manual_seed(73)))
    assert pool.sources == other.sources and other.step == 31


def test_verify_line_exact_extension_and_reset(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    from src.j2_mcts_v4_runtime import Branches, Simulation, VerificationLine
    b = Branches(None, tmp_path, (), None, None)
    sent, retired = [], []

    def make():
        conn = NS(fileno=lambda: 42, send=sent.append, recv=lambda: Simulation([5]*len(sent[-1])))
        return VerificationLine(1, conn)

    monkeypatch.setattr(b, "_open_line", make)
    monkeypatch.setattr(b, "_retire", lambda i: retired.append(b.lines.pop(i).actions))
    for k, path in enumerate([(0, 3), (0, 3, 9), (0, 3, 9, 12, 6), (0, 6), (0, 6)]):
        b._extend(k, path)
        with pytest.raises(RuntimeError, match="Concurrent"):
            b._extend(k+1, path)
        key, result = b.receive(42)
        assert key == k and result.steps == [5]*len(path) and not b.jobs
    assert b.cached_steps == 25 and sent == [(0, 3), (9,), (12, 6), (0, 6), (0, 6)]
    assert retired == [(0, 3, 9, 12, 6), (0, 6)]


def test_lc5_deep_rescreen_keeps_verify_budget():
    s = scored_tree(10, microsteps=1200, searches=128, max_depth=20, verify_fraction=.4,
                    lc_rollout_macros=5, policy_target="completed_q")
    # Emulate a warm second phase whose inherited lines exceed its equal share.
    for e in s.root.edges.values():
        e.n = 1
        for _ in range(19):
            e.child = node(1)
            e = e.child.edges[0]
    s.spent, s.completed = 335, 10
    s.halving.active = [0, 1, 2, 3, 4]
    s.halving._begin(s)
    for k in range(3):
        t = s.reserve(k)
        assert len(t.actions) == 20
        s.complete(k, [5]*20, child=node(1), value=Value(.6, .1))
    assert s.reserve(3) and s.halving.verify
    assert s.halving.history[-1]["start_steps"] <= 720
    assert s.halving.history[-2]["partial_rescreen"]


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


def test_eplus_legacy_replay_and_window_restore(tmp_path):
    from src.j2_mcts_v4_train import ReplayWindow

    legacy = ReplayWindow(volume=10)
    assert (legacy.replay_round_decay, legacy.policy_window_rounds) == (1., None)
    pool = ReplayWindow(volume=10, policy_window_rounds=50, replay_round_decay=.9 ** .2)
    pool.append([torch.arange(3)], "v", 1, "parent")
    pool.previous_hash = "parent"
    pool.previous_state = {"x": torch.ones(3)}
    pool.total_updates = 3
    path = tmp_path / "fixture.pt"
    pool.save(path, "child")
    with pytest.raises(ValueError, match="Replay"):
        legacy.restore(path, "child", 1, "v", 1)
    resume = ReplayWindow(volume=10, policy_window_rounds=50, replay_round_decay=.9 ** .2)
    resume.restore(path, "child", 1, "v", 1)
    assert resume.total_updates == 3 and resume.previous_hash == "parent"
    assert torch.equal(resume.previous_state["x"], pool.previous_state["x"])
