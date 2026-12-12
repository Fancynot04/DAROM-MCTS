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


def test_deeper_failure_does_not_reject_ancestor():
    s = tree(size=1)
    s.reserve(1)
    child = node()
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


def test_async_tree_with_out_of_order_results_and_real_batches(tmp_path):
    import os
    from types import SimpleNamespace
    from src.agents.j2_mcts_v4 import PolicyValue
    from src.j2_mcts_v4_runtime import State, inference, plan

    class FakeBranches:
        def __init__(self, conn):
            self.model = conn
            self.jobs = {}
            self.started = self.reaped = self.peak_inflight = 0

        def dispatch(self, key, actions):
            r, w = os.pipe()
            os.close(w)
            self.jobs[r] = key, actions
            self.started += 1
            self.peak_inflight = max(self.peak_inflight, len(self.jobs))

        def receive(self, fd):
            # Return the newest pending path first to exercise ticket matching.
            fd = next(reversed(self.jobs))
            key, actions = self.jobs.pop(fd)
            os.close(fd)
            return key, ([5]*len(actions), None, State(str(actions), (1., 0.), (True,)*15))

        def cancel(self):
            for fd in self.jobs:
                os.close(fd)
            self.jobs.clear()

    contract = SimpleNamespace(version="fake", obs_dim=2)
    path = tmp_path / "initial.pt"
    torch.save(dict(model=PolicyValue(2).state_dict(), version="fake", obs_dim=2), path)
    config = tree(steps=120, searches=32).config
    with inference(path, config, contract) as conn:
        branches = FakeBranches(conn)
        row, child = plan(State("root", (1., 0.), (True,)*15), None, config, branches)
    assert row["completed"] == row["forks"] == sum(row["visits"])
    assert 0 < row["microsteps"] <= 120 and row["peak_inflight"] <= config.workers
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
    result = entry.drive(SimpleNamespace(env=env), tmp_path, None, dict(stage="collect", checkpoint="test"),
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


def test_budget_sweep_keeps_same_weights_and_traffic(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    import src.j2_mcts_v4 as entry

    monkeypatch.setattr(entry, "contract_for", lambda name: SimpleNamespace(version="stub", obs_dim=2))
    calls = []

    def collect(job, folder, seeds, index, environments, native):
        calls.append((job["search"]["searches"], job["search"]["microsteps"],
                      tuple(seeds), job["parent_hash"]))

    monkeypatch.setattr(entry, "collect", collect)
    fixture = tmp_path / "traffic.json"
    fixture.write_text(json.dumps({"tier": "Medium", "files": {"10": {}, "20": {}}}))
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"frozen")
    spec = dict(stage="evaluate", contract="fixture", seeds=[10, 20], traffic_index=str(fixture),
                traffic="archive", binary="binary", environments=1, checkpoint=str(checkpoint),
                search=entry.asdict(tree().config))
    entry.run(spec, tmp_path / "run")
    assert calls == [(n, 1200, (10, 20), entry.sha256(checkpoint)) for n in (128, 64, 32, 16)]
