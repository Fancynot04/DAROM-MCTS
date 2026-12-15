"""Single-owner V4-A tree, forked SUMO transitions, and independent inference."""

from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from multiprocessing.connection import Connection, wait
import os
import pickle
import signal
import socket
import subprocess
import sys
from time import perf_counter

from src.j2_mcts import ACTION_ORDER, advance_macro, following_acceleration, legal_actions, root_state
from src.j2_mcts_fork import ForkDeadline, ForkRollouts, require_single_thread
from src.j2_mcts_v4_tree import DrivingContract, Node, Outcome, Search, Value


@dataclass(frozen=True)
class State:
    fingerprint: str
    obs: tuple[float, ...]
    legal: tuple[bool, ...]


def observation(env, contract: DrivingContract):
    actions = legal_actions(env)
    mask = tuple(a in actions for a in ACTION_ORDER)
    obs = tuple(map(float, contract.observe(env, mask)))
    if not any(mask) or len(obs) != contract.obs_dim or not all(map(isfinite, obs)):
        raise ValueError("Invalid observation or action mask")
    return obs, mask


def capture(env, contract: DrivingContract):
    obs, mask = observation(env, contract)
    return State(root_state(env), obs, mask)


def adjudicate(env, terminal, contract):
    result = contract.outcome(env, terminal)
    if result is not None and not isinstance(result, Outcome):
        raise TypeError("Contract must return Outcome or None")
    if terminal is not None and result is None:
        raise RuntimeError("Unclassified simulator termination; no training label")
    return result


@dataclass
class Simulation:
    steps: list[int]
    outcome: Outcome | None = None
    leaf: State | None = None
    rollout_steps: int = 0
    rollout_value: Value | None = None
    rollout_input: tuple[tuple[float, ...], tuple[bool, ...]] | None = None


def simulate(live, actions, contract, lc_rollout_macros=0):
    if lc_rollout_macros and (len(actions) != 1 or not ACTION_ORDER[actions[0]][1]):
        raise ValueError("Rollout requires a single root lane change")
    steps = []
    for i in actions:
        if ACTION_ORDER[i] not in legal_actions(live.env):
            raise RuntimeError("Illegal action in replayed search path")
        count, terminal = advance_macro(live, ACTION_ORDER[i])
        steps.append(count)
        outcome = adjudicate(live.env, terminal, contract)
        if outcome:
            return Simulation(steps, outcome=outcome)

    result = Simulation(steps, leaf=capture(live.env, contract))
    for _ in range(lc_rollout_macros):
        # Zero intent leaves the existing SUMO lane-change request untouched.
        count, terminal = advance_macro(live, (following_acceleration(live.env), 0.))
        result.rollout_steps += count
        outcome = adjudicate(live.env, terminal, contract)
        if outcome:
            result.rollout_value = outcome.value
            return result
    if lc_rollout_macros:
        result.rollout_input = observation(live.env, contract)
    return result


@contextmanager
def inference(checkpoint, config, contract, deadline=None):
    """Use exec, not a fork of an initialized torch runtime, for the model."""
    parent, child = socket.socketpair()
    with parent, child:
        args = [sys.executable, "-B", "-m", "src.agents.j2_mcts_v4", str(child.fileno()),
                str(checkpoint), contract.version, str(contract.obs_dim),
                str(config.batch_size), str(config.wait_ms)]
        process = subprocess.Popen(args, pass_fds=(child.fileno(),))
        child.close()
        with Connection(parent.detach()) as conn:
            try:
                ready([conn], deadline)
                if conn.recv() != "ready":
                    raise RuntimeError("Model initialization failed")
                yield conn
                conn.send(None)
            finally:
                conn.close()
                if process.poll() is None:
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        if process.returncode:
            raise RuntimeError(f"Inference exited with {process.returncode}")


class Branches(ForkRollouts):
    """Each fork sees the same live root. Close sibling and model IPC in the child."""

    def __init__(self, live, directory, writers, model, contract):
        super().__init__(live, directory)
        self.writers = writers
        self.model = model
        self.contract = contract
        self.jobs = {}

    def dispatch(self, key, actions, lc_rollout_macros):
        require_single_thread()
        read, write = os.pipe()
        try:
            pid = os.fork()
        except BaseException:
            os.close(read)
            os.close(write)
            raise
        if not pid:
            try:
                self.model.close()
                for fd in (*self.jobs, read):
                    os.close(fd)
                self._child(write, lambda live: simulate(live, actions, self.contract, lc_rollout_macros))
            finally:
                os._exit(1)
        os.close(write)
        self.jobs[read] = (pid, key, bytearray())
        self.started += 1
        self.peak_inflight = max(self.peak_inflight, len(self.jobs))

    def receive(self, fd):
        pid, key, data = self.jobs[fd]
        chunk = os.read(fd, 65536)
        if chunk:
            data.extend(chunk)
            return None
        os.close(fd)
        _, status = os.waitpid(pid, 0)
        del self.jobs[fd]
        self.reaped += 1
        if not data:
            raise RuntimeError(f"Branch {key} exited without a result ({status})")
        result, error, _, _ = pickle.loads(data)
        if status or error:
            raise RuntimeError(error or f"Branch {key} failed ({status})")
        return key, result

    def cancel(self):
        for fd, (pid, _, _) in list(self.jobs.items()):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.close(fd)
            os.waitpid(pid, 0)
            self.reaped += 1
            del self.jobs[fd]


def ready(connections, deadline):
    timeout = None if deadline is None else max(0., deadline - perf_counter())
    if timeout == 0 or not (items := wait(connections, timeout)):
        raise ForkDeadline("Episode wall limit reached")
    return items


def run_search(search, branches, deadline=None):
    """Reserve through inference. Only completed work contributes to real visits."""
    waiting = {}
    serial = 0
    conn = branches.model
    try:
        while True:
            # An observation waiting for inference still owns its tree reservation,
            # but its SUMO slot can immediately run another path.
            while len(branches.jobs) < search.config.workers:
                ticket = search.reserve(serial)
                if ticket is None:
                    break
                if deadline is not None and perf_counter() >= deadline:
                    raise ForkDeadline("Episode wall limit reached")
                branches.dispatch(serial, ticket.actions, ticket.lc_rollout_macros)
                serial += 1
            if not search.pending:
                return search.decision()
            for fd in ready([conn, *branches.jobs], deadline):
                if fd is conn:
                    for key, priors, estimates, *extra in conn.recv():
                        result = waiting.pop(key)
                        state = result.leaf
                        leaf = Node.expand(state.fingerprint, state.legal, priors)
                        search.complete(key, result.steps, child=leaf, rollout_steps=result.rollout_steps,
                                        value=Value(*estimates),
                                        endpoint=Value(*extra[0]) if extra else result.rollout_value)
                    continue
                item = branches.receive(fd)
                if item is None:
                    continue
                key, result = item
                if result.outcome:
                    search.complete(key, result.steps, outcome=result.outcome)
                else:
                    waiting[key] = result
                    request = (key, result.leaf.obs, result.leaf.legal)
                    if result.rollout_input is not None:
                        request += (result.rollout_input,)
                    conn.send(request)
    finally:
        search.cancel_all()
        branches.cancel()


def plan(state, previous, config, branches, deadline=None, root_noise=None, sampler=None):
    reused = previous is not None and previous.matches(state.fingerprint, state.legal)
    if reused:
        root = previous
    else:
        branches.model.send((-1, state.obs, state.legal))
        ready([branches.model], deadline)
        (key, priors, estimates), = branches.model.recv()
        if key != -1:
            raise RuntimeError("Unexpected inference reply at root")
        root = Node.expand(state.fingerprint, state.legal, priors)
        root.value = Value(*estimates)
    draw = root_noise(root) if root_noise is not None else None
    search = (Search(root, config, root_priors=draw) if config.root_mode == "puct"
              else Search(root, config, gumbel=draw or {}))
    row = run_search(search, branches, deadline)
    row.update(reused=reused, forks=branches.started, reaped=branches.reaped,
               peak_inflight=branches.peak_inflight)
    if sampler is not None and row["action"] is not None:
        sampler(row)
        row["selected_depths"] = row["root_stats"][row["action"]]["depths"]
    index = row["action"]
    return row, root.edges[index].child if index is not None else None
