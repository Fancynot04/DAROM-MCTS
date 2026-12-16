"""Supervised V3-B initialization and one round of V4-A policy iteration."""

from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from math import fsum, isfinite, log
from pathlib import Path
from random import Random

import torch

from src.agents.j2_mcts_v4 import PolicyValue, load_model
from src.experiment_tracking import atomic_json, atomic_write, sha256
from src.j2_mcts import ACTION_ORDER, FORMAL_SEEDS
from src.j2_mcts_v4_tree import (DEFAULT_FAIL_DECAY_SCALE, DEFAULT_SPEED_TIME_SCALE, Outcome,
                                 check_c, check_scales)


@dataclass(frozen=True)
class FitConfig:
    optimizer: str
    lr: float
    epochs: int
    batch_size: int
    weights: tuple[float, float, float]
    seed: int
    obs198_dropout: float = 0.
    dropout_seed: int = 20261215

    def __post_init__(self):
        if type(self.obs198_dropout) not in (int, float) or not 0 <= self.obs198_dropout <= 1:
            raise ValueError("obs198_dropout must be in [0, 1]")
        if type(self.dropout_seed) is not int or not 0 <= self.dropout_seed < 2**63:
            raise ValueError("Invalid dropout_seed")
        if self.optimizer not in ("Adam", "SGD"):
            raise ValueError("Select Adam or SGD")
        if (self.epochs < 1 or self.batch_size < 1 or len(self.weights) != 3
                or not all(isfinite(w) and w > 0 for w in (*self.weights, self.lr))):
            raise ValueError("Invalid fit configuration")


def examples(folder: Path, contract, stage, parent_hash, c, *, provenance=None,
             speed_time_scale=DEFAULT_SPEED_TIME_SCALE, fail_decay_scale=DEFAULT_FAIL_DECAY_SCALE):
    """A missing adjudicated end excludes the whole trajectory, including its prefix."""
    check_scales(speed_time_scale, fail_decay_scale)
    summary = json.loads((folder / "summary.json").read_text())
    if (summary["stage"], summary["version"], summary["parent_hash"], summary["c"]) != (
            stage, contract.version, parent_hash, c):
        raise ValueError(f"Mixed model, objective, stage or observation contract in {folder}")
    if summary["outcome"] is None:
        return
    outcome = Outcome(**summary["outcome"])
    if provenance is not None:
        provenance.append(dict(seed=summary.get("seed"), outcome=outcome.reason,
                               failed=not outcome.arrived, samples=0))
    end = outcome.value
    last = -1
    with (folder / "decisions.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            value_only = row.get("dead_end", False)
            if not row["applied"] and not value_only:
                continue
            t = row["elapsed_s"]
            if value_only:
                if (stage != "collect" or outcome.reason != "DeadEnd" or outcome.arrived
                        or row["applied"] or row["action"] is not None or row["pi"] is not None
                        or not last < t == summary["duration_s"]):
                    raise ValueError("Invalid DeadEnd training record")
            elif not last < t < summary["duration_s"]:
                raise ValueError("Invalid time in completed episode")
            last = t
            target = end.earlier(summary["duration_s"] - t, speed_time_scale, fail_decay_scale)
            obs, legal = row["obs"], row["legal"]
            action, pi = row["action"], row["pi"]
            if (len(obs) != contract.obs_dim or not all(map(isfinite, obs))
                    or len(legal) != len(ACTION_ORDER) or not any(legal)
                    or (not value_only and (action not in range(len(legal)) or not legal[action]))):
                raise ValueError("Malformed training record")
            if value_only:
                pi = [0.] * len(legal)  # PolicyValue.losses masks zero-mass rows.
            elif stage == "expert":
                pi = [float(i == action and row["verified"]) for i in range(len(legal))]
            elif (not pi or len(pi) != len(legal) or abs(sum(pi) - 1.) > 1e-5
                  or any(not isfinite(p) or p < 0 or (p and not ok) for p, ok in zip(pi, legal))):
                raise ValueError("Invalid search policy")
            if provenance is not None:
                provenance[-1]["samples"] += 1
            s_weight = 1. if outcome.arrived else target.failure
            yield obs, legal, pi, (target.success, target.failure), s_weight


class FixedProbes:
    """Read-only, fixed observations. Never used to fit or select a model."""

    def __init__(self, path, contract):
        data = json.loads(Path(path).read_text())
        self.rows = data["states"]
        if data["version"] != contract.version or not self.rows:
            raise ValueError("Missing or incompatible diagnostic states")
        for row in self.rows:
            obs, legal = row["obs"], row["legal"]
            if (type(row["seed"]) is not int or row["seed"] in FORMAL_SEEDS
                    or len(obs) != contract.obs_dim or not all(map(isfinite, obs))
                    or len(legal) != len(ACTION_ORDER) or not any(legal)
                    or not all(type(x) is bool for x in legal)):
                raise ValueError("Invalid diagnostic state or formal holdout seed")
            if "side" in row:
                side = row["side"]
                if type(side) is not int or side not in (1, 2) or not any(legal[side::3]):
                    raise ValueError("Invalid lateral probe")
            elif type(row["failed"]) is not bool or not 0 <= row["lead_s"] < float("inf"):
                raise ValueError("Invalid failure probe")
        self.obs = torch.tensor([r["obs"] for r in self.rows], dtype=torch.float32)
        self.legal = torch.tensor([r["legal"] for r in self.rows], dtype=torch.bool)
        self.previous = None

    @torch.no_grad()
    def measure(self, model):
        training = model.training
        try:
            logits, values = model.eval()(self.obs, self.legal)
        finally:
            model.train(training)
        logp = logits.log_softmax(-1).masked_fill(~self.legal, 0.)
        policy = logits.softmax(-1)
        kl = None
        if self.previous is not None:
            old_p, old_logp = self.previous
            kl = float((old_p * (old_logp - logp)).sum(1).mean())
        self.previous = policy, logp
        lateral = []
        groups = {}
        for i, row in enumerate(self.rows):
            if "side" in row:
                lateral.append(dict(seed=row["seed"], side=row["side"],
                                    probability=float(policy[i, row["side"]::3].sum())))
            else:
                groups.setdefault(row["lead_s"], ([], []))[int(row["failed"])].append(i)
        risk = []
        for lead, (good, bad) in sorted(groups.items()):
            auc = None
            if good and bad:
                diff = values[bad, 1, None] - values[good, 1]
                auc = float(((diff > 0).float() + .5 * (diff == 0)).mean())
            risk.append(dict(lead_s=lead, success_n=len(good), failure_n=len(bad), f_auroc=auc,
                             success_S_F=values[good].mean(0).tolist() if good else None,
                             failure_S_F=values[bad].mean(0).tolist() if bad else None))
        return dict(states=len(self.rows), entropy_nats=float(-(policy * logp).sum(1).mean()),
                    kl_previous_to_current=kl, risk=risk, lateral=lateral)


@torch.no_grad()
def _prediction_errors(model, tensors, episodes):
    """Score applied mainline decisions before fitting, with equal weight per episode."""
    obs, legal, pi, targets = tensors[:4]
    result = []
    offset = 0
    for episode in episodes:
        block = slice(offset, offset + episode["samples"])
        offset = block.stop
        if "branch_step" in episode:
            continue
        valid = pi[block].sum(1) > 0  # exclude value-only DeadEnd rows
        if not valid.any():
            continue
        mask = legal[block][valid]
        logits, values = model(obs[block][valid], mask)
        logp = logits.double().log_softmax(-1).masked_fill(~mask, 0.)
        target = pi[block][valid].double()
        kl = (target * (target.clamp_min(1e-30).log() - logp)).sum(1).mean()
        s, f = (values.double() - targets[block][valid]).square().mean(0)
        result.append(dict(seed=episode["seed"], decisions=len(target),
                           policy_kl=float(kl), success_mse=float(s), failure_mse=float(f)))
    keys = ("policy_kl", "success_mse", "failure_mse")
    averages = {k: sum(row[k] for row in result) / len(result) for k in keys} if result else None
    return dict(episodes=result, mean=averages)


class ReplayWindow:
    """One iteration run's validated, immutable training targets, grouped by round."""

    _AUTO_DECAY = object()

    def __init__(self, rounds=None, *, volume=None, replay_round_decay=_AUTO_DECAY, policy_window_rounds=10):
        if volume is not None:
            if type(volume) is not int or volume < 1 or rounds is not None:
                raise ValueError("Use a positive integer replay_volume without replay_rounds")
        elif type(rounds) is not int or rounds < 1:
            raise ValueError("replay_rounds must be a positive integer")
        if replay_round_decay is self._AUTO_DECAY:
            replay_round_decay = .9 if volume is not None else 1.
        if type(replay_round_decay) not in (int, float) or not 0 < replay_round_decay <= 1:
            raise ValueError("replay_round_decay must be in (0, 1]")
        if volume is None and replay_round_decay < 1:
            raise ValueError("replay_round_decay below 1 requires replay_volume")
        if policy_window_rounds is not None and (type(policy_window_rounds) is not int or policy_window_rounds < 1):
            raise ValueError("policy_window_rounds must be a positive integer or null")
        self.replay_round_decay = float(replay_round_decay)
        self.policy_window_rounds = policy_window_rounds
        self.volume = volume
        self.history = deque(maxlen=rounds)
        self.sources = deque(maxlen=rounds)
        self.step = 0
        self.objective = None
        self.total_updates = 0
        self.previous_state = None
        self.previous_hash = None

    def score_next_batch(self, model, tensors, episodes, parent_hash):
        """Compare the previous update's input and output on this round's fresh data."""
        frozen = deepcopy(model).eval()
        current = _prediction_errors(frozen, tensors, episodes)
        previous = delta = None
        if self.previous_state is not None:
            frozen.load_state_dict(self.previous_state)
            previous = _prediction_errors(frozen, tensors, episodes)
            if current["mean"]:
                delta = {k: value - previous["mean"][k] for k, value in current["mean"].items()}
        report = dict(before_hash=self.previous_hash, after_hash=parent_hash,
                      before=previous, after=current, delta=delta)
        self.previous_state = deepcopy(model.state_dict())
        self.previous_hash = parent_hash
        return report

    def append(self, tensors, version, c, parent_hash, episodes=(), *,
               speed_time_scale=DEFAULT_SPEED_TIME_SCALE, fail_decay_scale=DEFAULT_FAIL_DECAY_SCALE):
        check_c(c)
        check_scales(speed_time_scale, fail_decay_scale)
        if parent_hash is None:
            raise ValueError("Replay is only supported during policy iteration")
        objective = (version, c, speed_time_scale, fail_decay_scale)
        if self.step and self.objective != objective:
            raise ValueError("Mixed observation contract or objective in replay")
        self.objective = objective
        self.step += 1
        self.history.append(tensors)
        self.sources.append(dict(round=self.step, parent_hash=parent_hash, samples=len(tensors[0]),
                                 episodes=episodes, cumulative_draws=0))
        if len(self.history) == 1:
            return tensors
        return [torch.cat(column) for column in zip(*self.history)]

    def save(self, path, model_hash):
        # Sampling and feature masks are seeded per round. No live optimizer spans two rounds.
        data = dict(history=list(self.history), sources=list(self.sources), objective=self.objective,
                    step=self.step, volume=self.volume, rounds=self.history.maxlen, model_hash=model_hash,
                    replay_round_decay=self.replay_round_decay, policy_window_rounds=self.policy_window_rounds)
        atomic_write(path, lambda f: torch.save(data, f))

    def policy_start(self):
        """Pool rows are in collection order, even after sliding-window eviction."""
        if self.policy_window_rounds is None:
            return 0
        return sum(s["samples"] for s in self.sources
                   if self.step - s["round"] >= self.policy_window_rounds)

    def _weighted_history(self, limit, generator):
        groups = [(self.step - s["round"], s["samples"]) for s in self.sources if s["round"] < self.step]
        mass = fsum(n * self.replay_round_decay ** age for age, n in groups)
        k = min(limit, round(mass))
        if not k:
            return torch.empty(0, dtype=torch.long)

        # Seed a private Python stream from the same round-specific fit generator.
        rng = Random(torch.empty((), dtype=torch.int64).random_(generator=generator).item())
        log_decay = log(self.replay_round_decay)
        keys = []
        for age, n in groups:
            log_weight = age * log_decay
            for _ in range(n):
                u = rng.random()  # [0, 1)
                while u == 0:
                    u = rng.random()
                keys.append(log_weight - log(-log(u)))
        return torch.tensor(sorted(range(len(keys)), key=keys.__getitem__, reverse=True)[:k])

    def draw(self, generator, *, sample_count=None):
        sizes = [s["samples"] for s in self.sources]
        total, new = sum(sizes), sizes[-1]
        old = total - new
        if self.volume is None:
            ids = torch.randperm(total, generator=generator)[:new]
        else:
            # New states form the tail. Draw only from the preceding rounds, once at most.
            limit = min((self.volume - 1) * new, old)
            if self.replay_round_decay == 1.0:
                prior = torch.randperm(old, generator=generator)[:limit]
            else:
                prior = self._weighted_history(limit, generator)
            ids = torch.cat((prior, torch.arange(old, total)))
            ids = ids[torch.randperm(len(ids), generator=generator)]
        if sample_count is not None and sample_count != len(ids):
            # Keep the automatic draw as the candidate pool. Prefer fresh rows
            # when capping it, reshuffle each pass when more updates are requested.
            if sample_count < len(ids):
                if self.volume is not None:
                    ids = torch.cat((ids[ids >= old], ids[ids < old]))[:sample_count]
                    ids = ids[torch.randperm(len(ids), generator=generator)]
                else:
                    ids = ids[:sample_count]
            else:
                extra = (sample_count - 1) // len(ids)
                passes = [ids[torch.randperm(len(ids), generator=generator)] for _ in range(extra)]
                ids = torch.cat([ids, *passes])[:sample_count]
        counts = torch.bincount(ids, minlength=total)
        for source, count in zip(self.sources, counts.split(sizes)):
            source["cumulative_draws"] += int(count.sum())
        return ids


def fit(folders, output, contract, config: FitConfig, *, parent=None, c=None, replay=None, probes=None,
        gradient_steps="auto", speed_time_scale=DEFAULT_SPEED_TIME_SCALE, fail_decay_scale=DEFAULT_FAIL_DECAY_SCALE):
    if (parent is None) != (c is None):
        raise ValueError("Joint training needs the generating network and its c")
    if parent is not None:
        check_c(c)
    scales = dict(speed_time_scale=speed_time_scale, fail_decay_scale=fail_decay_scale)
    stage = "expert" if parent is None else "collect"
    parent_hash = None if parent is None else sha256(parent)
    if replay is not None and replay.volume is not None and config.epochs != 1:
        raise ValueError("replay_volume requires fit.epochs=1")
    sample_count = None
    if gradient_steps != "auto":
        if (type(gradient_steps) is not int or gradient_steps < 1 or replay is None
                or config.epochs != 1):
            raise ValueError("Fixed gradient_steps needs a positive integer, replay and one epoch")
        sample_count = gradient_steps * config.batch_size
    episodes = []
    samples = [sample for path in folders
               for sample in examples(path, contract, stage, parent_hash, c, provenance=episodes, **scales)]
    if not samples:
        raise ValueError("No complete labeled trajectory in this round")
    torch.manual_seed(config.seed)
    model = (PolicyValue(contract.obs_dim) if parent is None
             else load_model(parent, contract.version, contract.obs_dim, expected_tau_s=speed_time_scale,
                             expected_fail_decay_scale=fail_decay_scale))
    if config.obs198_dropout:
        if (contract.version, contract.obs_dim) != ("j2_mcts_v4_live_204_v1", 204):
            raise ValueError("obs198_dropout requires the live 204 observation contract")
        model.obs198_dropout = config.obs198_dropout
        step = replay.step + 1 if replay is not None else int(parent is not None)
        model.mask_rng = torch.Generator().manual_seed(config.dropout_seed + step)
    model.train()
    initial = probes.measure(model) if probes is not None and probes.previous is None else None
    tensors = [torch.tensor(rows, dtype=dtype) for rows, dtype in
               zip(zip(*samples), (torch.float32, torch.bool, torch.float32, torch.float32, torch.float32))]
    policy_samples = int((tensors[2].sum(1) > 0).sum())
    sampling = {}
    prediction = None
    generator = None
    if replay is not None:
        prediction = replay.score_next_batch(model, tensors, episodes, parent_hash)
        # Count failed outcomes independently of discounted (possibly underflowed) F.
        failed = torch.tensor([e["failed"] for e in episodes for _ in range(e["samples"])])
        pool = replay.append([*tensors, failed], contract.version, c, parent_hash, episodes, **scales)
        *tensors, failed = pool
        sampling = dict(rounds=replay.history.maxlen, volume=replay.volume, pool_samples=len(tensors[0]),
                        replay_round_decay=replay.replay_round_decay,
                        policy_window_rounds=replay.policy_window_rounds,
                        pool_failure_samples=int(failed.sum()),
                        pool_dead_end_samples=sum(e["samples"] for s in replay.sources
                                                  for e in s["episodes"] if e["outcome"] == "DeadEnd"),
                        sources=list(replay.sources), epochs=[])
        if len(replay.history) > 1:
            # fit resets the model RNG each round. Don't repeat a fixed draw on a full window.
            generator = torch.Generator().manual_seed(config.seed + replay.step)
    policy_start = replay.policy_start() if replay is not None else 0
    optimizer = getattr(torch.optim, config.optimizer)(model.parameters(), lr=config.lr)
    losses = []
    updates = 0
    for _ in range(config.epochs):
        totals = torch.zeros(3)
        counts = torch.zeros(3)
        draw = (replay.draw(generator, sample_count=sample_count) if replay is not None
                else torch.randperm(len(samples)))
        for ids in draw.split(config.batch_size):
            batch = [t[ids] for t in tensors]
            if policy_start:
                # Advanced indexing made a copy. Zero-mass rows train only S and F.
                batch[2][ids < policy_start] = 0.
            valid = int((batch[2].sum(1) > 0).sum())
            policy, success, failure = model.losses(*batch)
            if not valid and replay is not None and replay.policy_window_rounds is not None:
                # Skip Adam momentum on the policy head for a value-only minibatch.
                policy = policy.detach()
            terms = torch.stack((policy, success, failure))
            loss = terms @ terms.new_tensor(config.weights)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            updates += 1
            sizes = torch.tensor([valid, batch[4].sum().item(), len(ids)])
            totals += terms.detach() * sizes
            counts += sizes
        losses.append([float(v / n) if n else None for v, n in zip(totals, counts)])
        if replay is not None:
            historical = int((draw < len(tensors[0]) - len(samples)).sum())
            sampling["epochs"].append(dict(
                samples=len(draw), policy_samples=int(counts[0]),
                new_samples=len(draw) - historical, historical_samples=historical,
                updates=(len(draw) + config.batch_size - 1) // config.batch_size,
                failure_samples=int(failed[draw].sum())))
    iteration = {}
    if replay is not None:
        replay.total_updates += updates
        iteration = dict(gradient_steps=gradient_steps, updates=updates,
                         cumulative_updates=replay.total_updates, next_batch=prediction)
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = output / "model.pt"
    data = dict(version=contract.version, obs_dim=contract.obs_dim, model=model.state_dict(),
                c=c, parent_hash=parent_hash, **scales)
    if config.obs198_dropout:
        data.update(obs198_dropout=config.obs198_dropout, mask_seed=model.mask_rng.initial_seed())
    atomic_write(checkpoint, lambda f: torch.save(data, f))
    if probes is not None:
        atomic_json(output / "probes.json", dict(initial=initial, current=probes.measure(model)))
    atomic_json(output / "training.json", dict(stage=stage, c=c, parent_hash=parent_hash,
                config=asdict(config), **scales, samples=len(samples), policy_samples=policy_samples,
                **iteration,
                replay=sampling or None, masked_rows=model.masked_rows,
                mask_seed=model.mask_rng.initial_seed() if model.mask_rng is not None else None,
                losses_policy_S_F=losses, model_hash=sha256(checkpoint)))
    return checkpoint
