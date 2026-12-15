"""Supervised V3-B initialization and one round of V4-A policy iteration."""

from collections import deque
from dataclasses import asdict, dataclass
import json
from math import isfinite
from pathlib import Path

import torch

from src.agents.j2_mcts_v4 import PolicyValue, load_model
from src.experiment_tracking import atomic_json, atomic_write, sha256
from src.j2_mcts import ACTION_ORDER, FORMAL_SEEDS
from src.j2_mcts_v4_tree import Outcome


@dataclass(frozen=True)
class FitConfig:
    optimizer: str
    lr: float
    epochs: int
    batch_size: int
    weights: tuple[float, float, float]
    seed: int

    def __post_init__(self):
        if self.optimizer not in ("Adam", "SGD"):
            raise ValueError("Select Adam or SGD")
        if (self.epochs < 1 or self.batch_size < 1 or len(self.weights) != 3
                or not all(isfinite(w) and w > 0 for w in (*self.weights, self.lr))):
            raise ValueError("Invalid fit configuration")


def examples(folder: Path, contract, stage, parent_hash, c, *, provenance=None):
    """A missing adjudicated end excludes the whole trajectory, including its prefix."""
    summary = json.loads((folder / "summary.json").read_text())
    if (summary["stage"], summary["version"], summary["parent_hash"], summary["c"]) != (
            stage, contract.version, parent_hash, c):
        raise ValueError(f"Mixed model, objective, stage or observation contract in {folder}")
    if summary["outcome"] is None:
        return
    outcome = Outcome(**summary["outcome"])
    if provenance is not None:
        provenance.append(dict(seed=summary.get("seed"), outcome=outcome.reason, samples=0))
        if "branch" in summary:
            provenance[-1]["branch_step"] = summary["branch"]["step"]
    end = outcome.value
    last = -1
    with (folder / "decisions.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("forced_branch"):
                if (stage != "collect" or "branch" not in summary or last != -1
                        or row["action"] != summary["branch"]["alternative"] or row["pi"] is not None):
                    raise ValueError("Invalid forced branch")
                last = row["elapsed_s"]
                continue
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
            target = end.earlier(summary["duration_s"] - t)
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
            yield obs, legal, pi, (target.success, target.failure)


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
        logits, values = model(self.obs, self.legal)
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


class ReplayWindow:
    """One iteration run's validated, immutable training targets, grouped by round."""

    def __init__(self, rounds=None, *, volume=None):
        if volume is not None:
            if type(volume) is not int or volume < 1 or rounds is not None:
                raise ValueError("Use a positive integer replay_volume without replay_rounds")
        elif type(rounds) is not int or rounds < 1:
            raise ValueError("replay_rounds must be a positive integer")
        self.volume = volume
        self.history = deque(maxlen=rounds)
        self.sources = deque(maxlen=rounds)
        self.step = 0
        self.objective = None

    def append(self, tensors, version, c, parent_hash, episodes=()):
        if parent_hash is None or c not in (0, 1):
            raise ValueError("Replay is only supported during policy iteration")
        if self.step and self.objective != (version, c):
            raise ValueError("Mixed observation contract or objective in replay")
        self.objective = (version, c)
        self.step += 1
        self.history.append(tensors)
        self.sources.append(dict(round=self.step, parent_hash=parent_hash, samples=len(tensors[0]),
                                 episodes=episodes, cumulative_draws=0))
        if len(self.history) == 1:
            return tensors
        return [torch.cat(column) for column in zip(*self.history)]

    def save(self, path, model_hash):
        data = dict(history=list(self.history), sources=list(self.sources), objective=self.objective,
                    step=self.step, volume=self.volume, rounds=self.history.maxlen, model_hash=model_hash)
        atomic_write(path, lambda f: torch.save(data, f))

    def restore(self, path, model_hash, step, version, c):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if (self.step or data["step"] != step or data["model_hash"] != model_hash
                or data["volume"] != self.volume or data["rounds"] != self.history.maxlen
                or data["objective"] != (version, c) or len(data["sources"]) != len(data["history"])
                or len(data["history"]) != min(step, self.history.maxlen or step)):
            raise ValueError("Replay and checkpoint do not match")
        self.history.extend(data["history"])
        self.sources.extend(data["sources"])
        self.objective = data["objective"]
        self.step = step

    def draw(self, generator):
        sizes = [s["samples"] for s in self.sources]
        total, new = sum(sizes), sizes[-1]
        if self.volume is None:
            ids = torch.randperm(total, generator=generator)[:new]
        else:
            # New states form the tail. Draw only from the preceding rounds, once at most.
            old = total - new
            prior = torch.randperm(old, generator=generator)[:(self.volume - 1) * new]
            ids = torch.cat((prior, torch.arange(old, total)))
            ids = ids[torch.randperm(len(ids), generator=generator)]
        selected = torch.zeros(total, dtype=torch.bool)
        selected[ids] = True
        for source, mask in zip(self.sources, selected.split(sizes)):
            source["cumulative_draws"] += int(mask.sum())
        return ids


def fit(folders, output, contract, config: FitConfig, *, parent=None, c=None, replay=None, probes=None):
    if (parent is None and c is not None) or (parent is not None and c not in (0, 1)):
        raise ValueError("Joint training needs the generating network and its c")
    stage = "expert" if parent is None else "collect"
    parent_hash = None if parent is None else sha256(parent)
    if replay is not None and replay.volume is not None and config.epochs != 1:
        raise ValueError("replay_volume requires fit.epochs=1")
    episodes = []
    samples = [sample for path in folders
               for sample in examples(path, contract, stage, parent_hash, c, provenance=episodes)]
    if not samples:
        raise ValueError("No complete labeled trajectory in this round")
    torch.manual_seed(config.seed)
    model = (PolicyValue(contract.obs_dim) if parent is None
             else load_model(parent, contract.version, contract.obs_dim))
    initial = probes.measure(model) if probes is not None and probes.previous is None else None
    tensors = [torch.tensor(rows, dtype=dtype) for rows, dtype in
               zip(zip(*samples), (torch.float32, torch.bool, torch.float32, torch.float32))]
    policy_samples = int((tensors[2].sum(1) > 0).sum())
    sampling = {}
    generator = None
    if replay is not None:
        tensors = replay.append(tensors, contract.version, c, parent_hash, episodes)
        sampling = dict(rounds=replay.history.maxlen, volume=replay.volume, pool_samples=len(tensors[0]),
                        pool_failure_samples=int(tensors[3][:, 1].sum()),
                        pool_dead_end_samples=sum(e["samples"] for s in replay.sources
                                                  for e in s["episodes"] if e["outcome"] == "DeadEnd"),
                        sources=list(replay.sources), epochs=[])
        if len(replay.history) > 1:
            # fit resets the model RNG each round. Don't repeat a fixed draw on a full window.
            generator = torch.Generator().manual_seed(config.seed + replay.step)
    optimizer = getattr(torch.optim, config.optimizer)(model.parameters(), lr=config.lr)
    losses = []
    for _ in range(config.epochs):
        totals = torch.zeros(3)
        counts = torch.zeros(3)
        draw = replay.draw(generator) if replay is not None else torch.randperm(len(samples))
        for ids in draw.split(config.batch_size):
            batch = [t[ids] for t in tensors]
            terms = torch.stack(model.losses(*batch))
            loss = terms @ terms.new_tensor(config.weights)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            valid = int((batch[2].sum(1) > 0).sum())
            sizes = torch.tensor([valid, len(ids), len(ids)])
            totals += terms.detach() * sizes
            counts += sizes
        losses.append([float(v / n) if n else None for v, n in zip(totals, counts)])
        if replay is not None:
            historical = int((draw < len(tensors[0]) - len(samples)).sum())
            sampling["epochs"].append(dict(
                samples=len(draw), policy_samples=int(counts[0]),
                new_samples=len(draw) - historical, historical_samples=historical,
                updates=(len(draw) + config.batch_size - 1) // config.batch_size,
                failure_samples=int(tensors[3][draw, 1].sum())))
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = output / "model.pt"
    data = dict(version=contract.version, obs_dim=contract.obs_dim, model=model.state_dict(),
                c=c, parent_hash=parent_hash)
    atomic_write(checkpoint, lambda f: torch.save(data, f))
    if probes is not None:
        atomic_json(output / "probes.json", dict(initial=initial, current=probes.measure(model)))
    atomic_json(output / "training.json", dict(stage=stage, c=c, parent_hash=parent_hash,
                config=asdict(config), samples=len(samples), policy_samples=policy_samples,
                replay=sampling or None,
                losses_policy_S_F=losses, model_hash=sha256(checkpoint)))
    return checkpoint
