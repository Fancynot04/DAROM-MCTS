"""Supervised V3-B initialization and one round of V4-A policy iteration."""

from dataclasses import asdict, dataclass
import json
from math import isfinite
from pathlib import Path

import torch

from src.agents.j2_mcts_v4 import PolicyValue, load_model
from src.experiment_tracking import atomic_json, atomic_write, sha256
from src.j2_mcts import ACTION_ORDER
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


def examples(folder: Path, contract, stage, parent_hash, c):
    """A missing adjudicated end excludes the whole trajectory, including its prefix."""
    summary = json.loads((folder / "summary.json").read_text())
    if (summary["stage"], summary["version"], summary["parent_hash"], summary["c"]) != (
            stage, contract.version, parent_hash, c):
        raise ValueError(f"Mixed model, objective, stage or observation contract in {folder}")
    if summary["outcome"] is None:
        return
    outcome = Outcome(**summary["outcome"])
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
            yield obs, legal, pi, (target.success, target.failure)


def fit(folders, output, contract, config: FitConfig, *, parent=None, c=None):
    if (parent is None and c is not None) or (parent is not None and c not in (0, 1)):
        raise ValueError("Joint training needs the generating network and its c")
    stage = "expert" if parent is None else "collect"
    parent_hash = None if parent is None else sha256(parent)
    samples = [sample for path in folders for sample in examples(path, contract, stage, parent_hash, c)]
    if not samples:
        raise ValueError("No complete labeled trajectory in this round")
    torch.manual_seed(config.seed)
    model = (PolicyValue(contract.obs_dim) if parent is None
             else load_model(parent, contract.version, contract.obs_dim))
    tensors = [torch.tensor(rows, dtype=dtype) for rows, dtype in
               zip(zip(*samples), (torch.float32, torch.bool, torch.float32, torch.float32))]
    optimizer = getattr(torch.optim, config.optimizer)(model.parameters(), lr=config.lr)
    losses = []
    for _ in range(config.epochs):
        totals = torch.zeros(3)
        counts = torch.zeros(3)
        for ids in torch.randperm(len(samples)).split(config.batch_size):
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
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = output / "model.pt"
    data = dict(version=contract.version, obs_dim=contract.obs_dim, model=model.state_dict(),
                c=c, parent_hash=parent_hash)
    atomic_write(checkpoint, lambda f: torch.save(data, f))
    atomic_json(output / "training.json", dict(stage=stage, c=c, parent_hash=parent_hash,
                config=asdict(config), samples=len(samples), policy_samples=int(counts[0]),
                losses_policy_S_F=losses, model_hash=sha256(checkpoint)))
    return checkpoint
