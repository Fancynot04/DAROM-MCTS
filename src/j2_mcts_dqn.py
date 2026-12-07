"""Train or export the V3-B root network in a separate PyTorch process."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
from random import Random

import torch
from torch import nn
from torch.nn import functional as F

from src.experiment_tracking import sha256
from src.j2_mcts import ACTION_ORDER, FORMAL_SEEDS, TERMINAL_FAILURES
from src.j2_mcts_rl import EXPERIENCE_VERSION, OBS_DIM, OBS_VERSION, ExportedQ


def make_network():
    return nn.Sequential(
        nn.Linear(OBS_DIM, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, 15),
    )


def publish(network, path, metadata):
    layers = [(layer.weight.detach().cpu().tolist(), layer.bias.detach().cpu().tolist())
              for layer in network if isinstance(layer, nn.Linear)]
    payload = dict(observation_version=OBS_VERSION, action_order=ACTION_ORDER, layers=layers, training=metadata)
    with path.open("x") as stream:
        json.dump(payload, stream, allow_nan=False)


def warm_start(network, path):
    exported = ExportedQ.load(path, ACTION_ORDER)
    with torch.no_grad():
        for layer, (weights, bias) in zip((network[0], network[2], network[4]), exported.layers):
            layer.weight.copy_(torch.as_tensor(weights))
            layer.bias.copy_(torch.as_tensor(bias))


@dataclass(frozen=True)
class Transition:
    observation: tuple
    action: int
    reward: float
    next_observation: tuple | None
    next_legal: tuple


class ReplayBuffer:
    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("Replay capacity must be positive")
        self.capacity = capacity
        self.items = []
        self.cursor = 0

    def __len__(self):
        return len(self.items)

    def append(self, transition):
        if len(self.items) < self.capacity:
            self.items.append(transition)
        else:
            self.items[self.cursor] = transition
        self.cursor = (self.cursor + 1) % self.capacity

    def sample(self, size, rng):
        return rng.sample(self.items, size)


def double_dqn_targets(online, target, reward, successor, next_legal, continuing, gamma):
    """The online net selects a legal action, and the target net evaluates it."""
    with torch.no_grad():
        values = reward.clone()
        if continuing.any():
            legal = next_legal[continuing]
            if not legal.any(dim=1).all():
                raise ValueError("Every continuing replay state needs a legal action")
            states = successor[continuing]
            actions = online(states).masked_fill(~legal, -torch.inf).argmax(dim=1, keepdim=True)
            values[continuing] += gamma * target(states).gather(1, actions).squeeze(1)
        return values


class DoubleDQN:
    def __init__(self, online, learning_rate, gamma, sync_interval):
        self.online = online
        self.device = next(online.parameters()).device
        self.target = make_network().to(self.device).eval()
        self.target.requires_grad_(False)
        self.target.load_state_dict(online.state_dict())
        self.optimizer = torch.optim.Adam(online.parameters(), lr=learning_rate)
        self.gamma = gamma
        self.sync_interval = sync_interval
        self.steps = 0

    def update(self, batch):
        obs = torch.tensor([item.observation for item in batch], dtype=torch.float32, device=self.device)
        actions = torch.tensor([item.action for item in batch], dtype=torch.long, device=self.device)
        rewards = torch.tensor([item.reward for item in batch], dtype=torch.float32, device=self.device)
        continuing = torch.tensor([item.next_observation is not None for item in batch], device=self.device)
        successors = torch.tensor([item.next_observation or (0.,) * OBS_DIM for item in batch],
                                  dtype=torch.float32, device=self.device)
        legal = torch.tensor([item.next_legal for item in batch], dtype=torch.bool, device=self.device)
        targets = double_dqn_targets(self.online, self.target, rewards, successors, legal, continuing, self.gamma)
        predicted = self.online(obs).gather(1, actions[:, None]).squeeze(1)
        loss = F.smooth_l1_loss(predicted, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.steps += 1
        if self.steps % self.sync_interval == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.detach())


def check_observation(observation, legal):
    if (observation is None or len(observation) != OBS_DIM or not all(map(isfinite, observation))
            or tuple(observation[-15:]) != tuple(legal) or not any(legal)):
        raise ValueError("Invalid observation or legality encoding")


def read_episode(path, validated):
    """Accept only complete collection files with matching V3-B manifests."""
    manifest = json.loads((path.parents[1] / "manifest.json").read_text())
    summary = json.loads(path.with_name("summary.json").read_text())
    seed = summary["runtime"]["seed"]
    if (type(seed) is not int or seed not in manifest["seeds"] or set(manifest["seeds"]).intersection(FORMAL_SEEDS)
            or manifest["variant"] != "v3-b" or manifest["search_workers"] != 1
            or manifest["action_order"] != [list(action) for action in ACTION_ORDER]
            or manifest["experience"]["observation_version"] != OBS_VERSION
            or summary["disposition"] == "Runtime Error"):
        raise ValueError(f"Incompatible collection metadata for {path}")
    if validated is not None and (manifest["restore"] != "fork" or manifest["experience"]["mode"] != "baseline"
                                  or manifest["search"]["iterations"] != validated):
        raise ValueError("Rank pretraining requires approved unpruned Fork/COW MCTS data")
    previous = None
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            legal = row["legal_mask"]
            successor_legal = row["next_legal_mask"]
            action = row["executed_action"]
            if (row["version"] != EXPERIENCE_VERSION or row["observation_version"] != OBS_VERSION
                    or type(row["sumo_seed"]) is not int or seed != row["sumo_seed"]
                    or row["mode"] != manifest["experience"]["mode"]
                    or len(legal) != 15 or len(successor_legal) != 15
                    or any(type(flag) is not bool for flag in (*legal, *successor_legal))
                    or type(action) is not int or not 0 <= action < 15 or not legal[action]):
                raise ValueError(f"Invalid experience row in {path}")
            check_observation(row["observation"], legal)
            if row["terminal_reason"] is None:
                check_observation(row["next_observation"], successor_legal)
            elif row["next_observation"] is not None or any(successor_legal):
                raise ValueError("Terminal experience must not bootstrap")
            if previous is not None and (previous["next_observation"] != row["observation"]
                                         or previous["step"] + manifest["macro_steps"] != row["step"]):
                raise ValueError(f"Non-contiguous macro experience in {path}")
            previous = row
            yield row


def ranking_examples(rows, budget):
    """Pairwise supervision from visited, legal actions with distinct MCTS means."""
    examples = []
    for row in rows:
        legal, visits, scores = row["legal_mask"], row["visits"], row["mcts_q"]
        if row["iterations"] != budget or any(allowed and not n for allowed, n in zip(legal, visits)):
            continue
        observed = [(index, score) for index, (allowed, score) in enumerate(zip(legal, scores))
                    if allowed and score is not None and isfinite(score)]
        pairs = [(a, b) for a, value in observed for b, other in observed if value > other]
        if pairs:
            examples.append((row["observation"], pairs))
    return examples


def train_rank(network, examples, rng, args):
    optimizer = torch.optim.Adam(network.parameters(), lr=args.learning_rate)
    device = next(network.parameters()).device
    for _ in range(args.updates):
        examples_batch = rng.sample(examples, min(args.batch_size, len(examples)))
        features = torch.tensor([obs for obs, _ in examples_batch], dtype=torch.float32, device=device)
        scores = network(features)
        losses = []
        for predicted, (_, pairs) in zip(scores, examples_batch):
            first, second = zip(*pairs)
            losses.append(F.softplus(predicted[list(second)] - predicted[list(first)]).mean())
        loss = torch.stack(losses).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return float(loss.detach())


class MacroObjective:
    def __init__(self, spec):
        self.time = spec["time_cost_per_second"]
        self.risk = spec["front_risk_cost_per_second"]
        self.terminal = spec["terminal_rewards"]
        if (set(self.terminal) != {"Arrived", *TERMINAL_FAILURES}
                or any(not isfinite(x) or x < 0 for x in (self.time, self.risk))
                or not all(map(isfinite, self.terminal.values()))):
            raise ValueError("Specify finite costs and one reward for every actual terminal reason")

    def transition(self, row):
        observed = row["reward"]
        terminal = row["terminal_reason"]
        elapsed, risk = observed["elapsed_s"], observed["front_risk_s"]
        if not 0. < elapsed <= .5 or not 0. <= risk <= elapsed:
            raise ValueError("Invalid realized macro reward inputs")
        reward = -self.time * elapsed - self.risk * risk
        if terminal is not None:
            reward += self.terminal[terminal]
        successor = row["next_observation"]
        return Transition(tuple(row["observation"]), row["executed_action"], reward,
                          None if successor is None else tuple(successor), tuple(row["next_legal_mask"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for stage in ("init", "pretrain", "ddqn"):
        cmd = stages.add_parser(stage)
        cmd.add_argument("--output", type=Path, required=True)
        cmd.add_argument("--seed", type=int, required=True)
        cmd.add_argument("--device", default="cpu")
        if stage != "init":
            cmd.add_argument("--data", type=Path, nargs="+", required=True, help="Episode experience.jsonl files")
            cmd.add_argument("--updates", type=int, required=True)
            cmd.add_argument("--batch-size", type=int, default=64)
            cmd.add_argument("--learning-rate", type=float, default=1e-4)
        if stage == "pretrain":
            cmd.add_argument("--expert-approval", type=Path, required=True,
                             help="Reviewed JSON with iteration budget and allowlisted episode SHA-256 hashes.")
        if stage == "ddqn":
            cmd.add_argument("--initial", type=Path, required=True)
            cmd.add_argument("--reward-spec", type=Path, required=True)
            cmd.add_argument("--gamma", type=float, required=True, help="Discount per 0.5 s macro.")
            cmd.add_argument("--target-sync", type=int, default=1000, help="Hard sync in optimizer updates.")
            cmd.add_argument("--capacity", type=int, default=100000)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    if args.stage != "init" and (min(args.updates, args.batch_size) < 1
                                 or not 0 < args.learning_rate < float("inf")):
        parser.error("Use positive finite training settings")
    if args.stage == "ddqn" and (not 0 <= args.gamma <= 1 or min(args.target_sync, args.capacity) < 1):
        parser.error("Invalid Double DQN settings")
    torch.manual_seed(args.seed)
    rng = Random(args.seed)
    network = make_network().to(args.device)
    metadata = dict(stage=args.stage, seed=args.seed, device=args.device)
    if args.stage == "init":
        publish(network, args.output, metadata)
        return

    data_hashes = {path.resolve(): sha256(path) for path in args.data}
    if len(set(data_hashes.values())) != len(args.data):
        parser.error("Use distinct experience files")
    metadata.update(data={str(path): sha for path, sha in data_hashes.items()}, updates=args.updates,
                    batch_size=args.batch_size, learning_rate=args.learning_rate)
    if args.stage == "pretrain":
        approval = json.loads(args.expert_approval.read_text())
        budget = approval["iterations"]
        if (type(budget) is not int or budget <= 20 or not approval["evidence"]
                or not set(data_hashes.values()) <= set(approval["experience_sha256"])):
            parser.error("Pretraining requires a reviewed reference budget and allowlisted data")
        examples = [item for path in data_hashes for item in ranking_examples(read_episode(path, budget), budget)]
        if not examples:
            parser.error("No fully searched roots with an informative action ranking")
        loss = train_rank(network, examples, rng, args)
        metadata.update(objective="pairwise_visited_mcts_mean", roots=len(examples), teacher_iterations=budget,
                        expert_approval_sha256=sha256(args.expert_approval))
    else:
        initial_sha = sha256(args.initial)
        warm_start(network, args.initial)
        reward_spec = json.loads(args.reward_spec.read_text())
        objective = MacroObjective(reward_spec)
        replay = ReplayBuffer(args.capacity)
        actions = Counter()
        for path in data_hashes:
            for row in read_episode(path, None):
                replay.append(objective.transition(row))
                actions[row["executed_action"]] += 1
        if len(replay) < args.batch_size:
            parser.error("Fewer replay items than the requested batch size")
        trainer = DoubleDQN(network, args.learning_rate, args.gamma, args.target_sync)
        for _ in range(args.updates):
            loss = trainer.update(replay.sample(args.batch_size, rng))
        metadata.update(objective="realized_macro_reward", reward=reward_spec, initial_sha256=initial_sha,
                        gamma=args.gamma, target_sync=args.target_sync, replay_items=len(replay),
                        executed_action_counts=dict(actions))
    publish(network, args.output, dict(**metadata, last_loss=loss))


if __name__ == "__main__":
    main()
