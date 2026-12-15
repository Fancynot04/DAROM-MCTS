"""Shared V4-A policy and discounted arrival and failure values."""

import warnings

import torch
from torch import nn
from torch.nn import functional as F


_UNSPECIFIED = object()


class PolicyValue(nn.Module):
    def __init__(self, obs_dim):
        super().__init__()
        self.obs198_dropout = 0.
        self.mask_rng = None
        self.masked_rows = 0
        self.shared = nn.Sequential(nn.Linear(obs_dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        self.policy = nn.Linear(256, 15)
        self.value = nn.Linear(256, 2)

    def forward(self, obs, legal):
        if not legal.any(dim=-1).all():
            raise ValueError("Observation has no legal action")
        if self.training and self.obs198_dropout:
            # Raw acceleration is already normalized. Keep surviving values at their original scale.
            mask = torch.rand(obs.shape[:-1], device=obs.device, generator=self.mask_rng) < self.obs198_dropout
            obs = obs.clone()
            obs[..., 198].masked_fill_(mask, 0.)
            self.masked_rows += int(mask.sum())
        hidden = self.shared(obs)
        logits = self.policy(hidden).masked_fill(~legal, -torch.inf)
        return logits, self.value(hidden).sigmoid()

    def losses(self, obs, legal, pi, targets, s_weights=None):
        logits, estimates = self(obs, legal)
        # Avoid 0 * -inf for masked actions. Zero-mass rows supply only value labels.
        valid = pi.sum(-1) > 0
        logp = F.log_softmax(logits, -1).masked_fill(~legal, 0.)
        policy = -(pi * logp).sum() / valid.sum().clamp_min(1)
        success, failure = F.mse_loss(estimates, targets, reduction="none").unbind(-1)
        if s_weights is None:
            return policy, success.mean(), failure.mean()
        if s_weights.shape != success.shape:
            raise ValueError("Expected one S weight per sample")
        # Normalize first so even very small weights have finite gradients.
        mass = s_weights.sum()
        weights = s_weights / torch.where(mass > 0, mass, torch.ones_like(mass))
        return policy, (weights * success).sum(), failure.mean()


def load_model(checkpoint, version, obs_dim, *, expected_tau_s=None, expected_fail_decay_scale=_UNSPECIFIED):
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (data["version"], data["obs_dim"]) != (version, obs_dim):
        raise ValueError("Incompatible observation/outcome contract")
    speed = data.get("speed_time_scale", data.get("success_tau_s", 250.))
    if expected_tau_s is not None and speed != expected_tau_s:
        raise ValueError("Checkpoint speed_time_scale (success_tau_s) differs from the search discount")
    if expected_fail_decay_scale is not _UNSPECIFIED:
        if "fail_decay_scale" not in data and expected_fail_decay_scale is not None:
            warnings.warn("Legacy checkpoint used undiscounted F. Search now discounts F.", stacklevel=2)
        elif data.get("fail_decay_scale") != expected_fail_decay_scale:
            raise ValueError("Checkpoint fail_decay_scale differs from the search discount")
    model = PolicyValue(obs_dim)
    model.load_state_dict(data["model"])
    return model


def serve(conn, model, batch_size, wait_ms):
    """Collect independent leaves until full or the first leaf's deadline."""
    from time import perf_counter

    model.eval()
    conn.send("ready")
    with torch.inference_mode():
        while (first := conn.recv()) is not None:
            deadline = perf_counter() + wait_ms / 1000.
            batch = [first]
            while len(batch) < batch_size and conn.poll(max(0., deadline - perf_counter())):
                item = conn.recv()
                if item is None:
                    return
                batch.append(item)
            # One request per leaf. A rollout adds a value row to the same
            # forward pass, keeping the policy aligned with the actual tree state.
            inputs = [item[1:3] for item in batch]
            value_rows = list(range(len(batch)))
            for i, item in enumerate(batch):
                if len(item) == 4:
                    value_rows[i] = len(inputs)
                    inputs.append(item[3])
            obs, masks = zip(*inputs)
            logits, values = model(torch.tensor(obs, dtype=torch.float32), torch.tensor(masks, dtype=torch.bool))
            policies = logits[:len(batch)].softmax(-1).tolist()
            values = values.tolist()
            conn.send([(item[0], policies[i], values[value_rows[i]]) for i, item in enumerate(batch)])


if __name__ == "__main__":
    import sys
    from multiprocessing.connection import Connection

    fd, checkpoint, version, dim, batch_size, wait_ms, speed, failure = sys.argv[1:]
    torch.set_num_threads(1)
    with Connection(int(fd)) as stream:
        model = load_model(checkpoint, version, int(dim), expected_tau_s=float(speed),
                           expected_fail_decay_scale=None if failure == "None" else float(failure))
        serve(stream, model, int(batch_size), float(wait_ms))
