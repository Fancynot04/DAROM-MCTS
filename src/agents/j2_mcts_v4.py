"""Shared V4-A policy and (discounted arrival, failure) value outputs."""

import torch
from torch import nn
from torch.nn import functional as F


class PolicyValue(nn.Module):
    def __init__(self, obs_dim):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(obs_dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        self.policy = nn.Linear(256, 15)
        self.value = nn.Linear(256, 2)

    def forward(self, obs, legal):
        if not legal.any(dim=-1).all():
            raise ValueError("Observation has no legal action")
        hidden = self.shared(obs)
        logits = self.policy(hidden).masked_fill(~legal, -torch.inf)
        return logits, self.value(hidden).sigmoid()

    def losses(self, obs, legal, pi, targets):
        logits, estimates = self(obs, legal)
        # Avoid 0 * -inf for masked actions. Zero-mass rows supply only value labels.
        valid = pi.sum(-1) > 0
        logp = F.log_softmax(logits, -1).masked_fill(~legal, 0.)
        policy = -(pi * logp).sum() / valid.sum().clamp_min(1)
        success, failure = F.mse_loss(estimates, targets, reduction="none").mean(0).unbind()
        return policy, success, failure

def load_model(checkpoint, version, obs_dim):
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (data["version"], data["obs_dim"]) != (version, obs_dim):
        raise ValueError("Incompatible observation/outcome contract")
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
            conn.send([(item[0], policies[i], values[i], values[value_rows[i]]) if len(item) == 4
                       else (item[0], policies[i], values[i]) for i, item in enumerate(batch)])


if __name__ == "__main__":
    import sys
    from multiprocessing.connection import Connection

    fd, checkpoint, version, dim, batch_size, wait_ms = sys.argv[1:]
    torch.set_num_threads(1)
    with Connection(int(fd)) as stream:
        serve(stream, load_model(checkpoint, version, int(dim)), int(batch_size), float(wait_ms))
