"""Policies as torch modules: obs (dv, dy, dx) in, a score out, flap if the score > 0. No biases anywhere."""
import torch
from torch import nn


class Policy(nn.Module):
    def flap(self, obs):
        """One observation (dv, dy, dx) in, True if the bird should flap."""
        return self(torch.tensor(obs)).item() > 0

    def weights(self):
        return [p.detach().tolist() for p in self.parameters()]


class Neuron(Policy):
    """s = w_dv*dv + w_dy*dy + w_dx*dx."""

    def __init__(self, generator=None):
        super().__init__()
        self.linear = nn.Linear(3, 1, bias=False)
        nn.init.uniform_(self.linear.weight, -1.0, 1.0, generator=generator)

    def forward(self, x):
        return self.linear(x).squeeze(-1)

    def weights(self):
        return self.linear.weight.detach().flatten().tolist()


class HiddenLayer(Policy):
    """s = w_out . tanh(W_hidden @ (dv, dy, dx))."""

    def __init__(self, hidden=4, generator=None):
        super().__init__()
        self.hidden = nn.Linear(3, hidden, bias=False)
        self.out = nn.Linear(hidden, 1, bias=False)
        for layer in (self.hidden, self.out):
            nn.init.uniform_(layer.weight, -1.0, 1.0, generator=generator)

    def forward(self, x):
        return self.out(torch.tanh(self.hidden(x))).squeeze(-1)


def save(model, path):
    hidden = model.hidden.out_features if isinstance(model, HiddenLayer) else 0
    torch.save({"hidden": hidden, "state_dict": model.state_dict()}, path)


def load(path):
    ckpt = torch.load(path)
    model = HiddenLayer(ckpt["hidden"]) if ckpt["hidden"] else Neuron()
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()
