"""dla_train.py - the platform showcase: the resource-arena env on the GPU,
a PyTorch policy on the host, REINFORCE in between.

This is the "how you would use Hypha for an RL project" example, not a tuned
trainer: the point is that the environment is a Hypha kernel, the observation is
a numpy view into the arena, and the training loop only needed a one-line env
swap.

    python examples/dla_train.py --envs 512 --updates 60
"""
import argparse
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "python"))

import torch
import torch.nn as nn

from dla_vec_env import DlaVecEnv

OBS = 14
N_ACT = 5


class Policy(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(OBS, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, N_ACT),
        )

    def forward(self, obs):
        return self.net(obs)


def train_one(envs=512, updates=60, steps=300, gamma=0.99, lr=3e-3, seed=0):
    torch.manual_seed(seed)
    env = DlaVecEnv(envs, backend="cuda")
    env.reset(seed)

    policy = Policy()
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    rng = np.random.default_rng(seed + 1)

    history = []
    t_start = time.perf_counter()
    for u in range(1, updates + 1):
        logps, rewards, dones, entropies = [], [], [], []
        for t in range(steps):
            obs = np.ascontiguousarray(env.obs).reshape(envs * 2, OBS)
            x = torch.from_numpy(obs.astype(np.float32))
            logits = policy(x)
            dist = torch.distributions.Categorical(logits=logits)
            act = dist.sample()
            logps.append(dist.log_prob(act))
            entropies.append(dist.entropy())
            actions = act.numpy().reshape(envs, 2)
            _, rew, done, _ = env.step(actions)
            rewards.append(torch.from_numpy(np.ascontiguousarray(rew).reshape(envs * 2).astype(np.float32)))
            dones.append(torch.from_numpy(np.ascontiguousarray(done).reshape(envs).astype(np.float32)))

        # discounted returns over the rollout, reset per environment at done
        R = torch.zeros(envs * 2)
        returns = []
        for t in reversed(range(steps)):
            done_t = dones[t].unsqueeze(1).repeat(1, 2).reshape(envs * 2)
            R = rewards[t] + gamma * R * (1.0 - done_t)
            returns.append(R)
        returns.reverse()
        G = torch.stack(returns)
        lp = torch.stack(logps)
        ent = torch.stack(entropies)

        adv = (G - G.mean()) / (G.std() + 1e-8)
        loss = -(lp * adv.detach()).mean() - 0.01 * ent.mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        with torch.no_grad():
            ep_reward = float(G[0].mean())
        history.append(ep_reward)
        if u % 10 == 0 or u == 1:
            elapsed = time.perf_counter() - t_start
            print("update %3d  mean return %6.2f  entropy %.3f  %.0f env-steps/s"
                  % (u, ep_reward, float(ent.mean()), envs * steps * u / elapsed))
    env.close()
    return history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--updates", type=int, default=60)
    ap.add_argument("--steps", type=int, default=300)
    args = ap.parse_args()
    hist = train_one(args.envs, args.updates, args.steps)
    print("first10 %.2f  last10 %.2f" % (np.mean(hist[:10]), np.mean(hist[-10:])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
