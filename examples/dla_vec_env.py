"""dla_vec_env.py - the resource-arena env behind a VecEnv interface.

The numpy reference and the training loop keep their shape:
    obs  (N, 2, 14) float32
    rew  (N, 2)     float32
    done (N,)       float32

obs/rew/done are views into the arena, so reading them costs nothing extra;
the only copy across the bus is the arena itself, once per step.
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))

import hypha_py
from hypha_runtime import Runtime

import dla_env


class DlaVecEnv:
    def __init__(self, n_envs=1024, backend="cuda", seed=0, source=None):
        self.n = n_envs
        self.backend = backend
        src = source or (HERE / "dla_env.py").read_text(encoding="utf-8")
        blob, names = hypha_py.compile_source(src)
        self.rt = Runtime(backend=backend, lanes=n_envs)
        self.mod = self.rt.load(blob)
        self.func = names.index("env_step")
        self.a, self.arena = dla_env.make_arena(n_envs)
        self.obs = self.a.view("obs", self.arena).reshape(n_envs, 2, dla_env.OBS_DIM)
        self.rew = self.a.view("rew", self.arena).reshape(n_envs, 2)
        self.done = self.a.view("done", self.arena).reshape(n_envs)
        self.act = self.a.view("act", self.arena).reshape(n_envs, 2)

    def reset(self, seed=0):
        rng = np.random.default_rng(seed)
        env = self.a.view("env", self.arena)
        env[:] = 0.0
        for k in range(self.n):
            at = k * 16
            env[at + 0] = rng.uniform(0.1, 0.9)
            env[at + 1] = rng.uniform(0.1, 0.9)
            env[at + 6] = rng.uniform(0.1, 0.9)
            env[at + 7] = rng.uniform(0.1, 0.9)
            env[at + 12] = rng.uniform(0.1, 0.9)
            env[at + 13] = rng.uniform(0.1, 0.9)
            env[at + 4] = 1.0
            env[at + 10] = 1.0
            env[at + 5] = 1.0
            env[at + 11] = 1.0
        self.act[:] = 0
        self.rt.run(self.mod, self.arena, self.func)
        return self.obs

    def step(self, actions):
        self.act[:] = np.asarray(actions, dtype=np.int32).reshape(self.n, 2)
        traps, _, _ = self.rt.run(self.mod, self.arena, self.func)
        if traps:
            raise RuntimeError("%d lanes trapped" % traps)
        return self.obs, self.rew, self.done, {}

    def close(self):
        self.rt.unload(self.mod)