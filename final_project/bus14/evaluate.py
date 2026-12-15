"""Unified evaluation on fixed test scenarios of bus14 (l2rpn_case14_sandbox).

Every method (baselines and trained RL agents) is evaluated in exactly the same way:
same environment construction (RL2Grid's auxiliary_make_env), same scenarios, same seed, and the
same step count (env.nb_time_step, which includes the step on which the grid fails, like the
grid2op Runner used for do_nothing_baseline.csv).

Usage (run with the rl2grid conda env):
    python evaluate.py do_nothing
    python evaluate.py reco_powerline
    python evaluate.py RL2Grid/checkpoint/final_PPO_bus14_....tar          # final model
    python evaluate.py RL2Grid/checkpoint/snapshots/<run>/step_000500000.tar  # a snapshot
Options:
    --scenarios 0000 0001 ...   test scenarios (default 0000-0009)
    --seed 0                    reset seed for every scenario (default 0)
    --name NAME                 name of the output CSV (default: derived from the agent)
    --out-dir DIR               output folder (default: results/)
Output: <out-dir>/<name>.csv  (scenario, steps_survived, max_steps, survival_rate)
For the official result and the test-set learning curve of a training run, use make_test_curve.py.

Notes on RL agents
- The policy acts greedily with the model's own get_eval_action (as RL2Grid's evaluator does).
  For SAC this RL2Grid function samples from the policy, so the torch seed is fixed for reproducibility.
- Observations are normalised with the statistics saved in the checkpoint ('obs_rms', pooled over the
  parallel copies) and kept frozen. RL2Grid's own in-training evaluator instead lets a fresh
  normaliser adapt during evaluation.
- If the run used a heuristic (idle / recovery), the same heuristic wrapper is used here.
"""
import argparse
import csv
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "RL2Grid"))

import numpy as np  # noqa: E402
import torch as th  # noqa: E402
from grid2op.Agent import DoNothingAgent, RecoPowerlineAgent  # noqa: E402
from grid2op.gym_compat import GymEnv  # noqa: E402

from env.config import get_env_args  # noqa: E402
from env.heuristic import GridOp  # noqa: E402
from env.utils import auxiliary_make_env  # noqa: E402

TEST_SCENARIOS = [f"{i:04d}" for i in range(10)]
BASELINES = {"do_nothing": DoNothingAgent, "reco_powerline": RecoPowerlineAgent}


# ----------------------------------------------------------------------------- environment
def default_env_args():
    """RL2Grid environment arguments for bus14 / topology / difficulty 0, no heuristic."""
    saved_argv = sys.argv
    sys.argv = [saved_argv[0]]          # get_env_args() parses sys.argv; use its defaults
    args = get_env_args()
    sys.argv = saved_argv
    args.env_id, args.action_type, args.difficulty = "bus14", "topology", 0
    args.use_heuristic, args.seed = False, 0
    return args


def make_env(args):
    """Build the env like RL2Grid does and return (heuristic wrapper or None, inner GymEnv)."""
    args.exclude_chronics = []           # the test scenarios must be reachable here
    gym_env, _ = auxiliary_make_env(args)
    heur, env = None, gym_env
    while not isinstance(env, GymEnv):   # peel off NormalizeObservation / RecordEpisodeStatistics / GridOp
        if isinstance(env, GridOp):
            heur = env
        env = env.env
    return heur, env


# ----------------------------------------------------------------------------- RL policy
class _Spaces:
    """Minimal stand-in for a vector env: the RL2Grid networks only read these two attributes."""
    def __init__(self, env):
        self.single_observation_space = env.observation_space
        self.single_action_space = env.action_space


def load_policy(ckpt, env):
    args, spaces = ckpt["args"], _Spaces(env)
    alg = args.alg.upper()
    if alg == "PPO":
        from alg.ppo.agent import Agent
        net = Agent(spaces, args, False)
        net.actor.load_state_dict(ckpt["actor"])
    elif alg == "DQN":
        from alg.dqn.agent import QNetwork
        net = QNetwork(spaces, args)
        net.load_state_dict(ckpt["qnet"])
    elif alg == "SAC":
        from alg.sac.agent import Actor
        net = Actor(spaces, args, False)
        net.load_state_dict(ckpt["actor"])
    else:
        raise ValueError(f"unsupported algorithm {alg}")
    net.eval()
    return net


def make_normaliser(ckpt):
    """Frozen observation normalisation, pooled over the parallel copies saved in the checkpoint."""
    if not getattr(ckpt["args"], "norm_obs", True):
        return lambda o: np.asarray(o, dtype=np.float32)
    saved = ckpt.get("obs_rms")
    if not saved:
        raise ValueError("checkpoint has no 'obs_rms' (made before our modification); cannot normalise")
    c = np.array([s["count"] for s in saved])[:, None]
    m = np.stack([s["mean"] for s in saved])
    v = np.stack([s["var"] for s in saved])
    mean = (c * m).sum(0) / c.sum()
    var = (c * (v + (m - mean) ** 2)).sum(0) / c.sum()
    std = np.sqrt(var + 1e-8)          # same epsilon as gymnasium's NormalizeObservation
    return lambda o: ((np.asarray(o) - mean) / std).astype(np.float32)


def run_rl_episode(policy, norm, heur, env, scenario, seed):
    def act(gym_obs):
        with th.no_grad():
            return int(policy.get_eval_action(th.tensor(norm(gym_obs))).item())

    options = {"time serie id": scenario}
    if heur is None:                                  # vanilla: the agent acts at every step
        obs, _ = env.reset(seed=seed, options=options)
        done = False
        while not done:
            obs, _, terminated, truncated, _ = env.step(act(obs))
            done = terminated or truncated
    else:                                             # heuristic: same logic as GridOp.reset / step
        env.reset(seed=seed, options=options)
        heur.ep_reward, heur.ep_rewards = 0.0, np.zeros(heur.n_rewards)
        done = False
        if not heur._risk_overflow:
            done = heur.apply_actions()[0]  # (done, info[, heuristic_reward]) since the 2026-12-01 merge of Frank's patch
        while not done:
            _, _, done, _, _ = heur.step(act(heur.observation_space.to_gym(heur._obs)))
    g2op_env = env.init_env
    return g2op_env.nb_time_step, g2op_env.max_episode_duration()


# ----------------------------------------------------------------------------- baselines
def run_baseline_episode(agent_cls, env, scenario, seed):
    g2op_env = env.init_env
    agent = agent_cls(g2op_env.action_space)
    obs = g2op_env.reset(seed=seed, options={"time serie id": scenario})
    reward, done = 0.0, False
    while not done:
        obs, reward, done, _ = g2op_env.step(agent.act(obs, reward, done))
    return g2op_env.nb_time_step, g2op_env.max_episode_duration()


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("agent", help="do_nothing | reco_powerline | path to an RL2Grid checkpoint (.tar)")
    parser.add_argument("--scenarios", nargs="+", default=TEST_SCENARIOS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default=None)
    parser.add_argument("--out-dir", default=os.path.join(ROOT, "results"))
    opts = parser.parse_args()

    th.set_num_threads(1)
    th.manual_seed(opts.seed)
    np.random.seed(opts.seed)

    if opts.agent in BASELINES:
        name = opts.name or opts.agent
        _, env = make_env(default_env_args())
        run = lambda sc: run_baseline_episode(BASELINES[opts.agent], env, sc, opts.seed)  # noqa: E731
        info = opts.agent
    else:
        ckpt = th.load(opts.agent, weights_only=False)
        args = ckpt["args"]
        heur, env = make_env(args)
        policy, norm = load_policy(ckpt, env), make_normaliser(ckpt)
        run = lambda sc: run_rl_episode(policy, norm, heur, env, sc, opts.seed)  # noqa: E731
        run_dir = os.path.basename(os.path.dirname(opts.agent))
        base = os.path.splitext(os.path.basename(opts.agent))[0]
        name = opts.name or (f"{run_dir}_{base}" if base.startswith("step_") else base)
        heuristic = (args.heuristic_type if args.use_heuristic else "none")
        info = f"{args.alg} | heuristic: {heuristic} | trained steps: {ckpt['global_step']:,}"

    print(f"Evaluating {info} on {len(opts.scenarios)} scenarios")
    rows, t0 = [], time.time()
    for sc in opts.scenarios:
        steps, max_steps = run(sc)
        rows.append([sc, steps, max_steps, steps / max_steps])
        print(f"  scenario {sc}: survived {steps:5d} / {max_steps} steps ({steps / max_steps:6.1%})")
    mean = np.mean([r[3] for r in rows])
    print(f"Mean survival rate: {mean:.1%}  (mean steps {np.mean([r[1] for r in rows]):.1f}; "
          f"{time.time() - t0:.0f} s)")

    out_dir = opts.out_dir
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{name}.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "steps_survived", "max_steps", "survival_rate"])
        w.writerows([[r[0], r[1], r[2], f"{r[3]:.4f}"] for r in rows])
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
