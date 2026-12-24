"""Fine-tune the HAU leg policy with RSL-RL (G1-LegFT-v0).

The actor is loaded from the HAU .npz (normalisation folded in, exact); the first --warmup iterations update only the
critic (actor + action std frozen), then both at the configured (low, fixed) learning rate. Every checkpoint is also
exported to the HAU .npz format (<run>/npz/legft_<it>.npz), loadable by their runtime and by the bench (--loco).
Logs: g1_legft/logs/rsl_rl/g1_legft/<date>_<run_name>/.

  PY=~/miniconda3/envs/env_isaaclab/bin/python
  $PY -u g1_legft/scripts/train.py --headless --num_envs 4096 --max_iterations 1500 --warmup 100 --run_name v1
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cli_args  # noqa: E402  isort: skip

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--task", type=str, default="G1-LegFT-v0")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--warmup", type=int, default=100, help="critic-only iterations at the start (actor frozen)")
parser.add_argument("--critic_lr", type=float, default=1.0e-3, help="learning rate during the critic warm-up")
parser.add_argument("--npz", type=str, default=None, help="HAU policy to start from (default: g1_legft.hau.DEFAULT_NPZ)")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import time  # noqa: E402
from datetime import datetime  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
os.chdir(REPO)
import g1_legft  # noqa: E402, F401
from g1_legft import hau  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_tasks.utils import get_checkpoint_path  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


class ExportingRunner(OnPolicyRunner):
    """save() also writes the actor as a HAU .npz."""

    hau_P = None

    def save(self, path, infos=None):
        super().save(path, infos)
        try:
            d = os.path.join(os.path.dirname(path), "npz")
            os.makedirs(d, exist_ok=True)
            it = os.path.splitext(os.path.basename(path))[0].replace("model_", "")
            hau.export_npz(self.alg.policy.actor, self.hau_P, os.path.join(d, f"legft_{it}.npz"),
                           note=f"g1_legft fine-tune of {self.hau_src}, iteration {it}")
        except Exception as e:  # never lose a training run to the export
            print(f"[legft] npz export failed: {e}", flush=True)


def set_actor_trainable(policy, on: bool):
    for p in policy.actor.parameters():
        p.requires_grad_(on)
    for name in ("std", "log_std"):
        if hasattr(policy, name):
            getattr(policy, name).requires_grad_(on)


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    log_root = os.path.abspath(os.path.join(REPO, "g1_legft", "logs", "rsl_rl", agent_cfg.experiment_name))
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{agent_cfg.run_name}" if agent_cfg.run_name else "")
    log_dir = os.path.join(log_root, log_dir)
    env_cfg.log_dir = log_dir
    print(f"[legft] logging to {log_dir}", flush=True)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    npz = args_cli.npz or hau.DEFAULT_NPZ
    ExportingRunner.hau_P = hau.load(npz)
    ExportingRunner.hau_src = os.path.basename(npz)
    runner = ExportingRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    if agent_cfg.resume:
        path = get_checkpoint_path(log_root, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[legft] resuming from {path}", flush=True)
        runner.load(path)
        warmup = 0
    else:
        hau.load_into_actor(runner.alg.policy.actor, ExportingRunner.hau_P)
        print(f"[legft] actor <- {npz} (normalisation folded in)", flush=True)
        warmup = max(0, min(args_cli.warmup, agent_cfg.max_iterations))
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    t0 = time.time()
    lr = agent_cfg.algorithm.learning_rate
    if warmup:
        print(f"[legft] critic warm-up: {warmup} iterations, actor frozen, lr {args_cli.critic_lr}", flush=True)
        set_actor_trainable(runner.alg.policy, False)
        for g in runner.alg.optimizer.param_groups:
            g["lr"] = args_cli.critic_lr
        runner.alg.learning_rate = args_cli.critic_lr
        runner.learn(num_learning_iterations=warmup, init_at_random_ep_len=True)
        runner.current_learning_iteration += 1      # learn() leaves it at its last iteration, not the next one
        set_actor_trainable(runner.alg.policy, True)
        for g in runner.alg.optimizer.param_groups:
            g["lr"] = lr
        runner.alg.learning_rate = lr
        print(f"[legft] warm-up done, actor training at lr {lr}", flush=True)
    rest = agent_cfg.max_iterations - warmup
    if rest > 0:
        runner.learn(num_learning_iterations=rest, init_at_random_ep_len=not warmup)
    print(f"Training time: {round(time.time() - t0, 2)} seconds", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
