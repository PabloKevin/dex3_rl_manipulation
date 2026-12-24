"""PPO for the leg fine-tune: the actor starts as the HAU policy (scripts/train.py loads it), so exploration is small,
the learning rate fixed and low; the first WARMUP iterations train only the critic (actor frozen)."""
from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class G1LegFTPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 50
    experiment_name = "g1_legft"
    run_name = ""
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.15,                   # action units (target = q0 + 0.25 a): ~0.04 rad
        actor_obs_normalization=False,         # the HAU normalisation is folded into the first layer
        critic_obs_normalization=True,
        actor_hidden_dims=[512, 256, 128],     # = the HAU MLP
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
