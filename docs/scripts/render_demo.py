"""Export an episode of a trained multi-agent policy as GIF and interactive HTML page.

Loads an RLlib checkpoint written by ``train_rllib.py`` and runs it greedily (mode, not sampled)
for one episode. The GIF is shown in the README; the HTML page is published with the docs.

Usage::

    python docs/scripts/render_demo.py ~/ray_results/mobile-env-medium-ma/checkpoint_final
"""

import argparse
from pathlib import Path

import gymnasium
import numpy as np
import torch
from ray.rllib.algorithms.algorithm import Algorithm
from ray.rllib.core.columns import Columns
from ray.tune.registry import register_env
from train_rllib import ENV_CONFIG, ENV_NAME, POLICY_ID, register

from mobile_env.visualization import EpisodeRecorder


def record_episode(checkpoint_path: str, seed: int) -> EpisodeRecorder:
    # Algorithm.from_checkpoint() recreates the algorithm's env runners from the checkpointed
    # config, which needs the env registered under its name again, just like train_rllib.py.
    register_env(ENV_NAME, register)
    algo = Algorithm.from_checkpoint(checkpoint_path)
    module = algo.get_module(POLICY_ID)
    action_dist_cls = module.get_inference_action_dist_cls()

    env = gymnasium.make(ENV_NAME, config={**ENV_CONFIG, "seed": seed})
    recorder = EpisodeRecorder(env)

    obs, info = env.reset()
    done = False
    while not done:
        action = {}
        for agent_id, agent_obs in obs.items():
            input_dict = {Columns.OBS: torch.from_numpy(np.array([agent_obs], dtype=np.float32))}
            logits = module.forward_inference(input_dict)[Columns.ACTION_DIST_INPUTS]
            # greedy (mode) action for a clean, reproducible demo instead of a sampled one
            action[agent_id] = int(
                action_dist_cls.from_logits(logits).to_deterministic().sample()[0]
            )

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    env.close()
    algo.stop()
    return recorder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=str, help="path to an RLlib checkpoint directory")
    parser.add_argument("--gif", type=Path, default=Path("docs/images/mobile-env.gif"))
    parser.add_argument("--html", type=Path, default=Path("docs/extra/demo.html"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    recorder = record_episode(args.checkpoint, args.seed)
    title = "mobile-env: trained multi-agent policy on the medium scenario"
    recorder.save_html(args.html, title=title)
    recorder.save_gif(args.gif, steps_per_second=6, frames_per_step=2)
    print(f"wrote {len(recorder.frames)} time steps to {args.gif} and {args.html}")


if __name__ == "__main__":
    main()
