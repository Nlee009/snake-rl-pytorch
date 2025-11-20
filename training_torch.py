import os
import time
import json
from collections import deque

import numpy as np
from tqdm import tqdm

from game_environment import SnakeNumpy
from utils import play_game2

# import our PyTorch agent instead of the Keras one
from agent_torch import DeepQLearningAgentTorch

import torch

# set random seeds
np.random.seed(42)
torch.manual_seed(42)

version = 'v17.1'

# load config from model_config/v17.1.json
with open(f'model_config/{version}.json', 'r') as f:
    m = json.loads(f.read())
    board_size = m['board_size']
    frames = m['frames']
    max_time_limit = m['max_time_limit']
    supervised = bool(m['supervised'])
    n_actions = m['n_actions']
    obstacles = bool(m['obstacles'])
    buffer_size = m['buffer_size']

# number of episodes and logging frequency
episodes = 50_000          # we can reduce for debugging first
log_frequency = 500
games_eval = 8

# create agent
agent = DeepQLearningAgentTorch(
    board_size=board_size,
    frames=frames,
    n_actions=n_actions,
    buffer_size=buffer_size,
    gamma=0.99,
    use_target_net=True,
    version=version,
)

print("Agent is DeepQLearningAgentTorch")

# epsilon setup (same idea as original)
epsilon = 1.0
epsilon_end = 0.01
decay = 0.97
reward_type = "current"
sample_actions = False
n_games_training = 8 * 16

# environment for training and evaluation
env = SnakeNumpy(
    board_size=board_size,
    frames=frames,
    max_time_limit=max_time_limit,
    games=n_games_training,
    frame_mode=True,
    obstacles=obstacles,
    version=version,
)

env_eval = SnakeNumpy(
    board_size=board_size,
    frames=frames,
    max_time_limit=max_time_limit,
    games=games_eval,
    frame_mode=True,
    obstacles=obstacles,
    version=version,
)

def train_loop():
    global epsilon

    rewards_history = []

    # optionally: pre-fill replay buffer like original
    # play_game2 will call agent.move(...) and agent.remember(...)
    print("Filling replay buffer with random policy...")
    _ = play_game2(
        env,
        agent,
        n_actions,
        n_games=n_games_training,
        record=True,
        epsilon=epsilon,          # 1.0 -> random
        verbose=True,
        reset_seed=False,
        frame_mode=True,
        total_frames=n_games_training * 64,
    )

    print("Start training...")
    t0 = time.time()

    for ep in range(1, episodes + 1):
        # decay epsilon
        epsilon = max(epsilon_end, epsilon * decay)

        # play several training games and collect reward
        train_out = play_game2(
            env,
            agent,
            n_actions,
            n_games=n_games_training,
            record=True,
            epsilon=epsilon,
            verbose=False,
            reset_seed=False,
            frame_mode=True,
            total_frames=n_games_training * 8,
        )

        # handle different return formats from play_game2
        if isinstance(train_out, (tuple, list)):
            avg_reward = float(train_out[0])
            avg_score = float(train_out[1]) if len(train_out) > 1 else 0.0
        else:
            avg_reward = float(train_out)
            avg_score = 0.0

        rewards_history.append(avg_reward)


        rewards_history.append(avg_reward)

        # small train step inside agent (for example in agent.remember or a separate call)
        agent.train_step(batch_size=64)

        if ep % log_frequency == 0:
            eval_out = play_game2(
                env_eval,
                agent,
                n_actions,
                n_games=games_eval,
                record=False,
                epsilon=0.0,  # greedy evaluation
                verbose=False,
                reset_seed=True,
                frame_mode=True,
                total_frames=games_eval * 64,
            )

            # handle different return formats from play_game2
            if isinstance(eval_out, (tuple, list)):
                eval_reward = float(eval_out[0])
                eval_score = float(eval_out[1]) if len(eval_out) > 1 else 0.0
            else:
                eval_reward = float(eval_out)
                eval_score = 0.0

            print(
                f"Episode {ep}/{episodes} | "
                f"avg train reward {np.mean(rewards_history[-log_frequency:]):.2f} | "
                f"eval reward {eval_reward:.2f} | "
                f"eval score {eval_score:.2f} | "
                f"epsilon {epsilon:.3f}"
            )

    print(f"Training finished in {time.time() - t0:.1f}s")

    # save final model weights
    agent.save_model(file_path=f"models/{version}_torch")


if __name__ == "__main__":
    train_loop()

