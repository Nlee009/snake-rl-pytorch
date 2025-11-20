import json
import numpy as np
import torch

from game_environment import SnakeNumpy
from utils import play_game2
from agent_torch import DeepQLearningAgentTorch

# Keep the same version as in training_torch.py
VERSION = "v17.1"


def load_config(version: str):
    """
    Load model configuration (board_size, frames, etc.)
    from model_config/<version>.json.
    """
    config_path = f"model_config/{version}.json"
    with open(config_path, "r") as f:
        m = json.loads(f.read())

    board_size = m["board_size"]
    frames = m["frames"]
    max_time_limit = m["max_time_limit"]
    supervised = bool(m["supervised"])
    n_actions = m["n_actions"]
    obstacles = bool(m["obstacles"])
    buffer_size = m["buffer_size"]

    return board_size, frames, max_time_limit, supervised, n_actions, obstacles, buffer_size


def load_trained_agent(
    device: torch.device,
    version: str = VERSION,
):
    """
    Create a DeepQLearningAgentTorch with the same settings
    as in training_torch.py and load the saved weights from
    models/<version>_torch.
    """
    (
        board_size,
        frames,
        max_time_limit,
        supervised,
        n_actions,
        obstacles,
        buffer_size,
    ) = load_config(version)

    # Create agent
    agent = DeepQLearningAgentTorch(
        board_size=board_size,
        frames=frames,
        n_actions=n_actions,
        buffer_size=buffer_size,
        gamma=0.99,
        use_target_net=True,
        version=version,
    )

    # Move networks to the chosen device (cpu / cuda)
    agent.policy_net.to(device)
    agent.target_net.to(device)

    # Load final model weights. In training_torch.py used:
    # agent.save_model(file_path=f"models/{version}_torch")
    # By default, this creates model_0000.pth and model_0000_target.pth.
    model_dir = f"models/{version}_torch"
    agent.load_model(file_path=model_dir, iteration=0)

    # During testing do not need exploration
    agent.epsilon = 0.0

    return agent, n_actions, board_size, frames, max_time_limit, obstacles


def main():
    # Choose device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load trained agent and configuration
    (
        agent,
        n_actions,
        board_size,
        frames,
        max_time_limit,
        obstacles,
    ) = load_trained_agent(device, VERSION)

    # Create a SnakeNumpy environment for evaluation
    # Use a small number of parallel games (e.g., 8)
    games_eval = 8
    env_eval = SnakeNumpy(
        board_size=board_size,
        frames=frames,
        max_time_limit=max_time_limit,
        games=games_eval,
        frame_mode=True,
        obstacles=obstacles,
        version=VERSION,
    )

    print("Running evaluation games with the PyTorch agent (greedy policy)...")

    # Call play_game2 in the same way as in training_torch.py.
    # epsilon=0.0 -> no exploration, greedy behaviour.
    eval_out = play_game2(
        env_eval,
        agent,
        n_actions,
        n_games=games_eval,
        record=False,
        epsilon=0.0,
        verbose=False,
        reset_seed=True,
        frame_mode=True,
        total_frames=games_eval * 64,
    )

    # play_game2 may return only the average reward,
    # or (avg_reward, avg_score, ...) as a tuple/list.
    if isinstance(eval_out, (tuple, list)):
        eval_reward = float(eval_out[0])
        eval_score = float(eval_out[1]) if len(eval_out) > 1 else 0.0
    else:
        eval_reward = float(eval_out)
        eval_score = 0.0

    print("\n=== Evaluation summary (PyTorch agent) ===")
    print(f"Average reward over {games_eval} games: {eval_reward:.2f}")
    print(f"Average score  over {games_eval} games: {eval_score:.2f}")


if __name__ == "__main__":
    main()
