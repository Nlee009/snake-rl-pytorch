import os
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


class DQNNetwork(nn.Module):
    """
    Simple convolutional Deep Q-Network for the Snake game.
    Input:  (batch_size, n_frames, board_size, board_size)
    Output: Q-values for each action.
    """

    def __init__(self, board_size: int, n_frames: int, n_actions: int):
        super().__init__()
        self.board_size = board_size
        self.n_frames = n_frames
        self.n_actions = n_actions

        # Convolution layers similar to the original TF model
        self.conv1 = nn.Conv2d(n_frames, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        # Third conv reduces spatial size more
        self.conv3 = nn.Conv2d(32, 64, kernel_size=6)

        # Compute spatial size after conv3 in a simple way
        conv_h = board_size - 5
        conv_w = board_size - 5
        flat_dim = 64 * conv_h * conv_w

        # Fully connected layers
        self.fc1 = nn.Linear(flat_dim, 64)
        self.fc_out = nn.Linear(64, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the Q-network.
        """
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = torch.flatten(x, start_dim=1)
        x = F.relu(self.fc1(x))
        q_values = self.fc_out(x)
        return q_values


class ReplayBuffer:
    """
    Simple replay buffer storing transitions:
    (state, action_one_hot, reward, next_state, done, legal_moves_next).
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, state, action_one_hot, reward, next_state, done, legal_moves_next):
        """
        Store one transition in the cyclic buffer.
        """
        transition = (
            np.array(state, copy=True),
            np.array(action_one_hot, copy=True),
            np.array(reward, copy=True),
            np.array(next_state, copy=True),
            np.array(done, copy=True),
            np.array(legal_moves_next, copy=True),
        )

        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.position] = transition

        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int):
        """
        Sample a random batch from the buffer.
        """
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones, legal_next = map(
            np.stack, zip(*batch)
        )
        return states, actions, rewards, next_states, dones, legal_next

    def __len__(self):
        return len(self.buffer)

    def get_current_size(self):
        """
        For compatibility with the original buffer interface.
        """
        return len(self.buffer)


class DeepQLearningAgentTorch:
    """
    PyTorch implementation of the Deep Q-Learning agent.

    This class is meant to mirror the behaviour of the original
    TensorFlow-based DeepQLearningAgent in agent.py, but using
    PyTorch modules and a simple replay buffer.
    """

    def __init__(
        self,
        board_size: int = 10,
        frames: int = 4,
        buffer_size: int = 10000,
        gamma: float = 0.99,
        n_actions: int = 3,
        use_target_net: bool = True,
        version: str = "",
        device: str | None = None,
    ):
        self.board_size = board_size
        self.frames = frames
        self.buffer_size = buffer_size
        self.gamma = gamma
        self.n_actions = n_actions
        self.use_target_net = use_target_net
        self.version = version

        # Choose device
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        # Replay buffer
        self.buffer = ReplayBuffer(buffer_size)

        # Main Q-network and target network
        self.policy_net = DQNNetwork(board_size, frames, n_actions).to(self.device)
        self.target_net = DQNNetwork(board_size, frames, n_actions).to(self.device)

        # Initial hard copy of weights
        self.update_target_net(hard_update=True)

        # Optimizer and loss
        self.optimizer = optim.RMSprop(self.policy_net.parameters(), lr=5e-4)
        self.loss_fn = nn.SmoothL1Loss()

    # ---------------- Utility functions ---------------- #

    def _normalize_board(self, board: np.ndarray) -> np.ndarray:
        """
        Normalize board values, similar to the original implementation.
        """
        return board.astype(np.float32) / 4.0

    def _prepare_input(self, board: np.ndarray) -> torch.Tensor:
        """
        Convert board data into a PyTorch tensor with shape (B, C, H, W).
        The original environment uses shape (B, H, W, frames).
        """
        if board.ndim == 3:
            # (H, W, C) -> (1, H, W, C)
            board = board.reshape((1,) + board.shape)

        board = self._normalize_board(board)
        # (B, H, W, C) -> (B, C, H, W)
        board = np.transpose(board, (0, 3, 1, 2))
        tensor = torch.from_numpy(board).to(self.device)
        return tensor

    @torch.no_grad()
    def _get_q_values(self, board: np.ndarray, use_target: bool = False) -> np.ndarray:
        """
        Compute Q-values for given board(s), returned as a numpy array.
        """
        net = self.target_net if (use_target and self.use_target_net) else self.policy_net
        net.eval()
        x = self._prepare_input(board)
        q = net(x)
        return q.cpu().numpy()

    # ---------------- Public API (similar to original agent) ---------------- #

    def get_buffer_size(self) -> int:
        """
        Return current buffer size (for compatibility with training.py).
        """
        return self.buffer.get_current_size()

    def reset_buffer(self):
        """
        Reset the replay buffer (used by some training scripts).
        """
        self.buffer = ReplayBuffer(self.buffer_size)

    def add_to_buffer(self, board, action, reward, next_board, done, legal_moves_next):
        """
        Add one step to the replay buffer.

        Parameters are kept compatible with the original DeepQLearningAgent:
        - board: current state(s), numpy array
        - action: int or numpy array of ints
        - reward: float or numpy array
        - next_board: next state(s)
        - done: bool or numpy array
        - legal_moves_next: binary mask for legal moves in the next state
        """
        board = np.array(board)
        next_board = np.array(next_board)
        reward = np.array(reward)
        done = np.array(done)
        legal_moves_next = np.array(legal_moves_next)

        # Ensure everything is at least 1D along batch axis
        if board.ndim == 3:
            # Single game: (H, W, C)
            board = board.reshape((1,) + board.shape)
            next_board = next_board.reshape((1,) + next_board.shape)
            reward = reward.reshape(1,)
            done = done.reshape(1,)
            legal_moves_next = legal_moves_next.reshape((1, -1))

        # Actions may be scalar or array
        action = np.array(action)
        if action.ndim == 0:
            action = action.reshape(1,)

        # Store transitions one by one
        for i in range(board.shape[0]):
            a = int(action[i])
            # One-hot encoding for action
            a_one_hot = np.zeros(self.n_actions, dtype=np.float32)
            a_one_hot[a] = 1.0

            self.buffer.push(
                board[i],
                a_one_hot,
                float(reward[i]),
                next_board[i],
                bool(done[i]),
                legal_moves_next[i],
            )

    def get_action_values(self, board, values=None):
        """
        Return Q-values for given board(s).
        'values' argument is kept for API compatibility.
        """
        return self._get_q_values(board, use_target=False)

    def select_action(self, board, epsilon: float = 0.0,
                      values=None, legal_moves=None, sample_actions: bool = False):
        """
        Epsilon-greedy action selection with legal move masking.

        - If epsilon < 0, act greedily.
        - legal_moves is a binary mask of allowed actions for each game.
        - Returns an array of actions (or a single int if only one game).
        """
        q_values = self._get_q_values(board, use_target=False)  # shape (B, n_actions)

        if isinstance(legal_moves, np.ndarray):
            legal = legal_moves.copy()
        else:
            # If legal moves not given, assume all actions are allowed
            legal = np.ones_like(q_values, dtype=np.uint8)

        if q_values.ndim == 1:
            q_values = q_values.reshape(1, -1)
            legal = legal.reshape(1, -1)

        batch_size = q_values.shape[0]
        actions = np.zeros(batch_size, dtype=np.int64)

        # If epsilon is negative, we treat it as "no exploration"
        eps = 0.0 if epsilon < 0 else epsilon

        for i in range(batch_size):
            legal_idx = np.where(legal[i] == 1)[0]
            if len(legal_idx) == 0:
                # Fallback: if mask is broken, allow all actions
                legal_idx = np.arange(self.n_actions)

            if np.random.rand() < eps:
                # Random legal action
                actions[i] = np.random.choice(legal_idx)
            else:
                # Greedy legal action
                best_idx = legal_idx[np.argmax(q_values[i][legal_idx])]
                actions[i] = best_idx

        if actions.shape[0] == 1:
            return int(actions[0])
        return actions

    def move(self, board, legal_moves, values=None):
        """
        Greedy action selection used by play_game2.

        This mirrors the original DeepQLearningAgent.move:
        - compute Q-values from the network
        - mask out illegal moves
        - pick the argmax over legal actions.

        The 'values' argument is kept for API compatibility and is not used.
        """
        # Get Q-values from the policy network (no target network here)
        q_values = self._get_q_values(board, use_target=False)  # shape (B, n_actions) or (n_actions,)

        # Convert inputs to numpy arrays
        q_values = np.array(q_values)
        legal = np.array(legal_moves)

        # Ensure batch dimension
        if q_values.ndim == 1:
            q_values = q_values.reshape(1, -1)
        if legal.ndim == 1:
            legal = legal.reshape(1, -1)

        # Mask illegal moves with -inf so they are never chosen
        masked_q = np.where(legal == 1, q_values, -np.inf)

        # Argmax over actions
        actions = np.argmax(masked_q, axis=1)

        # If only one game, return a scalar int
        if actions.shape[0] == 1:
            return int(actions[0])
        return actions


    def save_buffer(self, file_path: str = "", iteration: int | None = None):
        """
        Save the replay buffer to disk using pickle, similar to the original code.
        """
        import pickle

        if iteration is None:
            iteration = 0

        os.makedirs(file_path, exist_ok=True)
        file_name = os.path.join(file_path, f"buffer_{iteration:04d}")
        with open(file_name, "wb") as f:
            pickle.dump(self.buffer, f)

    def load_buffer(self, file_path: str = "", iteration: int | None = None):
        """
        Load the replay buffer from disk.
        """
        import pickle

        if iteration is None:
            iteration = 0

        file_name = os.path.join(file_path, f"buffer_{iteration:04d}")
        with open(file_name, "rb") as f:
            self.buffer = pickle.load(f)

    def update_target_net(self, hard_update: bool = True, tau: float = 0.01):
        """
        Update the target network:
        - Hard update: copy weights directly
        - Soft update: Polyak averaging (if desired)
        """
        if not self.use_target_net:
            return

        if hard_update:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        else:
            with torch.no_grad():
                for t_param, p_param in zip(
                    self.target_net.parameters(), self.policy_net.parameters()
                ):
                    t_param.data.mul_(1.0 - tau).add_(tau * p_param.data)

    def save_model(self, file_path: str = "", iteration: int | None = None):
        """
        Save the current model weights to disk.
        """
        if iteration is None:
            iteration = 0

        os.makedirs(file_path, exist_ok=True)
        torch.save(
            self.policy_net.state_dict(),
            os.path.join(file_path, f"model_{iteration:04d}.pth"),
        )
        if self.use_target_net:
            torch.save(
                self.target_net.state_dict(),
                os.path.join(file_path, f"model_{iteration:04d}_target.pth"),
            )

    def load_model(self, file_path: str = "", iteration: int | None = None):
        """
        Load model weights from disk if files exist.
        """
        if iteration is None:
            iteration = 0

        policy_file = os.path.join(file_path, f"model_{iteration:04d}.pth")
        target_file = os.path.join(file_path, f"model_{iteration:04d}_target.pth")

        if os.path.exists(policy_file):
            self.policy_net.load_state_dict(
                torch.load(policy_file, map_location=self.device)
            )

        if self.use_target_net and os.path.exists(target_file):
            self.target_net.load_state_dict(
                torch.load(target_file, map_location=self.device)
            )

    def train_agent(self, batch_size: int = 32,
                    num_games: int = 1,
                    reward_clip: bool = False) -> float:
        """
        Train the DQN by sampling from replay buffer and performing one gradient step.

        This roughly follows the logic of the original DeepQLearningAgent:
        - Sample (s, a, r, s', done, legal_moves_next)
        - Compute target: r + gamma * max_a' Q_target(s', a') over legal moves
        - Minimize Huber loss between Q(s,a) and target
        """
        if len(self.buffer) < batch_size:
            # Not enough samples yet
            return 0.0

        states, actions_one_hot, rewards, next_states, dones, legal_next = \
            self.buffer.sample(batch_size)

        if reward_clip:
            rewards = np.sign(rewards)

        # Convert numpy arrays to torch tensors
        states_t = self._prepare_input(states)
        next_states_t = self._prepare_input(next_states)
        # actions are stored as one-hot vectors
        actions_idx = np.argmax(actions_one_hot, axis=1).astype(np.int64)
        actions_t = torch.from_numpy(actions_idx).to(self.device).view(-1, 1)
        rewards_t = torch.from_numpy(rewards.astype(np.float32)).to(self.device).view(-1, 1)
        dones_t = torch.from_numpy(dones.astype(np.float32)).to(self.device).view(-1, 1)

        legal_next_t = torch.from_numpy(legal_next.astype(np.bool_)).to(self.device)

        # Q(s, a) for current states
        q_values = self.policy_net(states_t)             # (B, n_actions)
        q_sa = q_values.gather(1, actions_t)             # (B, 1)

        with torch.no_grad():
            # Q(s', a') from target network
            next_q_values = self.target_net(next_states_t)  # (B, n_actions)
            # Mask illegal moves by setting them to a very low value
            masked_next_q = next_q_values.masked_fill(~legal_next_t, -1e9)
            max_next_q, _ = masked_next_q.max(dim=1, keepdim=True)

            targets = rewards_t + self.gamma * max_next_q * (1.0 - dones_t)

        loss = self.loss_fn(q_sa, targets)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return float(loss.item())

    # Small wrapper for compatibility with the original training code
    def train_step(self, batch_size: int = 32,
                   num_games: int = 1,
                   reward_clip: bool = False) -> float:
        """
        Wrapper so that older training scripts calling train_step(...)
        still work. Internally this just calls train_agent(...).
        """
        return self.train_agent(batch_size=batch_size,
                                num_games=num_games,
                                reward_clip=reward_clip)
