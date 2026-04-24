# Technical Context & Environment Specs

## Environment: Gymnasium LunarLander-v3
* **Observation Space**: 8-dimensional vector (x/y coordinates, x/y linear velocities, angle, angular velocity, left leg contact, right leg contact).
* **Action Space**: Discrete(4). (0: do nothing, 1: fire left engine, 2: fire main engine, 3: fire right engine).
* **Rewards**:
  * Points for moving closer to the pad and landing safely (+100).
  * Points deducted for crashing (-100), firing engines, or tilting.
  * Solved condition: Scoring at least 200 points.

## RL Algorithm: Deep Q-Network (DQN)
We are using a standard DQN with Experience Replay and Fixed Q-Targets based on the provided starter code.
* **Network Architecture (`model.py`)**: PyTorch `nn.Module`. Input is 8, Output is 4. 2-3 hidden layers with 64-128 units using ReLU activation.
* **Experience Replay**: A memory buffer storing `(state, action, reward, next_state, done)`.
* **Fixed Q-Targets**: `qnetwork_local` is updated every step; `qnetwork_target` is updated via soft update (Polyak averaging) using parameter `TAU`.
* **Loss Function**: Mean Squared Error (MSE) or Huber Loss.
* **Optimizer**: Adam optimizer.
