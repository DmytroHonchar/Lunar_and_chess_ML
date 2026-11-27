# LunarLander DQN and a hybrid LLM chess agent

Reinforcement learning coursework for my MSc in Computer Science (University of Liverpool, 2026). The project has two parts:

1. **LunarLander-v3.** A Deep Q-Network (DQN) agent and a Dueling Double DQN (D3QN) agent, trained and compared on three seeds.
2. **Chess extension.** A chess agent in which rules filter the candidate moves and a local LLM (Llama 3.1 8B) chooses one of them.

The full write-up is in [`CA2/REPORT.md`](CA2/REPORT.md).

![Vanilla DQN agent landing, greedy evaluation](CA2/outputs/media/vanilla_seed2024_eval.gif)

## Part 1: LunarLander-v3

### What I built

- **Vanilla DQN:** experience replay, a target network with soft updates, MSE loss and two hidden layers of 128 units.
- **D3QN:** the same code with four changes: Double DQN targets, a dueling network (value and advantage streams), Huber loss with gradient clipping, and two hidden layers of 256 units.
- YAML configs select the variant (`configs/vanilla.yaml`, `configs/d3qn.yaml`). Each run trains for exactly 1000 episodes.

### Results

Each config was trained on seeds 42, 123 and 2024, then evaluated for 100 greedy episodes (ε = 0) per seed. The environment counts as solved at a mean score of 200.

| Metric (300 evaluation episodes) | Vanilla DQN | D3QN |
| --- | --- | --- |
| Mean reward | 237.02 | 223.40 |
| Episodes with score ≥ 200 | 85.0% | 64.3% |
| Episodes that timed out while hovering | 28 / 300 | 103 / 300 |
| Best single episode | 311.72 | 321.53 |

Both agents solve the task on all three seeds. But the more advanced D3QN did **worse** than the simple DQN. In a third of its episodes, it learned to hover until time ran out: if it never lands, it never crashes. The report explains why this happened, with reference to exploration and exploitation. It also notes one limit of the comparison: the two networks are not the same size.

![Vanilla DQN reward curve, seed 42](CA2/outputs/plots/vanilla_seed42_rewards.png)

## Part 2: Hybrid chess agent

An LLM alone picks illegal and weak moves. So the code does the rule work, and the LLM only chooses from a short list:

1. **Mate in one:** `python-chess` finds a checkmate move and plays it without the LLM.
2. **Move list:** the code makes a list of at most 8 legal moves: up to 5 captures or checks, and up to 3 quiet moves to squares that the opponent does not attack.
3. **LLM choice:** Llama 3.1 8B (local, through Ollama) gets the position and the numbered list, and answers with one number.
4. **Safety net:** if the answer is not a valid number, the agent asks again once. If that also fails, it picks a random move from the list.

**Result against a random opponent, 50 games:** 33 wins, 17 draws, 0 losses (66% win rate). The agent made no illegal moves, because every move in the list is legal.

![Chess results, 50 games](CA2/outputs/media/chess_games/results.png)

## Tech stack

Python, PyTorch, Gymnasium (Box2D), NumPy, Matplotlib, python-chess, Ollama (Llama 3.1 8B), OpenAI Python SDK (as the client for Ollama).

## Project structure

```
CA2/
├── configs/          # vanilla.yaml, d3qn.yaml
├── src/
│   ├── model.py      # Q-network (standard and dueling)
│   ├── agent.py      # DQN / D3QN agent, replay buffer, learning step
│   ├── train.py      # Training loop
│   ├── evaluate.py   # Greedy evaluation and GIF recording
│   ├── chess_agents.py, chess_env.py, evaluate_chess.py, visualize_chess.py
│   └── utils.py
├── notebooks/        # lunar_lander.ipynb
├── outputs/          # plots, GIFs, logs, chess games (PGN)
└── REPORT.md         # Full report
```

## How to run

```bash
cd CA2
pip install -r requirements.txt

# Train (1000 episodes)
python src/train.py --config configs/vanilla.yaml --seed 42 --tag vanilla_seed42
python src/train.py --config configs/d3qn.yaml    --seed 42 --tag d3qn_seed42

# Greedy evaluation (100 episodes) and GIF
python src/evaluate.py --config configs/vanilla.yaml --tag vanilla_seed42 --episodes 100

# Chess extension: needs Ollama running with Llama 3.1
ollama pull llama3.1
pip install openai groq
python src/evaluate_chess.py --games 50
```

Training uses CUDA, Apple MPS or the CPU, whichever is available.
