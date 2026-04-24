# COMP532 — Assignment 2 Report

## 1. Group Information

This is a **solo submission**.

| Field         | Value              |
| ------------- | ------------------ |
| Name          | *[Your Name]*      |
| Student ID    | *[Your Student ID]* |
| Email         | *[Your Email]*     |
| Module        | COMP532 — Assignment 2 |

---

## 2. Problem 1: Lunar Lander (80 Marks)

### 2.1 Method: Deep Q-Network (with a D3QN upgrade path)

I solved `LunarLander-v3` using a **Deep Q-Network (DQN)**, and then built a second configuration — a **Dueling Double DQN (D3QN)** — on top of the same codebase so I could compare the two. The agent code is in `src/agent.py` and the network in `src/model.py`; which variant runs is controlled by YAML config files in `configs/` (`vanilla.yaml` vs `d3qn.yaml`).

The core ideas:

- **Q-learning with a neural network.** The network takes the 8-dim LunarLander state and outputs a Q-value for each of the 4 discrete actions. We pick the action with the highest Q-value (greedy) or a random one with probability ε (exploration).
- **Replay buffer.** Transitions `(state, action, reward, next_state, done)` are stored in a deque (capacity 100k) and sampled in minibatches of 64. This breaks correlation between consecutive samples and stabilises training.
- **Target network.** A second copy of the Q-network provides stable bootstrap targets. It is soft-updated every step with `τ = 0.001`, so it slowly trails the learner instead of being copied over wholesale.
- **Bellman update.** The learner is trained to match `r + γ · max_a' Q_target(s', a') · (1 − done)` with `γ = 0.99`.

**D3QN adds three things on top of vanilla DQN:**

1. **Double DQN target** — the online network *picks* the next action, but the target network *scores* it. This curbs the well-known overestimation bias from the `max` operator.
2. **Dueling head** — the network splits into a state-value `V(s)` stream and an advantage `A(s,a)` stream, recombining as `Q = V + (A − mean(A))`. This helps the agent learn the *value of being in a state* separately from *which action is best*.
3. **Huber loss + gradient clipping** — more forgiving of outlier TD errors than plain MSE, and clipping the global grad-norm at 1.0 keeps updates sane during the chaotic early episodes.

Hyperparameters (from `configs/d3qn.yaml`): `lr=5e-4`, `batch=64`, `γ=0.99`, `τ=1e-3`, `update_every=4`, hidden layers `[256, 256]` for D3QN (`[64, 64]` for vanilla), ε decays from 1.0 to 0.005 at a rate of 0.995 per episode. Trained for **1000 episodes** on Apple MPS.

### 2.2 How learning progressed

Early on (episodes 1–100) the lander crashes constantly — rewards sit around **−150** and losses are huge because TD targets are noisy and the policy is near-random (high ε). From ~episode 200, ε has decayed enough that the learned policy starts dominating random exploration, and average reward climbs through 0 and into positive territory by episode 400–500. By the last 100 episodes the agent is consistently landing safely, with the D3QN run on seed 42 ending at an **avg-100 reward of 263.50** (the "solved" threshold is 200).

**Greedy evaluation (100 episodes, ε = 0):**

| Config   | Seed | Mean ± Std        | % ≥ 200 | % ≥ 250 |
| -------- | ---- | ----------------- | ------- | ------- |
| Vanilla  | 42   | 227.81 ± 58.81    | 82.0%   | 44.0%   |
| Vanilla  | 123  | 242.37 ± 57.77    | 87.0%   | 63.0%   |
| Vanilla  | 2024 | 240.88 ± 64.80    | 86.0%   | 66.0%   |
| D3QN     | 42   | 226.47 ± 65.28    | 63.0%   | 49.0%   |
| D3QN     | 123  | 206.55 ± 65.28    | 52.0%   | 41.0%   |
| D3QN     | 2024 | 237.17 ± 57.35    | 78.0%   | 61.0%   |

Both configs clear the solved bar on all three seeds. Interestingly, vanilla DQN with the smaller `[64, 64]` network was slightly more consistent at greedy-eval time on this environment — D3QN's extras shine more in harder/noisier domains, and on LunarLander they cost a little on the solved-rate metric even though the training curves look smoother.

### 2.3 Plots and gameplay

![Reward curve — D3QN seed 42](outputs/plots/d3qn_seed42_rewards.png)

![Loss curve — D3QN seed 42](outputs/plots/d3qn_seed42_loss.png)

![Reward curve — Vanilla seed 42](outputs/plots/vanilla_seed42_rewards.png)

![Loss curve — Vanilla seed 42](outputs/plots/vanilla_seed42_loss.png)

![Gameplay — D3QN greedy evaluation](outputs/media/d3qn_seed42_eval.gif)

![Gameplay — Vanilla greedy evaluation](outputs/media/vanilla_seed42_eval.gif)

---

## 3. Problem 2: RL Theory — Exploration vs. Exploitation (20 Marks)

**Exploitation** means doing what you already believe is best. **Exploration** means trying something you're unsure about, in the hope that it turns out to be even better. Every RL agent has to balance the two, and getting that balance wrong is how agents end up either stuck in mediocre habits or flailing around forever.

A simple way to see the dilemma: imagine you've found a restaurant that gives you a reliable 7/10 meal. Exploitation says "go there every night — it's the best you know." Exploration says "try the new place — it might be a 9/10, or it might be a 2/10, but you'll never find out otherwise." If you only exploit, you'll never discover the 9/10 spot. If you only explore, you waste every evening on bad meals and never enjoy the good one you already found.

In Deep RL this matters even more, because the agent's estimates come from a neural network that is wrong at the start. If the agent always picks the action its network currently rates highest (pure exploitation), it will lock onto whatever random bias the untrained network happened to have and never visit the states that would correct it. On the other hand, if it picks randomly forever (pure exploration) it collects data but never actually gets good at the task.

The standard fix, and the one I use in my LunarLander agent, is **ε-greedy**: with probability ε the agent picks a random action; the rest of the time it picks the argmax of the Q-network. I start ε at 1.0 (fully exploring) and decay it by a factor of 0.995 each episode down to a floor of 0.005. Early on this gets the agent to see many different outcomes — crashes, lucky landings, wasted fuel — which is exactly what fills the replay buffer with the diverse experience the network needs to learn from. As ε shrinks, the agent spends more time executing its improving policy and refining it. The small ε floor (instead of going to 0) is insurance: it keeps a thin trickle of exploration alive so the agent can still recover if the environment ever throws it into an unfamiliar state.

There are more sophisticated alternatives — Boltzmann/softmax action sampling weights exploration towards promising-but-uncertain actions, and Noisy Networks inject learned noise directly into the network weights — but for a relatively low-dimensional problem like LunarLander, a simple decaying ε-greedy schedule is enough to solve it cleanly.

---

## 4. Optional Extension: Chess Agent (+10 Marks)

### 4.1 Why a hybrid agent?

I wanted to see whether a general-purpose LLM could play sensible chess without any fine-tuning. The naive approach — feed the LLM the full board and ask for a move — goes wrong in two ways. First, the model occasionally returns illegal moves or refuses to output SAN cleanly. Second, asking a chat model to pick among ~30 legal moves every turn is slow and wastes context on moves that are obviously bad. So I built a **Hybrid LLM-Heuristic Agent** that does the dumb tactical bookkeeping in Python and lets the LLM handle the interesting decision.

### 4.2 Methodology — narrowing the choice to 8 moves

All the chess-side code lives in `src/chess_agents.py`. The `LLMAgent.get_move` pipeline is:

1. **Shortcut: forced moves.** If there is only one legal move, play it — no API call needed.
2. **Shortcut: mate-in-1 scanner.** Before calling the LLM, iterate through every move that gives check and test whether pushing it leaves the opponent in checkmate. If so, play it immediately. This alone earned the agent a lot of its wins.
3. **Build a curated candidate list, capped at 8 moves:**
   - **Priority moves** — captures and checks (up to 5).
   - **Safe quiet moves** — any quiet move whose destination square is *not* attacked by the opponent, so the agent at least avoids walking straight into a capture (up to 3 to fill the remaining slots).
   - **Fallback** — if the "safe quiet" filter leaves nothing (common in sparse endgames), fall back to all quiet moves.
4. **Shuffle and number the list**, then show it to the LLM.

This keeps the prompt tiny, the API usage bounded, and the set of possible answers under tight control.

### 4.3 Model and hardware — switching from cloud to local

My first version called the **Groq API** (Llama 3.3 70B). It worked, but I kept hitting **TPM (tokens-per-minute) rate limits** mid-evaluation, and adding a 3.5-second delay between moves meant a single 50-game run took close to an hour and kept pausing on 429 errors.

I switched to running the model **locally via Ollama** on my **M4 MacBook Pro (16 GB RAM)**, using **Llama 3.1 8B**. Two payoffs:

- **No rate limits** — the agent can call the model as fast as it wants, and I dropped the per-call delay to 0.
- **Fully offline** — no network flakiness, no API errors mid-evaluation.

The trade-off was picking a model small enough to fit in 16 GB. An 8B model comfortably fits, and with the first-call warmup done once (the HTTP timeout is set to 120s to let the model page into RAM on the first move), every subsequent move is fast.

### 4.4 Prompting design

The prompt is deliberately minimal. The system prompt tells the model it is a chess move *selector*, that it will receive a numbered list, and that it must reply with exactly one integer — no SAN, no punctuation, no explanations. Two few-shot exchanges are prepended to hammer this home, because small instruction-tuned models like to add "Sure! I'd recommend…" otherwise.

The user message is just:

```
FEN: <first two FEN fields>
Moves:
1. e4
2. Nf3
…
Choose the strongest move. Reply with the number only.
```

The completion is constrained with `temperature=0`, `max_tokens=3`, and stop tokens on newline/space/period so the model can't ramble past the number.

### 4.5 Legal-move guarantee and invalid handling

Since the LLM only ever sees integers mapped to *our* pre-vetted candidate list, there is no path for it to play an illegal move — the worst it can do is send garbage text. The parser handles three failure modes:

1. **Valid integer in range** → look up the move in the pre-built number→move dict and play it. Done.
2. **Unparseable reply** (wrong format, out of range, empty) → one retry with an extra instruction in the prompt ("Your previous reply was invalid. Reply with ONE integer from 1 to N. Nothing else.").
3. **Still garbage, or the API itself errored twice** → fall back to a random move *from the curated list* so the game always makes progress and never crashes.

### 4.6 Quantitative results (50 games vs. RandomAgent)

| Metric              | Value     |
| ------------------- | --------- |
| Games played        | 50        |
| **Wins**            | **33**    |
| **Draws**           | **17**    |
| **Losses**          | **0**     |
| Win rate            | 66%       |
| Non-loss rate       | 100%      |
| LLM colour split    | 25 White / 25 Black |
| API parsing errors  | **0**     |
| Fallback-to-random  | 0         |
| Forced moves skipped / mates-in-1 | handled natively, no API call |

The local Llama 3.1 8B model returned a valid integer **every single time** it was queried — zero format errors, zero retries needed, zero fallbacks. That was a genuinely pleasant surprise and the main argument for the tight system prompt + few-shot + max-token/stop-token setup.

### 4.7 Chess visualisations

![Results chart — 50 games](outputs/media/chess_games/results.png)

![Sample game GIF](outputs/media/chess_games/sample_game.gif)

---

## Appendix — Reproducibility

```bash
# Train
python src/train.py --config configs/d3qn.yaml    --seed 42  --tag d3qn_seed42
python src/train.py --config configs/vanilla.yaml --seed 42  --tag vanilla_seed42

# Greedy evaluation + GIF
python src/evaluate.py --config configs/d3qn.yaml --tag d3qn_seed42 --episodes 100

# Chess extension (needs `ollama serve` running with llama3.1 pulled)
python src/evaluate_chess.py --games 50
```

All artefacts are written under `outputs/` (`logs/`, `models/`, `plots/`, `media/`).
