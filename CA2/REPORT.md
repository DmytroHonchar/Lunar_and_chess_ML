# Mission Report: Solving LunarLander-v3 with DQN and the Case of the "Professional Hoverer"

**Subject:** COMP532 -- Machine Learning and Bioinspired Optimisation
**Date:** April 27, 2026

---

## Abstract

The goal was to build a Deep Q-Network agent that solves LunarLander-v3. I started with a Vanilla DQN baseline, got it landing reliably, and then extended it to a D3QN (Dueling Double-DQN with Huber loss and gradient clipping) for comparison.

D3QN is supposed to be the better architecture. In my runs it was not. The Vanilla agent learned to land. The D3QN agent learned to hover: by never attempting a landing it never crashed, and that turned out to be a comfortable enough local optimum that it stopped trying to do anything else. The rest of the report is about why that happened, and then a chess-playing extension I tacked on at the end.

---

## Methodology: from Vanilla to D3QN

### Environment: LunarLander-v3
LunarLander-v3 gives an 8-dimensional state vector (coordinates, velocities, angle, angular velocity, two leg-contact indicators) and 4 discrete actions: do nothing, fire left, fire main, fire right. A clean landing is worth roughly 100 to 140 points. A crash or out-of-bounds costs -100. The environment is considered solved at a score of 200.

### The baseline: Vanilla DQN
The baseline is a standard DQN [1] with experience replay and a target network. The network is an MLP with two hidden layers of 128 units. Loss is MSE between the predicted Q-values and the Bellman targets:

$$y_i = r + \gamma \max_{a'} Q_{target}(s', a'; \theta^-)$$
$$\mathcal{L}(\theta) = \mathbb{E}\left[(y_i - Q_{local}(s, a; \theta))^2\right]$$

### The D3QN upgrades
Three changes on top of the baseline:

1. **Double DQN (DDQN)** [2]. To reduce Q-learning's overestimation bias, action selection is decoupled from action evaluation. The local network picks the best action and the target network scores it:
   $$y_i^{DDQN} = r + \gamma\, Q_{target}\!\left(s', \arg\max_{a'} Q_{local}(s', a'; \theta);\, \theta^-\right)$$

2. **Dueling architecture** [3]. The network splits into a state-value head $V(s)$ and an advantage head $A(s, a)$. The agent can learn that a state is good without having to learn the effect of every action in it. Aggregation uses the mean-centring trick for identifiability:
   $$Q(s,a) = V(s) + \left( A(s,a) - \frac{1}{|\mathcal{A}|} \sum_{a'} A(s,a') \right)$$

3. **Huber loss and gradient clipping** [4]. LunarLander rewards have high variance (-100 for a crash, +100 for a landing), so I swapped MSE for Huber (Smooth L1) loss and clipped gradients at a norm of 1.0.

### Hyperparameters

| Parameter | Vanilla DQN | D3QN |
| :--- | :--- | :--- |
| Network hidden layers | [128, 128] | [256, 256] |
| Optimizer | Adam | Adam |
| Learning rate | 5e-4 | 5e-4 |
| Batch size | 64 | 64 |
| Replay buffer size | 1e5 | 1e5 |
| Gamma ($\gamma$) | 0.99 | 0.99 |
| Tau ($\tau$, soft update) | 1e-3 | 1e-3 |
| Learn interval (steps) | every 4 steps | every 4 steps |
| Epsilon start | 1.0 | 1.0 |
| Epsilon decay | 0.995 | 0.995 |
| Epsilon min | 0.01 | 0.005 |
| Loss function | MSE | Huber (Smooth L1) |
| Gradient clipping | None | 1.0 (max norm) |
| Total training episodes | 1000 | 1000 |
| Max steps per episode | 1000 | 1000 |

*Table 1: Hyperparameter settings for both architectures. The asymmetry in network capacity is a confound I come back to in the discussion.*

---

## Results and discussion: the Hero vs the Hoverer

### Performance comparison (3-seed aggregate)
I ran both configurations across three seeds (42, 123, 2024) and evaluated each trained model over 100 greedy ($\epsilon=0$) episodes, so 300 evaluation episodes per group. I'm calling Vanilla Seed 2024 the "Hero" because it had the best single-seed performance.

| Metric | Vanilla (Seed 2024) | Vanilla (Mean) | D3QN (Mean) |
| :--- | :--- | :--- | :--- |
| Mean reward | 240.88 | 237.02 | 223.40 |
| Std dev (within-run) | 64.80 | 60.46 | 62.64 |
| Success rate ($\ge 200$) | 86% | 85.0% | 64.3% |
| % $\ge 250$ | 66% | 57.7% | 50.3% |
| Peak single-episode | 311.72 | 311.72 | 321.53 |
| Hover failures (max steps) | 9 / 100 | 28 / 300 | 103 / 300 |

*Table 2: Greedy evaluation over 100 episodes per seed (3 seeds), 300 evaluation episodes per group.*

The "Hover failures" row counts episodes that burned the full 1000-step budget without terminating. At 103/300 (34.3%) versus Vanilla's 28/300 (9.3%), D3QN was about 3.7x more likely to time out at the 1000-step cap than to commit to a landing. Worth noting: D3QN's peak episode (321.53) actually beats Vanilla's. When D3QN does land, it lands well. The problem is policy variance, not capability.

### The Hero agent in action
![Vanilla DQN, seed 2024, greedy evaluation](outputs/media/vanilla_seed2024_eval.gif)

### Training progress: reward and loss curves
The figures below plot the learning progress from 0 to 1000 episodes for both architectures (Seed 42).
![Vanilla: reward curve](outputs/plots/vanilla_seed42_rewards.png)
![Vanilla: training loss](outputs/plots/vanilla_seed42_loss.png)
![D3QN: reward curve](outputs/plots/d3qn_seed42_rewards.png)
![D3QN: training loss](outputs/plots/d3qn_seed42_loss.png)

### Reading the curves
The reward curves tell the headline story. Vanilla's 100-episode moving average crosses the +200 threshold around episode 600 and stabilises near +240. D3QN's average climbs more cautiously and plateaus around +150 to +180 with persistent variance. That's the signature of an agent oscillating between landings (high positive reward) and time-out hovering (small negative reward from sustained engine fuel cost, but no -100 crash penalty).

The loss curves are the more interesting plot once you read them next to the policy. Vanilla's loss decreases roughly monotonically, with bumps that line up with the reward curve's rising regime. That is what you want to see when the policy is genuinely improving and the TD targets are shifting under it. D3QN's loss is visibly smoother and lower in absolute magnitude, helped by Huber's robustness to outliers. It's tempting to read this as "D3QN is learning better." It is not.

A hovering policy visits a narrow, highly correlated band of states: mid-air, near-zero horizontal velocity, fuel slowly bleeding out. TD targets in that regime are easy to predict because the next state looks much like the current one and the immediate reward is a small constant. Low loss here measures self-consistency, not competence. Huber compounds the problem by clipping the very TD errors (the rare, large updates from terminal landing or crash transitions) that would otherwise pull the network out of the hovering basin. The loss curve looks healthy because the agent has stopped doing the thing that produces informative gradients.

---

## Theory: exploration and exploitation in deep RL

### The dilemma
A reinforcement learning agent has to balance two competing things: **exploration** (taking suboptimal or novel actions to gather information) and **exploitation** (greedily picking the action with the highest current estimated value). You can't do both on the same action. Get the balance wrong and the failure modes are well-known: too much exploration prevents convergence on a good policy, too much exploitation traps the agent in a local optimum. The D3QN hovering result is the second one.

### Why exploration is harder in deep RL than in tabular RL
The classical Sutton–Barto treatment [5] of exploration assumes a finite, enumerable state space where every state-action pair can in principle be visited often enough to drive variance to zero. In deep RL that assumption breaks in several ways that genuinely change the problem.

* **Function approximation generalises errors.** A neural network's $Q$-value at an unvisited state isn't "unknown." It is whatever the network's smooth interpolation of nearby visited states says it is, which can be confidently and catastrophically wrong. "Visit every state" is replaced with "make sure the function is well-calibrated everywhere it might be queried," which is a much harder property to enforce.
* **Sparse and delayed rewards.** In LunarLander the most informative reward signals (+100 for landing, -100 for crashing) only arrive at terminal states, sometimes hundreds of steps after the actions that caused them. The agent has to explore long behavioural sequences, not just individual actions. Random $\epsilon$-greedy perturbations are badly suited to this. They explore one step at a time, so the probability of stumbling onto a successful landing trajectory is vanishingly small.
* **The curse of dimensionality.** An 8-dimensional continuous state space has effectively infinite states. Visit-count-based exploration heuristics that work in tabular RL don't transfer; they need some form of pseudo-count or density estimate [7].
* **Non-stationarity from policy improvement.** The data the agent learns from is generated by its own policy, which is changing as it learns. An exploration strategy that works well early can collapse too fast as the policy sharpens.

### A taxonomy of exploration strategies
**$\epsilon$-greedy**, the strategy I used, picks a uniformly random action with probability $\epsilon$ and a greedy action otherwise. $\epsilon$ is typically annealed over training. It's simple and surprisingly hard to beat on standard benchmarks, but it's uninformed: it explores random actions with equal weight, regardless of how much information each one would provide.

**Boltzmann (softmax) exploration** samples actions in proportion to $\exp(Q(s,a)/\tau)$, where temperature $\tau$ controls how aggressive exploration is. Better than $\epsilon$-greedy when $Q$-value differences carry information (a near-best action gets sampled more often than a clearly bad one), but unstable when $Q$-values are uncalibrated.

**UCB (Upper Confidence Bound)** [6], originally a multi-armed bandit method, picks $\arg\max_a [Q(s,a) + c\sqrt{\ln(t)/N(s,a)}]$, adding an optimism bonus inversely proportional to visit count. The bonus term doesn't translate directly to deep RL because $N(s,a)$ is meaningless in continuous state spaces, but the principle ("be optimistic in the face of uncertainty") shows up in several deep RL methods.

**Optimistic initialisation** sets initial $Q$-values higher than the true expected return, so any visited action's $Q$-value drops and unvisited actions look attractive by comparison. Cheap and effective in tabular RL, harder to enforce reliably with function approximators.

**Count-based and pseudo-count exploration** [7] adds an intrinsic reward $r^+ \propto 1/\sqrt{\hat{N}(s)}$, where $\hat{N}$ is a pseudo-count derived from a learned density model. This adapts UCB-style optimism to deep RL settings.

**Curiosity-driven and intrinsic motivation methods.** The Intrinsic Curiosity Module (ICM) [8] rewards the agent for state transitions a learned forward model fails to predict, biasing exploration toward novel dynamics. Random Network Distillation (RND) [9] uses prediction error against a fixed random network as a novelty signal.

**NoisyNets** [10] replace $\epsilon$-greedy with parametric noise injected into the network's weights, so exploration becomes state-dependent and learnable rather than uniformly random.

**Thompson sampling and Bayesian deep RL** maintain (approximate) posterior distributions over $Q$-values and act greedily with respect to a sampled $Q$-function. Theoretically attractive, computationally awkward in deep settings, but tractable in practice via methods like bootstrapped DQN.

### The cost of premature exploitation: regret and the Hoverer
The hovering pathology is a concrete instance of premature exploitation. In multi-armed bandit theory, the cumulative cost of imperfect action selection is **regret**:
$$R_T = \sum_{t=1}^T \left(r^* - r_t\right)$$
where $r^*$ is the optimal action's reward and $r_t$ is the reward of the action actually taken at time $t$.

D3QN ended up with high regret because it locked onto a local optimum before its $Q$-function had reliably learned the value of landing. The reward landscape rewards conservatism early. Crashing is -100. Hovering and timing out is roughly -30 to -50 from cumulative fuel cost. Landing is +100 to +140. An agent with badly-calibrated $Q$-values for landing transitions but well-calibrated $Q$-values for the safe hovering region will rationally choose to hover. Once $\epsilon$ decays, the policy can no longer collect the data needed to fix the calibration. The agent isn't failing to optimise; it is optimising the wrong objective with respect to a $Q$-function that never had the chance to learn better.

Count-based and curiosity-based methods are designed for this case. An intrinsic novelty bonus would have made hovering progressively less attractive as the agent kept revisiting the same hovering states, and forced continued exploration of the actually rewarded landing region.

---

## Conclusion

On paper, D3QN should win. Double DQN reduces overestimation bias, dueling decouples state value from action advantage, and Huber loss handles reward outliers. In this run none of those advantages compensated for three things working together: a slightly more aggressive $\epsilon$ floor (0.005 vs 0.01) that cut late-stage exploration; Huber loss specifically dampening the large-magnitude TD updates from terminal transitions; and a bigger network with more capacity to memorise the safe-hovering basin.

The honest caveat is that I didn't hold network capacity constant. Vanilla used `[128, 128]` and D3QN used `[256, 256]`, so I can't cleanly attribute the hovering pathology to the D3QN math versus the simple fact that a larger network has more capacity to fit a degenerate policy. A clean reproduction would either match capacity or sweep capacity as an independent variable.

What I take from this is that architectural improvements are improvements only if they don't interact destructively with the exploration regime. Vanilla didn't win because its math was better. It won because its slightly higher $\epsilon$ floor kept it failing long enough to discover a non-degenerate policy. Exploration is the hard part, and a fancier architecture doesn't substitute for making sure the agent encounters the data it needs.

---

## Extension: a hybrid heuristic/LLM chess agent

The second half of this project was an optional detour into LLM-driven chess. Final scoreboard: 33 wins, 17 draws, 0 losses over 50 games against a random opponent.

### The initial struggle: burned tokens and rate-limit cascades
**Attempt 1: Gemini API.** I burned through the free-tier token allowance in one afternoon, partly because of a bug in my retry loop and partly because I was querying once per move with no caching.

**Attempt 2: Groq API.** I switched to Groq and hit the 6,000 tokens-per-minute ceiling almost immediately. To keep the script alive I had to force a 3.5-second sleep between every move.

### The fix: hybrid architecture and constraints
I rebuilt the agent as a hybrid heuristic/LLM design so that legality and safety were not the LLM's problem.

1. **Mate-in-1 scanner.** A small Python function using `python-chess` that detects and plays checkmates directly, bypassing the LLM.
2. **Curated move menu.** I filter the legal moves down to at most 8 candidates: up to 5 priority moves (captures or checks) plus up to 3 safe quiet moves (non-capture, non-check moves whose destination square is not attacked by the opponent, so the obvious hung-piece blunders are dropped). If fewer than 8 moves qualify, the list is padded from the remaining legal moves.
3. **Prompting design.** The LLM gets a fixed system prompt instructing it to output a single integer, two few-shot examples, and then a user message containing a shortened FEN (position and side to move only) and the numbered curated list. Parsing accepts the raw integer or, as a backup, a SAN token matching one of the candidates.
4. **Safety net.** If parsing fails, the agent retries once with a corrective prompt restating the integer-only format. If that also fails, it falls back to a uniform random pick from the curated list.

### Method specification (per assignment requirements)
* **Model:** Llama 3.1 8B-Instruct, served locally via Ollama (default Q4_0 4-bit quantisation), with `temperature=0.0` and `top_p=1.0` set on the chat completion call.
* **Interaction:** single-turn prompt per move (system prompt + two few-shot exchanges + user message). User message is shortened FEN plus the enumerated curated move list, with a single integer expected as output. `max_tokens=3`.
* **Legal-move guarantee:** legality is enforced outside the LLM by `python-chess`. The LLM never picks from raw legal moves, only from the pre-filtered curated list, every entry of which is already legal.
* **Invalid-move handling:** if the response cannot be parsed into a valid integer in $[1, k]$ (or matched to a SAN in the candidate set), the agent retries once with a corrective prompt. If that retry also fails, it falls back to a uniform random selection from the curated list. Per-move API calls are capped at 2.

### The hardware pivot: local inference on Apple Silicon
I installed Ollama on my M4 MacBook Pro and pulled Llama 3.1 8B. That removed all artificial delays and API rate limits and made the experiment self-contained.

### Final results (50 games vs Random Agent)

| Metric | Value |
| :--- | :--- |
| Games played | 50 |
| Wins | 33 |
| Draws | 17 |
| Losses | 0 |
| Win rate | 66% |
| Draw rate | 34% |
| Loss rate | 0% |

![Chess results, 50 games](outputs/media/chess_games/results.png)
![Sample chess game](outputs/media/chess_games/sample_game.gif)

### Limitations affecting reproducibility
A few factors limit how exactly these results can be reproduced.

* **Model weights and quantisation.** Llama 3.1 8B-Instruct via Ollama uses Q4_0 4-bit quantisation by default. Different quantisation levels (Q5, Q8, fp16) will produce different move distributions on the same prompt.
* **Sampling non-determinism.** I set `temperature=0.0` and `top_p=1.0` to make the LLM as deterministic as possible, but I didn't pin an explicit seed and Ollama can still produce occasionally different completions on the same prompt because of batching, KV-cache state, and floating-point ordering on the GPU. The opponent is also randomised, so games are not byte-identical across reruns.
* **Hardware-specific behaviour.** The model runs through Apple Metal acceleration on M4 silicon. The same Llama 3.1 8B weights on different hardware (CUDA, CPU, different Metal versions) can produce numerically different logits because of floating-point ordering, occasionally flipping the argmax on close calls.
* **Library versions.** `python-chess` (0.99+ required for FEN handling) and `ollama-python` versions both affect prompt assembly and parsing.
* **Curated move heuristic.** The 8-move filter is itself a hand-tuned heuristic. Varying the threshold or scoring function meaningfully changes the LLM's effective action space.
* **Opponent stochasticity.** The random baseline opponent is genuinely random, so even with the agent fully deterministic the win/draw/loss counts would shift across reruns. 50 games is a moderate sample; the 95% Wilson confidence interval on a 66% win rate is roughly [51%, 78%].

### Takeaway
The chess extension taught me not to ask an LLM to do work the environment can do for free. Once `python-chess` handled legality, safety, and mate detection, the LLM's remaining job was narrow enough that even an 8B local model could do it with zero format errors. The general lesson: LLMs are most reliable when the surrounding system constrains the output space to one where any well-formed answer is also a valid one.

---

## Bibliography

1. Mnih, V., Kavukcuoglu, K., Silver, D., et al. *Human-level control through deep reinforcement learning*. Nature 518, 529–533, 2015.
2. van Hasselt, H., Guez, A., & Silver, D. *Deep Reinforcement Learning with Double Q-Learning*. AAAI Conference on Artificial Intelligence, 2016.
3. Wang, Z., Schaul, T., Hessel, M., van Hasselt, H., Lanctot, M., & de Freitas, N. *Dueling Network Architectures for Deep Reinforcement Learning*. International Conference on Machine Learning (ICML), 2016.
4. Huber, P. J. *Robust Estimation of a Location Parameter*. The Annals of Mathematical Statistics, 35(1):73–101, 1964.
5. Sutton, R. S. & Barto, A. G. *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press, 2018.
6. Auer, P., Cesa-Bianchi, N., & Fischer, P. *Finite-time Analysis of the Multiarmed Bandit Problem*. Machine Learning, 47(2):235–256, 2002.
7. Bellemare, M., Srinivasan, S., Ostrovski, G., Schaul, T., Saxton, D., & Munos, R. *Unifying Count-Based Exploration and Intrinsic Motivation*. Advances in Neural Information Processing Systems (NeurIPS), 2016.
8. Pathak, D., Agrawal, P., Efros, A. A., & Darrell, T. *Curiosity-driven Exploration by Self-supervised Prediction*. International Conference on Machine Learning (ICML), 2017.
9. Burda, Y., Edwards, H., Storkey, A., & Klimov, O. *Exploration by Random Network Distillation*. International Conference on Learning Representations (ICLR), 2019.
10. Fortunato, M., Azar, M. G., Piot, B., et al. *Noisy Networks for Exploration*. International Conference on Learning Representations (ICLR), 2018.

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
