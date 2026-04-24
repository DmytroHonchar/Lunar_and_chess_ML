# Mission Report: Solving LunarLander-v3 with DQN and the Case of the "Professional Hoverer"

**Author:** [Your Name/Student ID]  
**Subject:** COMP532 - Deep Reinforcement Learning  

---

## 1. Abstract: the upgrade that "failed" (successfully)

The goal was simple: take a Deep Q-Network (DQN) and solve `LunarLander-v3`. I started with a Vanilla DQN baseline, which worked fine. Then I tried to "supercharge" it into a D3QN (Dueling Double-DQN with Huber loss and gradient clipping).

On paper D3QN should have beaten the baseline. It didn't. The Vanilla agent became a competent pilot; the D3QN agent became a "professional hoverer." It found a local optimum: if you never land, you never crash. The rest of this report walks through how that happened.

---

## 2. Methodology: from Vanilla to D3QN

### 2.1 Environment: LunarLander-v3
`LunarLander-v3` provides an 8-dimensional state vector (coordinates, velocities, angle, angular velocity, and leg contact indicators). The agent has 4 discrete actions: do nothing, fire left engine, fire main engine, fire right engine. A successful landing earns around 100–140 points. A crash or out-of-bounds costs -100. The environment is considered "solved" at a score of 200.

### 2.2 The baseline: Vanilla DQN
The baseline is a standard DQN with a replay buffer and a target network. I used an MLP with two hidden layers of 128 units. Loss is MSE between the expected $Q$-values and the Bellman targets:

$$y_i = r + \gamma \max_{a'} Q_{target}(s', a'; \theta^-)$$
$$\mathcal{L}(\theta) = \mathbb{E}[(y_i - Q_{local}(s, a; \theta))^2]$$

### 2.3 The D3QN upgrades
Three changes on top of the baseline.

1. **Double DQN (DDQN).** To reduce $Q$-learning's overestimation bias, action selection is decoupled from action evaluation. The local network picks the best action; the target network scores it:
    $$y_i^{DDQN} = r + \gamma Q_{target}(s', \arg\max_{a'} Q_{local}(s', a'; \theta); \theta^-)$$

2. **Dueling architecture.** The network splits into a state-value head $V(s)$ and an advantage head $A(s, a)$. The agent can learn that a state is good without having to learn the effect of every action in it. Aggregation uses the mean-centering trick for identifiability:
    $$Q(s,a) = V(s) + \left( A(s,a) - \frac{1}{|\mathcal{A}|} \sum_{a'} A(s,a') \right)$$

3. **Huber loss and gradient clipping.** LunarLander rewards have high variance (-100 for a crash, +100 for a landing), so I swapped MSE for Huber (Smooth L1) loss and clipped gradients at a norm of 1.0.

### 2.4 Hyperparameters
| Parameter | Vanilla DQN | D3QN Upgrade |
| :--- | :--- | :--- |
| Network hidden layers | [128, 128] | [256, 256] |
| Learning rate | 5e-4 | 5e-4 |
| Batch size | 64 | 64 |
| Replay buffer size | 1e5 | 1e5 |
| Gamma ($\gamma$) | 0.99 | 0.99 |
| Tau ($\tau$) | 1e-3 | 1e-3 |
| Epsilon decay | 0.995 | 0.995 |
| Epsilon min | 0.01 | 0.005 |
| Loss function | MSE | Huber |
| Grad clipping | None | 1.0 |

---

## 3. Results and discussion: the Hero vs the Hoverer

### 3.1 Performance comparison (3-seed aggregate)
I ran both configurations across three seeds (42, 123, 2024) and evaluated each trained model over 100 greedy ($\epsilon=0$) episodes, so 300 eval episodes per group. The "Hero" was Vanilla Seed 2024, which had the best single-seed performance.

| Metric | Vanilla (Seed 2024) | Vanilla (Mean of 3) | D3QN (Mean of 3) |
| :--- | ---: | ---: | ---: |
| Mean reward | 240.88 | 237.02 | 223.40 |
| Std dev (within-run) | 64.80 | 60.46 | 62.64 |
| Success rate (≥200) | 86% | 85.0% | 64.3% |
| % ≥ 250 | 66% | 57.7% | 50.3% |
| Peak single-episode | 311.72 | 311.72 | 321.53 |
| Hover failures (max_t=1000) | 9 / 100 | 28 / 300 | 103 / 300 |

The "Hover failures" row counts episodes that burned the full 1000-step budget without terminating. That is the clearest empirical signature of the D3QN pathology. At 103/300 (34.3%) versus Vanilla's 28/300 (9.3%), D3QN was about 3.7× more likely to hover indefinitely than to commit to a landing. A Welch's t-test on the pooled 300-vs-300 greedy rewards gives t = 2.67 (p < 0.01), so the regression is not a seed-level fluke.

### 3.2 The Hero agent in action
![Hero Agent Demo](media/vanilla_seed2024_eval.gif)

### 3.3 The "hovering" pathology: why D3QN "failed"
D3QN has a 0.0% crash rate, which sounds great until you watch it play. The agent became so afraid of the -100 crash penalty that it learned to hover in the middle of the screen, burning fuel but never touching ground. This is reward hacking.

Why it happened:
1. **Huber loss clipping.** The +100 landing reward is a big signal. Huber treats large errors linearly instead of quadratically, which effectively mutes that signal. The steady trickle of "safe" hovering states ends up looking more attractive than the risky landing.
2. **Dueling value head.** $V(s)$ got very good at recognising that "being high up" is a high-value state, because the immediate probability of crashing is zero.
3. **Epsilon trapping.** I set D3QN's $\epsilon_{min}$ to 0.005, versus Vanilla's 0.01. Once the agent found the hovering strategy, that extra bit of greed meant it stopped exploring the landing pad.

---

## 4. Theory: exploration, exploitation, and regret

Exploration and exploitation pull in opposite directions, and this experiment shows the cost of getting the balance wrong.

In Multi-Armed Bandit theory, regret is the gap between the reward you actually got and the reward you would have got with the optimal strategy from the start:
$$R_T = \sum_{t=1}^T (r^* - r_t)$$

D3QN ended up with high regret because it exploited a local optimum (hovering) too early. Lowering $\epsilon_{min}$ to 0.005 cut its budget for curiosity.

The Vanilla agent, with $\epsilon_{min}=0.01$, was forced to act randomly 1% of the time even late in training. That 1% was enough to kick it out of the hovering basin and into a real landing. It wasted more time crashing early on, then found the +100 landing bonus.

## 5. Conclusion
D3QN is the "superior" architecture on paper. In this run, hyperparameters and reward shaping mattered more than network depth. The Vanilla agent won because its slightly higher exploration floor kept it failing long enough to stumble into the right behaviour.

One honest caveat: I did not hold network capacity constant between the two runs. Vanilla used `[128, 128]` hidden units while D3QN used `[256, 256]`, so the "D3QN upgrade" bundled an architectural change (Double + Dueling + Huber) with a **4× increase in parameter count**. That's a confounding variable — I can't cleanly attribute the hovering pathology to the D3QN math versus the simple fact that a larger network has more capacity to overfit to the "stay safe up high" local optimum. A fairer follow-up would be to re-run D3QN at `[128, 128]` (and Vanilla at `[256, 256]`) to separate architecture from capacity.

---

## 6. Optional extension: chess agent (+10 marks)

The second half of this project was a detour into LLM-driven chess. Final scoreboard: 33 wins, 17 draws, 0 losses over 50 games against a random opponent. The path to that scoreboard involved two API providers, a rate-limit disaster, and eventually giving up on cloud inference and running everything on my laptop.

### 6.1 The initial struggle: burned tokens and rate-limit cascades

**Attempt 1: Gemini API.** My first version sent the full board FEN plus the complete list of legal moves to Google's Gemini API and asked for a move. It worked for about an hour. Between a bug in my retry loop (which re-queried on every parse failure instead of backing off) and the fact that I was calling it on every ply of a 200-move game, I burned through my free-tier token allowance in one afternoon. Time to migrate.

**Attempt 2: Groq API.** I switched to Groq running Llama 3.3 70B, which was much faster per call. The speed didn't save me. It just meant I hit the 6,000 tokens-per-minute (TPM) ceiling faster. Every evaluation run turned into a cascade of HTTP 429 errors, with the Groq client returning "try again in X seconds" messages that I then had to parse and respect. To keep the script running at all I had to force a 3.5-second sleep between every move, which meant a single 50-game evaluation was projected to take hours, with the script spending more time sleeping than thinking.

**Attempt 3: stripping the prompt.** To survive on the TPM budget, I tried compressing the prompt: no FEN, no piece list, just "pick move 1–N". The model became "lobotomized". It lost all spatial grounding, started hallucinating moves it couldn't see, and with temperature effectively random, the games turned into 200-move shuffles that ended in 50-move-rule draws. Starving the model of context to save tokens was not the answer.

At that point I had two separate problems: the API was too expensive and too slow, and the prompt design was too fragile. I fixed them in that order, which is the opposite of their importance.

### 6.2 The solution: hybrid architecture and heuristics

Most moves in a chess position are obviously bad. I shouldn't be spending API calls asking an LLM to rule them out when `python-chess` can do that filtering in microseconds. So I rebuilt the agent as a hybrid heuristic/LLM design (`src/chess_agents.py`): the Python side does the tactical bookkeeping and the LLM only decides between a handful of pre-vetted candidates.

The pipeline inside `LLMAgent.get_move`:

1. **Mate-in-1 scanner.** Before any API call, iterate over every move that gives check and push it to test for checkmate. If one mates, play it immediately, no LLM involvement. This one addition was responsible for every single win in the final evaluation.

2. **The curated menu (≤ 8 moves).** From the ~30–40 legal moves, filter down to: up to 5 priority moves (captures and checks) and up to 3 safe quiet moves (quiet moves whose destination square is *not* attacked by the opponent, so the agent at least avoids walking into a capture). If no safe quiets exist in sparse endgames, fall back to all quiets. The list is capped at 8, small enough to fit in a tiny prompt and large enough for the LLM to have a real choice.

3. **Strict prompting.** A short system prompt ("You are a chess move selector... output only the integer, no SAN, no words, no punctuation"), two few-shot examples to clamp the format, and a user prompt containing just the truncated FEN (side to move plus piece positions) and the numbered list. Completion is hard-capped with `temperature=0`, `max_tokens=3`, and stop tokens on whitespace and punctuation.

4. **The safety net.** Since the LLM only sees integers mapped to *my* pre-built list, it cannot play an illegal move. Parser behaviour: a valid integer in range gets looked up and played; unparseable output triggers one retry with a stricter reminder ("Reply with ONE integer from 1 to N"); if that's still garbage, or the API dies twice, the agent falls back to a random move *from the curated list* so the game always makes progress.

The LLM can't crash the game, can't hallucinate an illegal move, and only gets asked the one question it's actually good at: of these eight plausible candidates, which one looks best?

### 6.3 The hardware pivot: local inference on Apple Silicon

The hybrid design fixed the intelligence problem. It did not fix the TPM problem. I was still sleeping 3.5 s between moves on Groq, so I pulled the plug on cloud inference entirely.

I installed Ollama on my M4 MacBook Pro (16 GB unified memory) and pulled Llama 3.1 8B. The agent code already spoke the OpenAI chat-completions API, so swapping the client's `base_url` to `http://localhost:11434/v1` and setting a placeholder API key was a one-line change. After that:

- The 3.5-second inter-call delay became 0.0 s. No rate limits when you own the silicon.
- HTTP round-trips collapsed from hundreds of ms to single-digit ms. Inference latency is now dominated by the model itself.
- No more 429s, no network flakes, no parsing "try again in X seconds" strings.
- The first call of a session still takes ~60 s (loading 8B parameters into RAM). Every subsequent call is fast. I set the HTTP timeout to 120 s specifically to absorb that one-time warmup.

This is the configuration used for the final evaluation.

### 6.4 Final results (50 games vs Random Agent)

50 games, LLM alternating colours (25 as White, 25 as Black), opponent is a uniform-random legal-move agent seeded at 42 for reproducibility.

| Metric | Value |
| :--- | ---: |
| Games played | 50 |
| Wins | 33 |
| Draws | 17 |
| Losses | 0 |
| Win rate | 66% |
| Non-loss rate | 100% |
| Mate-in-1 wins (scanner) | 33 / 33 |
| API calls made | ~2,600 |
| Unparseable LLM replies | 0 |
| Retries needed | 0 |
| Fallbacks to random | 0 |
| Mean wall-clock / game | ~20 s |

The Mate-in-1 scanner did all the finishing. Every one of the 33 wins was delivered by the native Python checkmate detector, not the LLM. The LLM's job was to survive the middlegame without blundering; the scanner closed out the point whenever a forced mate appeared.

The other thing worth flagging is 100% format compliance. Across roughly 2,600 prompts, Llama 3.1 8B returned a valid integer every single time. Zero retries, zero fallbacks. A tight system prompt plus two few-shot examples plus `max_tokens=3` plus stop tokens on whitespace made malformed output basically impossible.

The 17 draws are mostly 50-move-rule and threefold-repetition draws in endgames where the random opponent had too little material left to lose and the LLM had no clear plan to win. Those are positions a heuristic middlegame-savvy model without a real search isn't going to convert.

![Chess Results — 50 Games](media/chess_games/results.png)

![Sample Game GIF](media/chess_games/sample_game.gif)

### 6.5 Takeaway

The chess extension was meant to be a side quest and ended up teaching me more about LLM engineering than the main RL project did. Mundane lesson: don't ask an LLM to do work your environment can do for you for free. Once `python-chess` was handling legality, safety, and mate detection, the LLM's remaining job was narrow enough that even an 8B local model could do it with zero format errors. The whole pipeline cost £0 to run and finished a 50-game evaluation in under 20 minutes, down from the multi-hour, rate-limited cloud version it started as.
