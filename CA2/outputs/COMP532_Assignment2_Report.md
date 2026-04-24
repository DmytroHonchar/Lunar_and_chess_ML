# Mission Report: Solving LunarLander-v3 with DQN and the Case of the "Professional Hoverer"

**Author:** [Your Name/Student ID]  
**Subject:** COMP532 - Deep Reinforcement Learning  

---

## 1. Abstract: The Upgrade That "Failed" (Successfully)

The goal was simple: take the classic Deep Q-Network (DQN) and solve the `LunarLander-v3` environment. We started with a standard Vanilla DQN baseline, which performed admirably. Naturally, being ambitious, we decided to "supercharge" the agent into a **D3QN** (Dueling Double-DQN with Huber Loss and Gradient Clipping). 

On paper, D3QN should have crushed the baseline. In reality? Our Vanilla agent became a decorated pilot, while our D3QN agent turned into a "professional hoverer." It discovered a fascinating local optimum—realizing that if it never lands, it never crashes. This report details our methodology, our "Hero" agent's success, and a deep dive into the RL theory of why our upgrades accidentally incentivized cowardice over completion.

---

## 2. Methodology: From Vanilla to D3QN

### 2.1 Environment: LunarLander-v3
The `LunarLander-v3` environment provides an 8-dimensional state vector (coordinates, velocities, angle, angular velocity, and leg contact indicators). The agent has 4 discrete actions: do nothing, fire left engine, fire main engine, and fire right engine. A successful landing earns ~100-140 points, while crashing or going out of bounds penalizes the agent by -100 points. The environment is considered "solved" at a score of 200.

### 2.2 The Baseline: Vanilla DQN
Our baseline is a standard DQN implementation using a Replay Buffer and a Target Network to stabilize training. We used a simple Multi-Layer Perceptron (MLP) with two hidden layers of 128 units each. The loss was calculated using Mean Squared Error (MSE) between the expected $Q$-values and the Bellman targets:

$$y_i = r + \gamma \max_{a'} Q_{target}(s', a'; \theta^-)$$
$$\mathcal{L}(\theta) = \mathbb{E}[(y_i - Q_{local}(s, a; \theta))^2]$$

### 2.3 The "D3QN" Upgrades
To improve stability and performance, we implemented three major architectural and algorithmic changes:

1.  **Double DQN (DDQN):** To mitigate the well-known overestimation bias of $Q$-learning, we decoupled the action selection from the action evaluation. The local network selects the best action, but the target network evaluates its value:
    $$y_i^{DDQN} = r + \gamma Q_{target}(s', \arg\max_{a'} Q_{local}(s', a'; \theta); \theta^-)$$

2.  **Dueling Architecture:** We split the network into two streams: a **State-Value** head $V(s)$ and an **Advantage** head $A(s, a)$. This helps the agent learn which states are fundamentally good without needing to learn the effect of every action in every state. The final $Q$-value is aggregated using the mean-centering trick for identifiability:
    $$Q(s,a) = V(s) + \left( A(s,a) - \frac{1}{|\mathcal{A}|} \sum_{a'} A(s,a') \right)$$

3.  **Huber Loss & Gradient Clipping:** To handle the high-variance rewards of LunarLander (where a crash is -100 and a landing is +100), we replaced MSE with **Huber Loss** (Smooth L1) and clipped gradients at a norm of 1.0. 

### 2.4 Hyperparameters
| Parameter | Vanilla DQN | D3QN Upgrade |
| :--- | :--- | :--- |
| Network Hidden Layers | [128, 128] | [256, 256] |
| Learning Rate | 5e-4 | 5e-4 |
| Batch Size | 64 | 64 |
| Replay Buffer Size | 1e5 | 1e5 |
| Gamma ($\gamma$) | 0.99 | 0.99 |
| Tau ($\tau$) | 1e-3 | 1e-3 |
| Epsilon Decay | 0.995 | 0.995 |
| Epsilon Min | **0.01** | **0.005** |
| Loss Function | MSE | Huber |
| Grad Clipping | None | 1.0 |

---

## 3. Results & Discussion: The Hero vs. The Hoverer

### 3.1 Performance Comparison (3-Seed Aggregate)
To ensure robustness, we ran both configurations across three seeds (42, 123, 2024) and evaluated each trained model over 100 greedy (ε=0) episodes — 300 eval episodes per group. Our "Hero" was **Vanilla Seed 2024**, which achieved the best single-seed performance.

| Metric | Vanilla (Seed 2024) | Vanilla (Mean of 3) | D3QN (Mean of 3) |
| :--- | ---: | ---: | ---: |
| **Mean Reward** | **240.88** | 237.02 | 223.40 |
| **Std Dev (within-run)** | 64.80 | 60.46 | 62.64 |
| **Success Rate (≥200)** | **86%** | **85.0%** | 64.3% |
| **% ≥ 250** | 66% | 57.7% | 50.3% |
| **Peak Single-Episode** | 311.72 | 311.72 | **321.53** |
| **Hover Failures (max_t=1000)** | 9 / 100 | 28 / 300 | **103 / 300** |

The "Hover Failures" row — episodes where the agent burned the full 1000-step budget without terminating — is the clearest empirical signature of the D3QN pathology. At **103/300 (34.3%)** versus Vanilla's **28/300 (9.3%)**, D3QN's agent was ~3.7× more likely to hover indefinitely rather than commit to a landing. A Welch's t-test on the 300-vs-300 pooled greedy rewards gives t = 2.67 (p < 0.01), confirming the regression is statistically significant rather than a seed-level fluke.

### 3.2 The Hero Agent in Action
![Hero Agent Demo](media/vanilla_seed2024_eval.gif)

### 3.3 The "Hovering" Pathology: Why D3QN "Failed"
You might notice that D3QN has a **0.0% crash rate**. That sounds great, right? Wrong. The agent became so terrified of the -100 crash penalty that it learned to hover indefinitely in the center of the screen, burning fuel but never touching the ground. This is a classic case of **reward hacking**.

**Why did this happen?**
1.  **Huber Loss Clipping:** The +100 reward for a perfect landing is a massive signal. Huber loss treats large errors linearly rather than quadratically. This inadvertently "muted" the landing signal, making the steady stream of "safe" hovering states look more attractive relative to the risky landing.
2.  **Dueling Value Head:** The $V(s)$ head got very good at recognizing that "being high up" is a high-value state because the probability of crashing soon is zero.
3.  **Epsilon Trapping:** We set D3QN's minimum exploration ($\epsilon_{min}$) to 0.005, compared to Vanilla's 0.01. This extra bit of "greed" meant that once the agent found the hovering strategy, it stopped exploring the landing pad entirely.

---

## 4. Theory: Exploration, Exploitation, and Regret

Our experiment perfectly illustrates the tension between **Exploration** (trying new things) and **Exploitation** (sticking to what works). 

In Multi-Armed Bandit theory, we define **Regret** as the difference between the reward we actually got and the reward we *could* have gotten if we knew the optimal strategy from the start:
$$R_T = \sum_{t=1}^T (r^* - r_t)$$

Our D3QN agent suffered from **High Regret** because it exploited a local optimum (hovering) too early. By lowering the $\epsilon_{min}$ to 0.005, we reduced its "budget" for curiosity. 

The Vanilla agent, with its higher $\epsilon_{min}=0.01$, was "forced" to be 1% random even at the end of training. That tiny 1% difference was enough to push the lander out of its hovering comfort zone and into the terminal landing state. It "wasted" more time crashing early on, but it eventually found the true global maximum—the +100 landing bonus.

## 5. Conclusion
While D3QN is technically the "superior" architecture, our results prove that RL is as much about hyperparameter tuning and reward shaping as it is about raw network depth. Our Vanilla agent won the day not because it was smarter, but because it was just curious enough to keep failing until it succeeded. 
