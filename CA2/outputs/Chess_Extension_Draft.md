# Optional Extension: LLM-Based Chess Agent — Strategic Reasoning or Fancy Randomness?

**Author:** [Your Name/Student ID]  
**Subject:** COMP532 - Deep Reinforcement Learning  

---

## 1. Objective
As an extension to our core LunarLander project, I wanted to explore the "other side" of modern AI: Large Language Models (LLMs). While our DQN agent learned from scratch through trial and error, this extension evaluates whether a pre-trained reasoning model like **Gemini 1.5 Flash** can handle the strict, discrete rules of Chess when compared against a purely stochastic **Random Agent** baseline.

---

## 2. Methodology

### 2.1 The Contenders
- **The Baseline (RandomAgent):** A simple agent that selects moves uniformly at random from the set of legal moves. It has no concept of "winning," only "legality."
- **The Challenger (LLMAgent):** Powered by the Gemini 1.5 Flash API. Unlike a traditional chess engine (Stockfish), this agent treats chess as a sequence-prediction problem based on its massive training data.

### 2.2 Prompting Design & "Grandmaster" Persona
To give the LLM the best chance of succeeding, I provided it with highly structured context for every turn:
1.  **State Encoding:** The board state was provided in **Forsyth-Edwards Notation (FEN)**.
2.  **Move Constraint:** To prevent the model from hallucinating impossible moves, I dynamically generated a numbered list of all **Legal moves** in Standard Algebraic Notation (SAN) and explicitly told the model it *must* pick from that list.
3.  **Instruction Tuning:** I used a "Grandmaster" persona prompt to focus the model's "attention" on strategic optimality.

### 2.3 Legal Move Enforcement & Fallback Procedure
The biggest technical hurdle was ensuring the LLM didn't "break" the game. LLMs are notorious for failing at strict discrete logic. I implemented a robust verification pipeline:
- **Regex Parsing:** The system parses the LLM's text output to extract a valid SAN move.
- **Validation:** Every move is cross-referenced with the `python-chess` legal move generator.
- **Max Retries:** If the LLM hallucinates an illegal move, the agent retries up to 3 times.
- **Random Fallback:** If the LLM fails after 3 attempts, the agent falls back to a `RandomAgent` move for that turn to keep the match alive.

---

## 3. Quantitative Results
I evaluated the LLM Agent against the Random Agent over **50 matches** (25 as White, 25 as Black).

| Metric | Result |
| :--- | :--- |
| **Total Games** | 50 |
| **LLM Win Rate** | [INSERT]% |
| **Random Win Rate** | [INSERT]% |
| **Draw Rate** | [INSERT]% |
| **Hallucination Rate** | [INSERT]% (Average retries/game) |

---

## 4. Discussion: Is it actually "thinking"?
[Run the evaluation and then update this section! Did the LLM win easily? Did it struggle with the "Grandmaster" persona? How often did the Random Fallback save the day?]

From a technical perspective, the most interesting finding was [INSERT FINDING]. Even without a dedicated search tree (like Monte Carlo Tree Search), the LLM managed to [INSERT OBSERVATION]. However, it is clear that without our **Legal Move List** prompting, the model would likely have "crashed" the game within the first 10 moves due to hallucinations. 

## 5. Conclusion
This extension highlights the power of **hybrid systems**. By combining the creative reasoning of an LLM with the rigid validation of a formal engine like `python-chess`, we created an agent that is both strategically interesting and 100% technically stable.
