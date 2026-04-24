# LLM Chess Agent Evaluation Report

## 1. Methodology & Agent Design
The agent employs a **Hybrid Heuristic-LLM Approach**. Relying purely on an LLM to evaluate all legal chess moves is highly inefficient and quickly exceeds API Token-Per-Minute (TPM) limits. Furthermore, when deprived of full spatial grounding, LLMs often struggle with deep tactical planning.

To solve this, the agent uses a heuristic filter to prune the action space. It uses `python-chess` to identify all priority moves (checks and captures) and safe positional moves (quiet moves not stepping into immediate attack). It curates a maximum of 8 high-quality candidate moves. The LLM acts as a stochastic policy over this curated list, providing strategic selection without processing the entire legal move space. Additionally, a native "Mate-in-1" scanner bypasses the LLM entirely to execute immediate killshots, and any position with only one legal move is played directly without calling the API.

## 2. API & Model Configuration
- **Model Utilised:** `llama-3.1-8b-instant` via the Groq API (configurable through the `GROQ_MODEL` environment variable).
- **Constraints:** To prevent TPM throttling against Groq's 6,000 TPM free-tier ceiling, the agent uses strict leading-edge pacing (3.5 seconds between requests) and caps the output at `max_tokens=3`. The request is hard-stopped on whitespace/punctuation tokens to prevent conversational leakage.

## 3. Prompting & Interaction Design
To preserve tokens while maintaining contextual grounding, the prompt strips away unnecessary FEN metadata (castling rights, halfmove/fullmove clocks) and provides only the board piece placement and turn colour. The curated moves are provided as an indexed list.

The interaction uses three layers to clamp a small instruct model into strict compliance:
1. A **system prompt** telling the model it is a "chess move selector" that must output exactly one integer with no words, SAN, punctuation, or apologies.
2. **Two few-shot examples** showing a user turn followed by an assistant turn containing only a single digit.
3. The live **user turn** follows the identical format: short FEN, numbered moves, and the instruction *"Choose the strongest move. Reply with the number only."*

## 4. Legal Move Verification
The mechanism for ensuring legal moves is deterministic. The LLM does not generate chess notation (SAN/UCI). Instead, it returns an integer index corresponding to the numbered list of pre-verified, legal moves sent in the prompt. The parser extracts the integer and maps it back to the `chess.Move` object. Any integer outside the offered range, or any non-integer output, is treated as unparseable.

## 5. Handling Invalid Moves
If the LLM hallucinates formatting (e.g. replies with an out-of-range number or a conversational fragment), the system employs a two-tier safety net:
1. **Retry loop:** one additional prompt is issued, this time echoing the previous bad reply and stating the legal integer range (`"Reply with ONE integer from 1 to N"`). On rate-limit (429) errors, the inner retry loop honours Groq's `Retry-After` hint and sleeps for the indicated duration (up to 5 attempts).
2. **Heuristic fallback:** if the LLM still fails, the agent plays a random move from the already-curated candidate list, preventing the game from crashing.
3. **Game-level fail-safe:** if the agent returns `None` (API dead), the environment aborts the game with `result="*"`, and an evaluation-level circuit breaker stops the whole run after 3 consecutive aborts.

## 6. Reproducibility Limitations
- **Non-determinism:** LLM APIs are inherently non-deterministic due to server-side load balancing and floating-point reduction order, even with `temperature=0.0`.
- **Model drift:** Groq periodically updates its hosted models; historical results may not reproduce exactly after a model version change.
- **Rate limits:** Evaluation speed is deliberately throttled to stay under Groq's 6,000 TPM free-tier limit. Running evaluation scripts concurrently, or on a different tier, will change the pacing characteristics and can produce API aborts.
- **Environment:** `cairosvg` requires the native Cairo library (`brew install cairo` on macOS, `apt-get install libcairo2-dev` on Debian/Ubuntu).

## 7. Results
The hybrid LLM agent was evaluated against a straightforward Random Baseline agent over 50 games (25 as White, 25 as Black, `MAX_MOVES=200`). Win / Draw / Loss / Aborted counts are reported below.

![Results Chart](outputs/media/chess_games/results.png)

### Example Gameplay
Below is an animated demonstration of the LLM agent playing against the baseline; the last move is highlighted each frame.

![Sample Gameplay](outputs/media/chess_games/sample_game.gif)
