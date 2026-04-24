from __future__ import annotations

import logging
import os
import random
import re
import time

import chess
from dotenv import load_dotenv
from groq import Groq
from openai import OpenAI

log = logging.getLogger("chess.agent")

# ==============================================================================
# GROQ API SETUP
# ==============================================================================
'''
# code for api call groq
load_dotenv()
_GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
if not _GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY not set. Create a .env file with GROQ_API_KEY=<your-key>."
    )

_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
_HTTP_TIMEOUT_SEC = 20.0
_CLIENT = Groq(api_key=_GROQ_API_KEY, timeout=_HTTP_TIMEOUT_SEC, max_retries=0)

_API_CALL_DELAY_SEC = 3.5
_last_call_ts: float = 0.0

'''
# ==============================================================================
# LOCAL OLLAMA API SETUP
# ==============================================================================
# Point to your local Ollama server
_LOCAL_URL = "http://localhost:11434/v1" 

# Put the exact name of the model you downloaded (e.g., "llama3.1" or "qwen3.5:9b")
_MODEL = "llama3.1" 

# Give your Mac time to load the model into RAM on the very first move
_HTTP_TIMEOUT_SEC = 120.0 

_CLIENT = OpenAI(
    base_url=_LOCAL_URL, 
    api_key="ollama", # The library requires a string, but Ollama ignores it
    timeout=_HTTP_TIMEOUT_SEC, 
    max_retries=0
)

# ZERO DELAY: You have no rate limits locally! This makes it lightning fast.
_API_CALL_DELAY_SEC = 0.0 
_last_call_ts: float = 0.0

# ==============================================================================
# STRICT COMPLIANCE PROMPTING (system + few-shot to clamp 8B-instant)
# ==============================================================================
_SYSTEM_PROMPT = (
    "You are a chess move selector. You receive a numbered list of legal moves "
    "and MUST respond with exactly one integer from that list. "
    "Output only the integer. No words, no SAN, no punctuation, no apologies, "
    "no explanations, no code fences. If unsure, still output a single integer."
)

_FEW_SHOT: list[dict] = [
    {"role": "user", "content":
        "FEN: rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w\n"
        "Moves:\n1. e4\n2. d4\n3. Nf3\n4. c4\n5. Nc3\n6. e3\n7. g3\n8. b3\n"
        "Choose the strongest move. Reply with the number only."},
    {"role": "assistant", "content": "1"},
    {"role": "user", "content":
        "FEN: r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w\n"
        "Moves:\n1. Bb5\n2. Bc4\n3. d4\n4. Nc3\n5. d3\n6. h3\n"
        "Choose the strongest move. Reply with the number only."},
    {"role": "assistant", "content": "1"},
]


# ==============================================================================
# API CALL (rate-limited, single-shot, strict messages)
# ==============================================================================
def call_llm_api(user_prompt: str) -> str:
    global _last_call_ts
    max_retries = 5

    messages = (
        [{"role": "system", "content": _SYSTEM_PROMPT}]
        + _FEW_SHOT
        + [{"role": "user", "content": user_prompt}]
    )

    for attempt in range(max_retries):
        now = time.monotonic()
        if now - _last_call_ts < _API_CALL_DELAY_SEC:
            time.sleep(_API_CALL_DELAY_SEC - (now - _last_call_ts))

        _last_call_ts = time.monotonic()

        log.info("API call -> %s (user chars=%d)", _MODEL, len(user_prompt))
        try:
            resp = _CLIENT.chat.completions.create(
                model=_MODEL,
                messages=messages,
                temperature=0.0,
                top_p=1.0,
                max_tokens=3,
                stop=["\n", ".", " ", ","],
            )
            text = (resp.choices[0].message.content or "").strip()
            log.info("API response: %r", text)
            return text

        except Exception as e:
            err_msg = str(e)
            log.error("API error (attempt %d/%d): %s", attempt + 1, max_retries, err_msg)
            
            if "429" in err_msg or "rate_limit" in err_msg.lower():
                wait_time = 6.0 
                match_s = re.search(r"try again in ([0-9.]+)s", err_msg)
                match_ms = re.search(r"try again in ([0-9.]+)ms", err_msg)
                
                if match_s:
                    wait_time = float(match_s.group(1)) + 1.0
                elif match_ms:
                    wait_time = float(match_ms.group(1)) / 1000.0 + 1.0
                    
                log.warning("Rate limit hit! Sleeping for %.2f seconds before retry...", wait_time)
                time.sleep(wait_time)
            else:
                return ""

    return ""


# ==============================================================================
# AGENTS
# ==============================================================================
class BaseAgent:
    def __init__(self, name: str) -> None:
        self.name = name

    def get_move(self, board: chess.Board) -> chess.Move | None:
        raise NotImplementedError


class RandomAgent(BaseAgent):
    def __init__(self, name: str = "RandomAgent", seed: int | None = None) -> None:
        super().__init__(name)
        self._rng = random.Random(seed)

    def get_move(self, board: chess.Board) -> chess.Move:
        return self._rng.choice(list(board.legal_moves))


class LLMAgent(BaseAgent):
    MAX_API_CALLS_PER_MOVE = 2

    def __init__(self, name: str = "LLMAgent") -> None:
        super().__init__(name)
        self.stats = {
            "calls": 0,
            "retries": 0,
            "api_errors": 0,
            "unparseable": 0,
            "forced_skipped": 0,
            "mate_in_1": 0,
            "fallback_random": 0,
            "valid_moves": 0,
        }

    @staticmethod
    def _find_mate_in_one(board: chess.Board, legal: list[chess.Move]) -> chess.Move | None:
        for m in legal:
            if not board.gives_check(m):
                continue
            board.push(m)
            mate = board.is_checkmate()
            board.pop()
            if mate:
                return m
        return None

    @staticmethod
    def _build_prompt(numbered: list[tuple[int, str]], fen: str) -> str:
        block = "\n".join(f"{i}. {san}" for i, san in numbered)
        short_fen = " ".join(fen.split()[:2])
        return (
            f"FEN: {short_fen}\n"
            f"Moves:\n{block}\n"
            "Choose the strongest move. Reply with the number only."
        )

    @staticmethod
    def _parse(text: str, numbered: list[tuple[int, str]],
               san_to_move: dict[str, chess.Move]) -> chess.Move | None:
        if not text:
            return None
        t = text.strip()

        idx: int | None = int(t) if t.isdigit() else None
        if idx is None:
            m = re.search(r"(?:^|[^A-Za-z0-9])(\d+)(?:[^A-Za-z0-9]|$)", t)
            if m:
                idx = int(m.group(1))
        if idx is not None:
            for k, san in numbered:
                if k == idx:
                    return san_to_move[san]

        tokens = set(re.findall(r"[A-Za-z0-9+#=\-]+", t))
        for san in sorted(san_to_move.keys(), key=len, reverse=True):
            if san in tokens:
                return san_to_move[san]
        return None

    def get_move(self, board: chess.Board) -> chess.Move | None:
        legal = list(board.legal_moves)
        if not legal:
            return None
        if len(legal) == 1:
            mv = legal[0]
            self.stats["forced_skipped"] += 1
            log.info("[%s] forced move %s (API skipped)", self.name, board.san(mv))
            return mv

        mate = self._find_mate_in_one(board, legal)
        if mate is not None:
            self.stats["mate_in_1"] += 1
            log.info("[%s] mate-in-1 %s (API skipped)", self.name, board.san(mate))
            return mate

        random.shuffle(legal)
        
        # UPGRADE 1: Safe Moves Heuristic
        # Captures/Checks are kept. For quiet moves, we ensure we don't just blindly step onto an attacked square.
        opponent = not board.turn
        priority_moves = [m for m in legal if board.is_capture(m) or board.gives_check(m)]
        safe_quiet = [m for m in legal if not board.is_capture(m) and not board.gives_check(m) and not board.is_attacked_by(opponent, m.to_square)]
        
        # Fallback to all quiet moves if absolutely no "safe" quiet moves exist
        quiet_moves = safe_quiet if safe_quiet else [m for m in legal if not board.is_capture(m) and not board.gives_check(m)]
        
        # UPGRADE 2: Ensure Diversity
        # Take up to 5 priority moves, and fill the rest of the 8 slots with quiet moves
        num_priority = min(5, len(priority_moves))
        num_quiet = min(8 - num_priority, len(quiet_moves))
        
        curated_moves = priority_moves[:num_priority] + quiet_moves[:num_quiet]
        
        # Pad with remaining legal moves if we somehow didn't reach 8 (rare, but possible in sparse endgames)
        if len(curated_moves) < min(8, len(legal)):
            remaining = [m for m in legal if m not in curated_moves]
            curated_moves += remaining[:8 - len(curated_moves)]
            
        random.shuffle(curated_moves)
        
        san_to_move = {board.san(m): m for m in curated_moves}
        numbered = list(enumerate(san_to_move.keys(), start=1))
        prompt = self._build_prompt(numbered, board.fen())

        n = len(numbered)
        text = ""
        for attempt in range(1, self.MAX_API_CALLS_PER_MOVE + 1):
            current_prompt = prompt if attempt == 1 else (
                prompt + f"\nYour previous reply {text!r} was invalid. Reply with ONE integer from 1 to {n}. Nothing else."
            )
            
            self.stats["calls"] += 1
            text = call_llm_api(current_prompt)
            
            if text:
                move = self._parse(text, numbered, san_to_move)
                if move is not None:
                    self.stats["valid_moves"] += 1
                    log.info("[%s] chose %s (attempt %d)", self.name, board.san(move), attempt)
                    return move

                self.stats["unparseable"] += 1
                if attempt < self.MAX_API_CALLS_PER_MOVE:
                    self.stats["retries"] += 1
                    log.warning("[%s] unparseable %r, retrying once", self.name, text)
            else:
                self.stats["api_errors"] += 1
                break 

        fallback_move = random.choice(curated_moves)
        self.stats["fallback_random"] += 1
        log.warning("[%s] API failed/unparseable, falling back to heuristic move: %s", self.name, board.san(fallback_move))
        return fallback_move