"""Run N chess games. Each game runs ONCE, always terminates, bounded API usage."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from tqdm import tqdm

from chess_agents import LLMAgent, RandomAgent
from chess_env import ChessMatch, MatchResult
from visualize_chess import plot_results, pgn_to_gif

log = logging.getLogger("chess.eval")

# ==============================================================================
# CIRCUIT BREAKER: stop evaluation if API is clearly dead
# ==============================================================================
MAX_CONSECUTIVE_ABORTS = 3


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )


def _score(result: MatchResult, llm_is_white: bool) -> str | None:
    if result.result == "*":
        return None
    if result.result == "1-0":
        return "win" if llm_is_white else "loss"
    if result.result == "0-1":
        return "win" if not llm_is_white else "loss"
    return "draw"


def run_one(llm: LLMAgent, rnd: RandomAgent, llm_is_white: bool,
            out_path: Path) -> MatchResult:
    white, black = (llm, rnd) if llm_is_white else (rnd, llm)
    match = ChessMatch(white, black)
    result = match.play()
    match.save_pgn(out_path, result,
                   event_name=f"LLM {'White' if llm_is_white else 'Black'} vs Random")
    return result


def evaluate(n_games: int = 50, verbose: bool = False) -> dict:
    _setup_logging(verbose)
    llm = LLMAgent(name="LLM_Master")
    rnd = RandomAgent(name="Random_Base", seed=42)

    stats = {"win": 0, "draw": 0, "loss": 0, "aborted": 0}
    reasons: dict[str, int] = {}
    results_dir = Path(__file__).resolve().parent.parent / "outputs" / "media" / "chess_games"
    results_dir.mkdir(parents=True, exist_ok=True)

    white_games = n_games // 2
    black_games = n_games - white_games

    print(f"Starting Chess Evaluation: {n_games} games...")
    print("💡 Tip: Press Ctrl+C in the terminal at any time to safely stop and view partial results.")

    consecutive_aborts = 0
    stop_early = False

    # ==========================================================================
    # GAME EXECUTION LOOP (Wrapped in try/except for graceful manual exit)
    # ==========================================================================
    try:
        for i in tqdm(range(white_games), desc="LLM as White"):
            r = run_one(llm, rnd, True, results_dir / f"game_white_{i}.pgn")
            reasons[r.reason] = reasons.get(r.reason, 0) + 1
            bucket = _score(r, llm_is_white=True)
            if bucket is None:
                stats["aborted"] += 1
                consecutive_aborts += 1
                if consecutive_aborts >= MAX_CONSECUTIVE_ABORTS:
                    log.error("Stopping eval: %d consecutive aborts", consecutive_aborts)
                    stop_early = True
                    break
            else:
                stats[bucket] += 1
                consecutive_aborts = 0

        if not stop_early:
            for i in tqdm(range(black_games), desc="LLM as Black"):
                r = run_one(llm, rnd, False, results_dir / f"game_black_{i}.pgn")
                reasons[r.reason] = reasons.get(r.reason, 0) + 1
                bucket = _score(r, llm_is_white=False)
                if bucket is None:
                    stats["aborted"] += 1
                    consecutive_aborts += 1
                    if consecutive_aborts >= MAX_CONSECUTIVE_ABORTS:
                        log.error("Stopping eval: %d consecutive aborts", consecutive_aborts)
                        break
                else:
                    stats[bucket] += 1
                    consecutive_aborts = 0

    except KeyboardInterrupt:
        print("\n\n⚠️ Evaluation interrupted manually by user (Ctrl+C).")
        print("Ending current game and generating partial summary...\n")

    # ==========================================================================
    # SUMMARY
    # ==========================================================================
    completed = stats["win"] + stats["draw"] + stats["loss"]
    skipped = max(0, n_games - completed - stats["aborted"])
    pct = (lambda k: f"{stats[k] / completed * 100:.1f}%") if completed else (lambda k: "n/a")

    print("\n" + "=" * 32)
    print("      CHESS EVALUATION")
    print("=" * 32)
    print(f"Target games  : {n_games}")
    print(f"Completed     : {completed}")
    print(f"LLM Wins      : {stats['win']} ({pct('win')})")
    print(f"LLM Losses    : {stats['loss']} ({pct('loss')})")
    print(f"Draws         : {stats['draw']} ({pct('draw')})")
    print(f"Aborted       : {stats['aborted']}")
    print(f"Skipped       : {skipped}")
    print(f"API stats     : {llm.stats}")
    print("-" * 32)
    print("Termination reasons:")
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  {v:4d}  {k}")
    print("=" * 32)

    # ==========================================================================
    # VISUALIZATION GENERATION
    # ==========================================================================
    print("\nGenerating visualizations...")
    try:
        plot_results(stats, results_dir / "results.png")
    except Exception as e:
        log.error("plot_results failed: %s", e)

    gif_target: Path | None = None
    llm_win_target: Path | None = None
    for pgn_file in sorted(results_dir.glob("*.pgn")):
        try:
            content = pgn_file.read_text()
        except OSError:
            continue
        if gif_target is None:
            gif_target = pgn_file
        is_white_game = pgn_file.name.startswith("game_white_")
        is_black_game = pgn_file.name.startswith("game_black_")
        if (is_white_game and 'Result "1-0"' in content) or \
           (is_black_game and 'Result "0-1"' in content):
            llm_win_target = pgn_file
            break

    chosen = llm_win_target or gif_target
    if chosen is not None:
        try:
            pgn_to_gif(chosen, results_dir / "sample_game.gif")
        except Exception as e:
            log.error("pgn_to_gif failed: %s", e)
    else:
        log.warning("No PGN files found to render as GIF.")

    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=50)
    p.add_argument("-v", "--verbose", action="store_true", help="per-move logging")
    args = p.parse_args()
    evaluate(args.games, verbose=args.verbose)