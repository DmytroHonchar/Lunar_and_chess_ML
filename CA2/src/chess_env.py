from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import chess
import chess.pgn

log = logging.getLogger("chess.env")

MAX_MOVES = 200


@dataclass
class MatchResult:
    result: str
    reason: str
    moves_played: int
    history: list[chess.Move] = field(default_factory=list)


class ChessMatch:
    def __init__(self, white_agent, black_agent, max_moves: int = MAX_MOVES):
        self.white_agent = white_agent
        self.black_agent = black_agent
        self.board = chess.Board()
        self.history: list[chess.Move] = []
        self.max_moves = max_moves

    def play(self) -> MatchResult:
        for ply in range(1, self.max_moves + 1):
            if self.board.is_game_over(claim_draw=True):
                return self._finish(ply - 1, f"native: {self.board.outcome(claim_draw=True).termination.name}")

            agent = self.white_agent if self.board.turn == chess.WHITE else self.black_agent
            color = "W" if self.board.turn == chess.WHITE else "B"
            log.info("Move %d (%s %s) FEN=%s", ply, color, agent.name, self.board.fen())

            move = agent.get_move(self.board)

            if move is None or move not in self.board.legal_moves:
                return self._finish(ply - 1, f"invalid/no move from {agent.name}", result="*")

            self.board.push(move)
            self.history.append(move)

        if self.board.is_game_over(claim_draw=True):
            return self._finish(self.max_moves, f"native: {self.board.outcome(claim_draw=True).termination.name}")
        return self._finish(self.max_moves, f"max_moves={self.max_moves} reached", result="1/2-1/2")

    def _finish(self, plies: int, reason: str, result: str | None = None) -> MatchResult:
        if result is None:
            result = self.board.result(claim_draw=True)
        log.info("GAME END: %s after %d plies (%s)", result, plies, reason)
        return MatchResult(result=result, reason=reason, moves_played=plies, history=list(self.history))

    def save_pgn(self, output_path, result: MatchResult, event_name: str = "LLM vs Random") -> str:
        game = chess.pgn.Game()
        game.headers["Event"] = event_name
        game.headers["Date"] = datetime.now().strftime("%Y.%m.%d")
        game.headers["White"] = self.white_agent.name
        game.headers["Black"] = self.black_agent.name
        game.headers["Result"] = result.result
        game.headers["Termination"] = result.reason

        node = game
        for mv in result.history:
            node = node.add_main_variation(mv)

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        pgn_text = str(game)
        with open(output_path, "w") as f:
            f.write(pgn_text)
        return pgn_text