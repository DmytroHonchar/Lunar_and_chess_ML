"""Post-evaluation visualization: W/D/L bar chart + sample-game GIF."""
from __future__ import annotations

import io
import logging
from pathlib import Path

log = logging.getLogger("chess.visualize")


# ==============================================================================
# RESULTS CHART (matplotlib required)
# ==============================================================================
def plot_results(stats: dict, out_path: str | Path) -> None:
    import matplotlib.pyplot as plt

    labels = ["Wins", "Draws", "Losses", "Aborted"]
    values = [stats.get("win", 0), stats.get("draw", 0),
              stats.get("loss", 0), stats.get("aborted", 0)]
    colors = ["#4CAF50", "#FFC107", "#F44336", "#9E9E9E"]

    plt.figure(figsize=(8, 6))
    bars = plt.bar(labels, values, color=colors)
    plt.title("LLM Hybrid Agent vs Random Agent")
    plt.ylabel("Number of Games")
    plt.ylim(0, max(values) + 5 if values else 10)

    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, yval + 0.5,
                 int(yval), ha="center", va="bottom")

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved results chart to {out_path}")


# ==============================================================================
# PGN -> ANIMATED GIF (chess + cairosvg + Pillow required)
# ==============================================================================
def pgn_to_gif(pgn_path: str | Path, out_path: str | Path,
               duration: float = 0.8, size: int = 400) -> None:
    import chess.pgn
    import chess.svg
    import cairosvg
    from PIL import Image

    with open(pgn_path) as f:
        game = chess.pgn.read_game(f)

    if game is None:
        log.error("Could not read PGN from %s", pgn_path)
        return

    board = game.board()
    images: list[Image.Image] = []

    svg_data = chess.svg.board(board, size=size)
    png_data = cairosvg.svg2png(bytestring=svg_data.encode("utf-8"))
    images.append(Image.open(io.BytesIO(png_data)))

    for move in game.mainline_moves():
        board.push(move)
        svg_data = chess.svg.board(board, lastmove=move, size=size)
        png_data = cairosvg.svg2png(bytestring=svg_data.encode("utf-8"))
        images.append(Image.open(io.BytesIO(png_data)))

    for _ in range(4):
        images.append(images[-1])

    images[0].save(
        out_path,
        save_all=True,
        append_images=images[1:],
        duration=int(duration * 1000),
        loop=0,
    )
    print(f"Saved gameplay GIF to {out_path}")
