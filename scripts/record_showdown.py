"""Headless 12-second loopable showdown GIF from saved final checkpoints."""
import argparse
import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
from pathlib import Path

import pygame
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fly_wired.arcade.arena import ROOT, Arcade


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--frames", type=int, default=180)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--width", type=int, default=1200)
    ap.add_argument("--height", type=int, default=700)
    ap.add_argument("--colors", type=int, default=64)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--debug-frame", type=Path, default=None)
    args = ap.parse_args()

    game = Arcade(seed=args.seed, width=args.width, height=args.height, headless=True)
    images = []
    peak_drive = 0.0
    peak_in = 0.0
    peak_dn = 0.0
    best_frame_rgb = None
    best_score = -1.0

    for i in range(args.frames):
        game.step()
        if all(game.done) or i == max(1, args.frames - 1):
            pass
        rgb = pygame.surfarray.array3d(game.draw()).transpose(1, 0, 2)
        if game.brain_drive_hist:
            drive = game.brain_drive_hist[-1]
            in_act = game.brain_in_hist[-1]
            dn_act = game.brain_dn_hist[-1]
            peak_drive = max(peak_drive, drive)
            peak_in = max(peak_in, in_act)
            peak_dn = max(peak_dn, dn_act)
            score = drive + (0.6 if 0 <= game.frame - game.last_jump[0] < 6 else 0.0)
            if score > best_score:
                best_score = score
                best_frame_rgb = rgb
        im = Image.fromarray(rgb).quantize(colors=args.colors, method=Image.Quantize.FASTOCTREE)
        images.append(im)

    path = args.output or (ROOT / "results" / "showdown.gif")
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=round(1000 / args.fps),
        loop=0,
        optimize=True,
        disposal=2,
    )
    if args.debug_frame and best_frame_rgb is not None:
        args.debug_frame.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(best_frame_rgb).save(args.debug_frame)

    print(
        f"{path} {path.stat().st_size} bytes ({args.frames / args.fps:.1f}s) "
        f"seed={args.seed} | peaks: drive={peak_drive:.3f} in_mean={peak_in:.4f} dn_max={peak_dn:.4f}"
    )
    pygame.quit()


if __name__ == "__main__":
    main()
