"""Headless 12-second loopable showdown GIF from saved final checkpoints."""
import argparse
import os
import sys

os.environ.setdefault('SDL_VIDEODRIVER','dummy')
from pathlib import Path

import pygame
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from fly_wired.arcade.arena import ROOT, Arcade


def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--seed',type=int,default=11); ap.add_argument('--frames',type=int,default=180); ap.add_argument('--fps',type=int,default=15); ap.add_argument('--output',type=Path,default=None); args=ap.parse_args()
 game=Arcade(seed=args.seed,width=1200,height=700,headless=True); images=[]
 for i in range(args.frames):
  game.step()
  if all(game.done) or i==149:game.reset()
  rgb=pygame.surfarray.array3d(game.draw()).transpose(1,0,2); im=Image.fromarray(rgb).quantize(colors=128,method=Image.Quantize.FASTOCTREE); images.append(im)
 path=args.output or ROOT/'results'/'showdown.gif'; path.parent.mkdir(parents=True,exist_ok=True); images[0].save(path,save_all=True,append_images=images[1:],duration=round(1000/args.fps),loop=0,optimize=True,disposal=2)
 print(f'{path} {path.stat().st_size} bytes ({args.frames/args.fps:.1f}s) seed={args.seed}')
 pygame.quit()
if __name__=='__main__':main()
