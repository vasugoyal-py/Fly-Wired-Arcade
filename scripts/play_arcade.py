"""Launch the synchronized trained-policy Pygame showdown."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fly_wired.arcade.arena import main

if __name__=='__main__': main()
