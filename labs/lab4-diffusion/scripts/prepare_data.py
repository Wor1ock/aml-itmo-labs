from __future__ import annotations

import sys

from mel_diffusion.cli import main

if __name__ == "__main__":
    main(["prepare", *sys.argv[1:]])
