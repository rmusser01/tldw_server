#!/usr/bin/env python3
"""Run the packaged Watchlists audio smoke helper from a source checkout."""

import sys
from pathlib import Path

# Direct script execution only adds Helper_Scripts/watchlists to the import path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tldw_Server_API.cli.commands.watchlists_audio_smoke import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
