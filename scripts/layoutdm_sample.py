#!/usr/bin/env python3
"""
LayoutDM sidecar worker (stdin JSON → stdout JSON).

Reads the same compose payload the dump.vision bridge POSTs (model, area, elements,
seed, candidateCount, …). Optional keys added by the adapter:
  _dumpVisionSurrogateCandidates — bridge-generated candidates for warm-start / tests.

Modes (environment):
  LAYOUTDM_SMOKE=1
      Return candidates using the in-repo LayoutDM surrogate (reuses lace_bridge
      helpers). Use this to verify subprocess wiring without installing layout-dm.

  LAYOUTDM_FULL=1
      Reserved for real sampling: set LAYOUTDM_REPO to a layout-dm checkout and
      install its Poetry env. Not implemented yet — exits with code 3.

  (neither set)
      Exit 2 with a short usage message on stderr.

Examples:
  LAYOUTDM_SMOKE=1 python3 scripts/layoutdm_sample.py < payload.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _smoke(payload: dict) -> dict:
    root = _project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from lace_bridge import generate_layoutdm_surrogate_candidates  # noqa: PLC0415

    candidates = generate_layoutdm_surrogate_candidates(payload)
    return {
        "engine": "layoutdm-worker-smoke",
        "candidates": candidates,
        "diagnostics": {"mode": "LAYOUTDM_SMOKE", "candidate_count": len(candidates)},
    }


def _full_placeholder(_payload: dict) -> dict:
    repo = Path(os.environ.get("LAYOUTDM_REPO", _project_root() / ".layoutdm_upstream" / "layout-dm"))
    if not repo.is_dir():
        print(
            f"LAYOUTDM_FULL=1 but repo missing: {repo}",
            file=sys.stderr,
        )
        raise SystemExit(3)
    print(
        "LAYOUTDM_FULL=1 is wired but sampling is not implemented yet. "
        "Add a Hydra invocation or import the layout-dm sampler here, then return "
        '{"candidates":[...]} on stdout.',
        file=sys.stderr,
    )
    raise SystemExit(3)


def main() -> None:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError as error:
        print(f"Invalid JSON on stdin: {error}", file=sys.stderr)
        raise SystemExit(2) from error

    if os.environ.get("LAYOUTDM_SMOKE") == "1":
        result = _smoke(payload)
        json.dump(result, sys.stdout)
        return

    if os.environ.get("LAYOUTDM_FULL") == "1":
        _full_placeholder(payload)

    print(
        "layoutdm_sample.py: set LAYOUTDM_SMOKE=1 to echo surrogate candidates, "
        "or LAYOUTDM_FULL=1 once real LayoutDM inference is implemented.",
        file=sys.stderr,
    )
    raise SystemExit(2)


if __name__ == "__main__":
    main()
