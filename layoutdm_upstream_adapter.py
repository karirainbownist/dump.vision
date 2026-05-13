"""
Optional hook for CyberAgentAILab LayoutDM (CVPR 2023).

By default the bridge uses an in-process Rico-style surrogate. When this adapter
successfully runs ``scripts/layoutdm_sample.py`` (subprocess), the bridge returns
that worker's JSON instead.

Environment:
  LAYOUTDM_DISABLE_WORKER   If set to 1, skip subprocess (always fall back to surrogate).
  LAYOUTDM_WORKER           Override path to layoutdm_sample.py
  LAYOUTDM_WORKER_TIMEOUT   Seconds for worker (default 120)
  LAYOUTDM_SMOKE            If 1, worker returns surrogate candidates (for pipeline tests)
  LAYOUTDM_FULL             Reserved for real model (see scripts/layoutdm_sample.py)
  LAYOUTDM_WORKER_ALWAYS    If 1, invoke the worker even when SMOKE/FULL unset (exits 2 until configured)

See: https://github.com/CyberAgentAILab/layout-dm
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


class LayoutDmUpstreamAdapter:
    def __init__(self, project_root: Path):
        self.project_root = Path(project_root)
        self.repo = Path(os.environ.get("LAYOUTDM_REPO", self.project_root / ".layoutdm_upstream" / "layout-dm"))
        self.weights = Path(
            os.environ.get(
                "LAYOUTDM_WEIGHTS",
                str(self.repo / "download" / "pretrained_weights" / "layoutdm_rico"),
            )
        )
        default_script = self.project_root / "scripts" / "layoutdm_sample.py"
        self.worker_script = Path(os.environ.get("LAYOUTDM_WORKER", str(default_script)))
        self._last_worker_meta: dict[str, Any] = {}

    def diagnostics(self) -> dict[str, Any]:
        repo_ok = self.repo.is_dir() and (self.repo / "src").is_dir()
        weights_ok = self.weights.is_dir()
        script_ok = self.worker_script.is_file()
        base: dict[str, Any] = {
            "repo_path": str(self.repo),
            "repo_present": repo_ok,
            "weights_path": str(self.weights),
            "weights_present": weights_ok,
            "worker_script": str(self.worker_script),
            "worker_script_present": script_ok,
            "last_worker": dict(self._last_worker_meta),
            "note": "Set LAYOUTDM_SMOKE=1 (with the bridge) to run scripts/layoutdm_sample.py; "
            "set LAYOUTDM_FULL=1 once real LayoutDM inference is implemented there.",
        }
        return base

    def _invoke_worker(self, payload: dict[str, Any], surrogate_candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
        if os.environ.get("LAYOUTDM_DISABLE_WORKER") == "1":
            self._last_worker_meta = {"skipped": True, "reason": "LAYOUTDM_DISABLE_WORKER"}
            return None

        if not self.worker_script.is_file():
            self._last_worker_meta = {"error": "worker_script_missing", "path": str(self.worker_script)}
            return None

        body = dict(payload)
        if surrogate_candidates:
            body["_dumpVisionSurrogateCandidates"] = surrogate_candidates

        timeout = float(os.environ.get("LAYOUTDM_WORKER_TIMEOUT", "120"))
        try:
            completed = subprocess.run(
                [sys.executable, str(self.worker_script)],
                input=json.dumps(body).encode("utf-8"),
                capture_output=True,
                timeout=timeout,
                cwd=str(self.project_root),
                env=os.environ.copy(),
                check=False,
            )
        except subprocess.TimeoutExpired:
            self._last_worker_meta = {"error": "timeout", "timeout_sec": timeout}
            return None
        except OSError as error:
            self._last_worker_meta = {"error": "os_error", "detail": str(error)}
            return None

        stderr_text = (completed.stderr or b"").decode("utf-8", errors="replace").strip()
        self._last_worker_meta = {
            "returncode": completed.returncode,
            "stderr": stderr_text[-4000:] if stderr_text else "",
        }

        if completed.returncode != 0:
            return None

        try:
            parsed = json.loads((completed.stdout or b"").decode("utf-8"))
        except json.JSONDecodeError as error:
            self._last_worker_meta["stdout_error"] = str(error)
            return None

        candidates = parsed.get("candidates")
        if not isinstance(candidates, list) or len(candidates) == 0:
            self._last_worker_meta["error"] = "missing_or_empty_candidates"
            return None

        for item in candidates:
            if not isinstance(item, dict) or not isinstance(item.get("boxes"), list):
                self._last_worker_meta["error"] = "invalid_candidate_shape"
                return None

        engine = parsed.get("engine") or "layoutdm-worker"
        diagnostics = parsed.get("diagnostics") if isinstance(parsed.get("diagnostics"), dict) else {}
        merged_diag = {**self.diagnostics(), **diagnostics}
        return {
            "engine": engine,
            "diagnostics": merged_diag,
            "candidates": candidates,
        }

    def compose(
        self,
        payload: dict[str, Any],
        surrogate_candidates: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        self._last_worker_meta = {}
        if os.environ.get("LAYOUTDM_DISABLE_WORKER") == "1":
            self._last_worker_meta = {"skipped": True, "reason": "LAYOUTDM_DISABLE_WORKER"}
            return None
        run_worker = (
            os.environ.get("LAYOUTDM_SMOKE") == "1"
            or os.environ.get("LAYOUTDM_FULL") == "1"
            or os.environ.get("LAYOUTDM_WORKER_ALWAYS") == "1"
        )
        if not run_worker:
            self._last_worker_meta = {
                "skipped": True,
                "reason": "set LAYOUTDM_SMOKE=1 or LAYOUTDM_FULL=1 to invoke scripts/layoutdm_sample.py",
            }
            return None
        return self._invoke_worker(payload, surrogate_candidates)
