#!/usr/bin/env python3
"""
Local bridge for dump.vision's optional LACE and LayoutDM composer modes.

This bridge exposes a tiny HTTP endpoint that matches the frontend contract in
`src/laceBridgeClient.ts` (`model: "lace"` or `model: "layoutdm"`).

Important:
- **LACE**: upstream PyTorch code in `.lace_upstream/` with checkpoints; otherwise a
  deterministic surrogate composer runs.
- **LayoutDM** (CVPR 2023): UI-layout diffusion on Rico / PubLayNet; this repo ships a
  Rico-style surrogate and a stub `layoutdm_upstream_adapter` until a full tensor
  path is implemented.

Run:
  python3 lace_bridge.py

The server listens on:
  http://127.0.0.1:5057/compose
"""

from __future__ import annotations

import json
import random
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from lace_upstream_adapter import UpstreamLaceAdapter
from layoutdm_upstream_adapter import LayoutDmUpstreamAdapter


HOST = "127.0.0.1"
PORT = 5057
PROJECT_ROOT = Path(__file__).resolve().parent
UPSTREAM_LACE_ADAPTER = UpstreamLaceAdapter(PROJECT_ROOT)
UPSTREAM_LAYOUTDM_ADAPTER = LayoutDmUpstreamAdapter(PROJECT_ROOT)


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def round_box(box: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "x": round(float(box["x"]), 2),
        "y": round(float(box["y"]), 2),
        "width": round(float(box["width"]), 2),
        "height": round(float(box["height"]), 2),
    }
    element_id = box.get("id")
    if element_id is not None:
        out["id"] = element_id
    return out


def overlap_area(first: dict[str, float], second: dict[str, float]) -> float:
    overlap_width = max(
        0.0,
        min(first["x"] + first["width"], second["x"] + second["width"])
        - max(first["x"], second["x"]),
    )
    overlap_height = max(
        0.0,
        min(first["y"] + first["height"], second["y"] + second["height"])
        - max(first["y"], second["y"]),
    )
    return overlap_width * overlap_height


def choose_templates(area_width: float, area_height: float) -> list[dict[str, float]]:
    return [
        {"x": area_width * 0.48, "y": area_height * 0.12},
        {"x": area_width * 0.18, "y": area_height * 0.2},
        {"x": area_width * 0.34, "y": area_height * 0.08},
        {"x": area_width * 0.56, "y": area_height * 0.22},
    ]


def hero_size(element: dict[str, Any], area_width: float) -> tuple[float, float]:
    orientation = element.get("orientation", "square")
    aspect_ratio = max(0.4, float(element.get("aspectRatio", 1)))
    if orientation == "portrait":
        width = area_width * 0.34
    elif orientation == "landscape":
        width = area_width * 0.5
    else:
        width = area_width * 0.42
    return width, width / aspect_ratio


def support_size(element: dict[str, Any], area_width: float, rng: random.Random) -> tuple[float, float]:
    orientation = element.get("orientation", "square")
    aspect_ratio = max(0.4, float(element.get("aspectRatio", 1)))
    if orientation == "portrait":
        width = area_width * rng.uniform(0.17, 0.24)
    elif orientation == "landscape":
        width = area_width * rng.uniform(0.24, 0.34)
    else:
        width = area_width * rng.uniform(0.2, 0.28)
    return width, width / aspect_ratio


def build_support_slots(
    hero_box: dict[str, float], area_width: float, area_height: float
) -> list[tuple[float, float]]:
    left_lane = max(16.0, hero_box["x"] - 260.0)
    far_left_lane = max(16.0, hero_box["x"] - 410.0)
    right_lane = min(area_width - 180.0, hero_box["x"] + hero_box["width"] + 34.0)
    far_right_lane = min(area_width - 180.0, hero_box["x"] + hero_box["width"] + 190.0)
    top_row = max(16.0, hero_box["y"] - 180.0)
    top_row_far = max(16.0, hero_box["y"] - 76.0)
    bottom_row = min(area_height - 160.0, hero_box["y"] + hero_box["height"] + 28.0)
    bottom_row_far = min(area_height - 160.0, hero_box["y"] + hero_box["height"] + 170.0)
    mid_y = hero_box["y"] + hero_box["height"] * 0.38
    hero_mid_x = hero_box["x"] + hero_box["width"] * 0.5

    slots = [
        (left_lane, hero_box["y"] + 22.0),
        (left_lane, hero_box["y"] + hero_box["height"] - 160.0),
        (far_left_lane, mid_y - 90.0),
        (far_left_lane, bottom_row - 24.0),
        (right_lane, hero_box["y"] - 14.0),
        (right_lane, hero_box["y"] + hero_box["height"] - 134.0),
        (far_right_lane, mid_y - 82.0),
        (far_right_lane, bottom_row_far - 12.0),
        (hero_mid_x - 210.0, top_row),
        (hero_mid_x + 36.0, top_row_far),
        (hero_mid_x - 150.0, bottom_row),
        (hero_mid_x + 70.0, bottom_row_far),
    ]

    return [
        (
            clamp(x, 16.0, area_width - 160.0),
            clamp(y, 16.0, area_height - 140.0),
        )
        for x, y in slots
    ]


def fit_box_avoiding_overlap(
    desired_box: dict[str, float],
    existing_boxes: list[dict[str, float]],
    area_width: float,
    area_height: float,
) -> dict[str, float]:
    best_box = {
        **desired_box,
        "x": clamp(desired_box["x"], 16.0, area_width - desired_box["width"] - 16.0),
        "y": clamp(desired_box["y"], 16.0, area_height - desired_box["height"] - 16.0),
    }
    best_penalty = sum(overlap_area(best_box, existing) for existing in existing_boxes)
    if best_penalty <= 1.0:
        return best_box

    search_offsets = [
        (0.0, 0.0),
        (-180.0, 0.0),
        (180.0, 0.0),
        (0.0, -120.0),
        (0.0, 120.0),
        (-120.0, -80.0),
        (120.0, -80.0),
        (-120.0, 80.0),
        (120.0, 80.0),
        (-260.0, 0.0),
        (260.0, 0.0),
        (0.0, -200.0),
        (0.0, 200.0),
    ]

    for offset_x, offset_y in search_offsets:
        candidate = {
            **desired_box,
            "x": clamp(desired_box["x"] + offset_x, 16.0, area_width - desired_box["width"] - 16.0),
            "y": clamp(desired_box["y"] + offset_y, 16.0, area_height - desired_box["height"] - 16.0),
        }
        penalty = sum(overlap_area(candidate, existing) for existing in existing_boxes)
        if penalty < best_penalty:
            best_box = candidate
            best_penalty = penalty
        if penalty <= 1.0:
            break

    return best_box


def score_candidate(boxes: list[dict[str, float]], area_width: float, area_height: float) -> float:
    if not boxes:
        return 0.0

    overlap = 0.0
    for index, first in enumerate(boxes):
        for second in boxes[index + 1 :]:
            overlap += overlap_area(first, second)

    min_x = min(box["x"] for box in boxes)
    min_y = min(box["y"] for box in boxes)
    max_x = max(box["x"] + box["width"] for box in boxes)
    max_y = max(box["y"] + box["height"] for box in boxes)
    coverage = ((max_x - min_x) * (max_y - min_y)) / max(1.0, area_width * area_height)
    edge_usage = sum(
        1.0
        for box in boxes
        if box["x"] <= 32.0
        or box["y"] <= 32.0
        or box["x"] + box["width"] >= area_width - 32.0
        or box["y"] + box["height"] >= area_height - 32.0
    )
    return (
        120.0
        - abs(coverage - 0.6) * 140.0
        - overlap / max(1.0, area_width * area_height) * 1300.0
        + edge_usage * 8.0
    )


def generate_surrogate_candidates(payload: dict[str, Any]) -> list[dict[str, Any]]:
    area = payload.get("area", {})
    area_width = float(area.get("width", 1160))
    area_height = float(area.get("height", 920))
    seed = int(payload.get("seed", 0))
    candidate_count = max(1, min(12, int(payload.get("candidateCount", 6))))
    elements = list(payload.get("elements", []))
    if not elements:
        return []

    hero = next((element for element in elements if element.get("role") == "hero"), elements[0])
    supports = [element for element in elements if element.get("id") != hero.get("id")]
    templates = choose_templates(area_width, area_height)
    candidates: list[dict[str, Any]] = []

    for candidate_index in range(candidate_count):
        rng = random.Random(seed * 1009 + candidate_index * 7919 + len(elements) * 17)
        anchor = templates[candidate_index % len(templates)]
        hero_width, hero_height = hero_size(hero, area_width)
        hero_box = {
            "id": hero["id"],
            "x": clamp(anchor["x"] + rng.uniform(-32, 32), 20, area_width - hero_width - 20),
            "y": clamp(anchor["y"] + rng.uniform(-28, 28), 20, area_height - hero_height - 20),
            "width": hero_width,
            "height": hero_height,
        }

        slots = build_support_slots(hero_box, area_width, area_height)
        rng.shuffle(slots)
        boxes = [round_box(hero_box)]

        for support_index, element in enumerate(supports):
            width, height = support_size(element, area_width, rng)
            base_x, base_y = slots[support_index % len(slots)]
            box = fit_box_avoiding_overlap(
                {
                "id": element["id"],
                "x": clamp(base_x + rng.uniform(-34, 34), 16, area_width - width - 16),
                "y": clamp(base_y + rng.uniform(-24, 24), 16, area_height - height - 16),
                "width": width,
                "height": height,
                },
                boxes,
                area_width,
                area_height,
            )
            box["id"] = element["id"]
            boxes.append(round_box(box))

        candidates.append(
            {
                "score": round(score_candidate(boxes, area_width, area_height), 3),
                "boxes": boxes,
            }
        )

    return candidates


def choose_layoutdm_hero_anchors(area_width: float, area_height: float) -> list[dict[str, float]]:
    """Mobile / Rico–style anchors: hero biased to vertical flow regions."""
    return [
        {"x": area_width * 0.06, "y": area_height * 0.14},
        {"x": area_width * 0.42, "y": area_height * 0.10},
        {"x": area_width * 0.22, "y": area_height * 0.28},
        {"x": area_width * 0.34, "y": area_height * 0.18},
    ]


def build_layoutdm_support_slots(
    hero_box: dict[str, float], area_width: float, area_height: float
) -> list[tuple[float, float]]:
    """Header / footer rails and side columns (non-overlapping preference vs LACE)."""
    m = 18.0
    hx, hy = hero_box["x"], hero_box["y"]
    hw, hh = hero_box["width"], hero_box["height"]
    mid_x = hx + hw * 0.5
    bottom_y = min(area_height - 120.0, hy + hh + 22.0)
    top_y = max(m, hy - 118.0)

    slots = [
        (m, m),
        (min(area_width * 0.72, area_width - 220.0), m),
        (max(m, hx - 248.0), hy + 36.0),
        (max(m, hx - 248.0), hy + hh * 0.55),
        (min(area_width - 200.0, hx + hw + 26.0), hy + 20.0),
        (min(area_width - 200.0, hx + hw + 26.0), hy + hh * 0.48),
        (mid_x - 200.0, top_y),
        (mid_x + 40.0, top_y),
        (mid_x - 180.0, bottom_y),
        (mid_x + 60.0, bottom_y),
        (m, area_height * 0.42),
        (area_width - 210.0, area_height * 0.38),
    ]
    return [
        (clamp(x, m, area_width - 140.0), clamp(y, m, area_height - 120.0)) for x, y in slots
    ]


def generate_layoutdm_surrogate_candidates(payload: dict[str, Any]) -> list[dict[str, Any]]:
    area = payload.get("area", {})
    area_width = float(area.get("width", 1160))
    area_height = float(area.get("height", 920))
    seed = int(payload.get("seed", 0))
    candidate_count = max(1, min(12, int(payload.get("candidateCount", 6))))
    elements = list(payload.get("elements", []))
    if not elements:
        return []

    hero = next((element for element in elements if element.get("role") == "hero"), elements[0])
    supports = [element for element in elements if element.get("id") != hero.get("id")]
    anchors = choose_layoutdm_hero_anchors(area_width, area_height)
    candidates: list[dict[str, Any]] = []

    for candidate_index in range(candidate_count):
        rng = random.Random(seed * 3001 + candidate_index * 9007 + len(elements) * 41)
        anchor = anchors[candidate_index % len(anchors)]
        hero_width, hero_height = hero_size(hero, area_width * 0.92)
        hero_box = {
            "id": hero["id"],
            "x": clamp(anchor["x"] + rng.uniform(-18, 18), 20, area_width - hero_width - 20),
            "y": clamp(anchor["y"] + rng.uniform(-16, 16), 20, area_height - hero_height - 20),
            "width": hero_width,
            "height": hero_height,
        }

        slots = build_layoutdm_support_slots(hero_box, area_width, area_height)
        rng.shuffle(slots)
        boxes = [round_box(hero_box)]

        for support_index, element in enumerate(supports):
            width, height = support_size(element, area_width, rng)
            base_x, base_y = slots[support_index % len(slots)]
            box = fit_box_avoiding_overlap(
                {
                    "id": element["id"],
                    "x": clamp(base_x + rng.uniform(-22, 22), 16, area_width - width - 16),
                    "y": clamp(base_y + rng.uniform(-18, 18), 16, area_height - height - 16),
                    "width": width,
                    "height": height,
                },
                boxes,
                area_width,
                area_height,
            )
            box["id"] = element["id"]
            boxes.append(round_box(box))

        candidates.append(
            {
                "score": round(score_candidate(boxes, area_width, area_height), 3),
                "boxes": boxes,
            }
        )

    return candidates


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/compose":
            self._send_json(404, {"error": "Not found"})
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)

        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json(400, {"error": "Invalid JSON"})
            return

        model = str(payload.get("model", "lace")).lower()
        if model == "layoutdm":
            surrogate_candidates = generate_layoutdm_surrogate_candidates(payload)
            upstream_response = UPSTREAM_LAYOUTDM_ADAPTER.compose(payload, surrogate_candidates)
            if upstream_response:
                self._send_json(200, upstream_response)
                return
            self._send_json(
                200,
                {
                    "engine": "layoutdm-surrogate-bridge",
                    "diagnostics": {
                        "note": "LayoutDM upstream sampler is not wired; using Rico-style surrogate tiles.",
                        "upstream": UPSTREAM_LAYOUTDM_ADAPTER.diagnostics(),
                    },
                    "candidates": surrogate_candidates,
                },
            )
            return

        if model != "lace":
            self._send_json(400, {"error": f"Unknown model: {model}"})
            return

        surrogate_candidates = generate_surrogate_candidates(payload)
        upstream_response = UPSTREAM_LACE_ADAPTER.compose(payload, surrogate_candidates)
        if upstream_response:
            self._send_json(200, upstream_response)
            return

        self._send_json(
            200,
            {
                "engine": "surrogate-constraint-bridge",
                "diagnostics": {
                    "note": "Using the built-in surrogate composer because upstream LACE runtime is unavailable.",
                    "upstream": UPSTREAM_LACE_ADAPTER.diagnostics(),
                },
                "candidates": surrogate_candidates,
            },
        )


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"LACE / LayoutDM bridge listening on http://{HOST}:{PORT}/compose")
    server.serve_forever()


if __name__ == "__main__":
    main()
