from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class UpstreamDatasetConfig:
    dataset: str
    num_classes: int
    dim_transformer: int
    nhead: int
    nlayer: int
    feature_dim: int = 2048
    ddim_steps: int = 100

    @property
    def seq_dim(self) -> int:
        return self.num_classes + 1 + 4

    @property
    def padding_class(self) -> int:
        return self.num_classes


DATASET_CONFIGS: dict[str, UpstreamDatasetConfig] = {
    "magazine": UpstreamDatasetConfig(
        dataset="magazine",
        num_classes=6,
        dim_transformer=512,
        nhead=16,
        nlayer=4,
    ),
    "publaynet": UpstreamDatasetConfig(
        dataset="publaynet",
        num_classes=5,
        dim_transformer=1024,
        nhead=16,
        nlayer=4,
    ),
    "rico25": UpstreamDatasetConfig(
        dataset="rico25",
        num_classes=25,
        dim_transformer=512,
        nhead=16,
        nlayer=4,
    ),
    "rico13": UpstreamDatasetConfig(
        dataset="rico13",
        num_classes=13,
        dim_transformer=512,
        nhead=16,
        nlayer=4,
    ),
    "crello": UpstreamDatasetConfig(
        dataset="crello",
        num_classes=5,
        dim_transformer=512,
        nhead=16,
        nlayer=4,
    ),
}

MAGAZINE_LABELS = {
    "text": 0,
    "image": 1,
    "headline": 2,
    "text-over-image": 3,
    "headline-over-image": 4,
    "background": 5,
}


def _module_exists(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def _choose_label_id(element: dict[str, Any], config: UpstreamDatasetConfig) -> int:
    role = element.get("role", "support")
    orientation = element.get("orientation", "square")
    face_count = int(element.get("faceCount", 0) or 0)

    if config.dataset == "publaynet":
        return 4  # figure

    if config.dataset.startswith("rico"):
        return 1  # image

    if config.dataset == "crello":
        return 1  # imageElement

    # magazine default
    if role == "hero":
        if face_count > 0 or orientation == "portrait":
            return MAGAZINE_LABELS["headline-over-image"]
        return MAGAZINE_LABELS["image"]

    if orientation == "portrait" and face_count > 0:
        return MAGAZINE_LABELS["text-over-image"]

    return MAGAZINE_LABELS["image"]


def _candidate_boxes_to_layout(
    torch_module: Any,
    payload: dict[str, Any],
    candidate: dict[str, Any],
    config: UpstreamDatasetConfig,
    device: str,
):
    area = payload.get("area", {})
    area_width = float(area.get("width", 1160))
    area_height = float(area.get("height", 920))
    elements = list(payload.get("elements", []))
    boxes_by_id = {box["id"]: box for box in candidate.get("boxes", [])}

    labels = torch_module.full((1, 25), config.padding_class, dtype=torch_module.long, device=device)
    bbox = torch_module.zeros((1, 25, 4), dtype=torch_module.float32, device=device)

    valid_count = min(len(elements), 25)
    for index, element in enumerate(elements[:valid_count]):
        source_box = boxes_by_id.get(element["id"]) or element.get("currentBox") or {
            "x": 120 + index * 24,
            "y": 120 + index * 18,
            "width": 240,
            "height": 200,
        }
        width = _clamp(float(source_box["width"]), 0.04 * area_width, 0.88 * area_width)
        height = _clamp(float(source_box["height"]), 0.04 * area_height, 0.88 * area_height)
        x = _clamp(float(source_box["x"]), 0.0, area_width - width)
        y = _clamp(float(source_box["y"]), 0.0, area_height - height)
        center_x = (x + width * 0.5) / max(1.0, area_width)
        center_y = (y + height * 0.5) / max(1.0, area_height)
        norm_width = width / max(1.0, area_width)
        norm_height = height / max(1.0, area_height)

        labels[0, index] = _choose_label_id(element, config)
        bbox[0, index] = torch_module.tensor(
            [center_x, center_y, norm_width, norm_height],
            dtype=torch_module.float32,
            device=device,
        )

    label_one_hot = torch_module.nn.functional.one_hot(
        labels, num_classes=config.num_classes + 1
    ).to(torch_module.float32)
    bbox_in = 2 * (bbox - 0.5)
    return torch_module.cat((label_one_hot, bbox_in), dim=2)


def _layout_to_candidate(
    bbox_tensor: Any,
    mask_row: Any,
    payload: dict[str, Any],
    source_candidate: dict[str, Any],
) -> dict[str, Any]:
    area = payload.get("area", {})
    area_width = float(area.get("width", 1160))
    area_height = float(area.get("height", 920))
    elements = list(payload.get("elements", []))
    bbox_list = bbox_tensor.detach().cpu().tolist()
    mask_list = mask_row.detach().cpu().tolist() if mask_row is not None else [True] * len(bbox_list)
    boxes_by_id = {box["id"]: box for box in source_candidate.get("boxes", [])}

    for index, element in enumerate(elements):
        if index >= len(bbox_list):
            break
        use_model = bool(mask_list[index])
        if use_model:
            center_x, center_y, width, height = bbox_list[index]
        else:
            fb = boxes_by_id.get(element["id"]) or element.get("currentBox")
            if not fb:
                continue
            fw = float(fb["width"])
            fh = float(fb["height"])
            fx = float(fb["x"])
            fy = float(fb["y"])
            center_x = (fx + fw * 0.5) / max(1.0, area_width)
            center_y = (fy + fh * 0.5) / max(1.0, area_height)
            width = fw / max(1.0, area_width)
            height = fh / max(1.0, area_height)
        width_px = _clamp(float(width) * area_width, 48.0, area_width * 0.9)
        height_px = _clamp(float(height) * area_height, 48.0, area_height * 0.9)
        x = _clamp(float(center_x) * area_width - width_px * 0.5, 0.0, area_width - width_px)
        y = _clamp(float(center_y) * area_height - height_px * 0.5, 0.0, area_height - height_px)
        boxes.append(
            {
                "id": element["id"],
                "x": round(x, 2),
                "y": round(y, 2),
                "width": round(width_px, 2),
                "height": round(height_px, 2),
            }
        )

    return {
        "score": source_candidate.get("score", 0),
        "boxes": boxes,
    }


class UpstreamLaceAdapter:
    def __init__(self, project_root: Path):
        self.project_root = Path(project_root)
        self.upstream_root = self.project_root / ".lace_upstream"
        self.dataset_name = os.environ.get("DUMP_LACE_DATASET", "magazine")
        self.config = DATASET_CONFIGS.get(self.dataset_name, DATASET_CONFIGS["magazine"])
        self.device = os.environ.get("DUMP_LACE_DEVICE", "cpu")
        self.available = False
        self.reason = "not_initialized"
        self.checkpoint_path: Path | None = None
        self._torch = None
        self._model = None
        self._diffusion_cls = None
        self._initialize()

    def _initialize(self) -> None:
        if not self.upstream_root.exists():
            self.reason = "upstream_repo_missing"
            return

        if not _module_exists("torch") or not _module_exists("einops") or not _module_exists("torchvision"):
            self.reason = "python_runtime_missing_torch_or_related_packages"
            return

        checkpoint_env = os.environ.get("DUMP_LACE_CHECKPOINT")
        checkpoint_candidates = [
            Path(checkpoint_env) if checkpoint_env else None,
            self.upstream_root / "model" / f"{self.dataset_name}_best.pt",
            self.upstream_root / "model" / "magazine_best.pt",
            self.upstream_root / "model" / "publaynet_best.pt",
            self.upstream_root / "model" / "rico25_best.pt",
        ]
        self.checkpoint_path = next(
            (candidate for candidate in checkpoint_candidates if candidate and candidate.exists()),
            None,
        )
        if not self.checkpoint_path:
            self.reason = "checkpoint_missing"
            return

        sys.path.insert(0, str(self.upstream_root))
        try:
            import torch
            from model_diffusion import Diffusion

            self._torch = torch
            self._diffusion_cls = Diffusion
            self.available = True
            self.reason = "ready"
        except Exception as error:  # pragma: no cover - runtime dependent
            self.reason = f"import_failed:{error}"
            self.available = False

    def diagnostics(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "reason": self.reason,
            "dataset": self.dataset_name,
            "checkpoint": str(self.checkpoint_path) if self.checkpoint_path else None,
            "device": self.device,
        }

    def _ensure_model(self):
        if not self.available:
            return None
        if self._model is not None:
            return self._model

        torch = self._torch
        config = self.config
        dim_transformer = int(os.environ.get("DUMP_LACE_DIM_TRANSFORMER", config.dim_transformer))
        nhead = int(os.environ.get("DUMP_LACE_NHEAD", config.nhead))
        nlayer = int(os.environ.get("DUMP_LACE_NLAYER", config.nlayer))
        feature_dim = int(os.environ.get("DUMP_LACE_FEATURE_DIM", config.feature_dim))
        ddim_steps = int(os.environ.get("DUMP_LACE_DDIM_STEPS", config.ddim_steps))

        model = self._diffusion_cls(
            num_timesteps=1000,
            nhead=nhead,
            dim_transformer=dim_transformer,
            feature_dim=feature_dim,
            seq_dim=config.seq_dim,
            num_layers=nlayer,
            device=self.device,
            ddim_num_steps=ddim_steps,
        )
        state_dict = torch.load(self.checkpoint_path, map_location="cpu")
        model.load_diffusion_net(state_dict)
        model.to(self.device)
        self._model = model
        return self._model

    def compose(
        self,
        payload: dict[str, Any],
        surrogate_candidates: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        model = self._ensure_model()
        if model is None:
            return None

        torch = self._torch
        refined_candidates = []
        source_candidates = surrogate_candidates[: max(1, min(3, len(surrogate_candidates)))]
        if not source_candidates:
            return None

        try:
            with torch.no_grad():
                for candidate in source_candidates:
                    layout = _candidate_boxes_to_layout(
                        torch,
                        payload,
                        candidate,
                        self.config,
                        self.device,
                    )
                    bbox_refined, _, mask_refined = model.refinement_reverse_ddim(layout)
                    refined_candidates.append(
                        _layout_to_candidate(
                            bbox_refined[0],
                            mask_refined[0],
                            payload,
                            candidate,
                        )
                    )

                    bbox_cwh, _, mask_cwh = model.conditional_reverse_ddim(
                        layout,
                        cond="cwh",
                        stochastic=True,
                    )
                    refined_candidates.append(
                        _layout_to_candidate(
                            bbox_cwh[0],
                            mask_cwh[0],
                            payload,
                            candidate,
                        )
                    )
        except Exception as error:  # pragma: no cover - runtime dependent
            self.reason = f"inference_failed:{error}"
            self.available = False
            return None

        return {
            "engine": "upstream-lace-adapter",
            "diagnostics": self.diagnostics(),
            "candidates": refined_candidates,
        }
