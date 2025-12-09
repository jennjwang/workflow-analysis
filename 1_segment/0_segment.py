"""
Segment a processed trajectory into raw nodes based on visual similarity.

- Measure state similarity with image MSE and split when the diff exceeds a threshold.
- Optionally re-merge short segments when an LLM deems adjacent software identical.
"""

from __future__ import annotations

import argparse
import base64
import copy
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageChops, ImageStat

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import call_openai  # type: ignore


# Constants
MAX_DIFF = 10_000.0
REMERGE_SIM_THRESHOLD = 0.7  # min probability (0-1) that two screens are same session

NEURAL_PROMPT = """Your task is to determine if the two computer screens are part of the same user action.
For each screen, identify the primary coding activity (IDE/editor, terminal command, browser-based coding tool, etc.).
Then compare the two screens.
- Return ONLY a number between 0 and 1.
- 1.0 means they are certainly the same coding subtasks/actions; 0.0 means certainly a different subtask/action."""

# ---------------------------------------------------------------------------
# Image helpers

def _resolve_image_path(path: str | None) -> Path | None:
    """Resolve an absolute path to an image file."""
    if not path:
        return None
    candidate = Path(path)
    return candidate if candidate.exists() else None


def _load_image(path: str | None) -> Image.Image | None:
    resolved = _resolve_image_path(path)
    if resolved is None:
        return None
    try:
        with Image.open(resolved) as img:
            return img.convert("RGB")
    except FileNotFoundError:
        return None
    except Exception as exc:  # pragma: no cover - best effort logging
        print(f"[ERROR] Unable to open {resolved}: {exc}")
        return None


def _compute_mse(img1: Image.Image, img2: Image.Image) -> float:
    diff = ImageChops.difference(img1, img2)
    stats = ImageStat.Stat(diff)
    return float(sum(value ** 2 for value in stats.rms) / len(stats.rms))


def mse(image_path1: str | None, image_path2: str | None) -> float:
    """Mean squared error between two screenshots."""
    if image_path1 is None or image_path2 is None:
        return MAX_DIFF
    img1 = _load_image(image_path1)
    img2 = _load_image(image_path2)
    if img1 is None or img2 is None or img1.size != img2.size:
        return MAX_DIFF
    return _compute_mse(img1, img2)


def neural(image1: str | None, image2: str | None) -> float:
    """
    LLM-based similarity: returns probability (0.0-1.0) that the two screens
    are the same session. Higher = more similar.
    """
    if image1 is None or image2 is None:
        return 0.0
    path1 = _resolve_image_path(image1)
    path2 = _resolve_image_path(image2)
    if path1 is None or path2 is None:
        return 0.0
    
    data1 = path1.read_bytes()
    data2 = path2.read_bytes()
    mime_map = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
    mime1 = mime_map.get(path1.suffix.lower(), "image/png")
    mime2 = mime_map.get(path2.suffix.lower(), "image/png")
    
    # Create data URLs inline
    encoded1 = base64.b64encode(data1).decode("ascii")
    encoded2 = base64.b64encode(data2).decode("ascii")
    content = [
        {"type": "image_url", "image_url": {"url": f"data:{mime1};base64,{encoded1}"}},
        {"type": "image_url", "image_url": {"url": f"data:{mime2};base64,{encoded2}"}},
    ]
    
    try:
        response = call_openai(prompt=NEURAL_PROMPT, content=content)
    except Exception as exc:  # pragma: no cover
        print(f"[ERROR] call_openai failed: {exc}")
        return 0.0

    # Parse first float in response and clamp to [0, 1]
    if isinstance(response, str):
        import re

        match = re.search(r"([0-9]*\\.?[0-9]+)", response)
        if match:
            val = float(match.group(1))
            return max(0.0, min(1.0, val))
    return 0.0


# ---------------------------------------------------------------------------
# Trajectory utilities

def state_path(node: dict[str, Any], reverse: bool = False) -> str | None:
    state = node.get("state") or {}
    first = state.get("after") if reverse else state.get("before")
    second = state.get("before") if reverse else state.get("after")
    return first or second


def clone_node(node: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(node)


def wrap_sequence(nodes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {"node_type": "sequence", "nodes": [clone_node(node) for node in nodes]}


def get_first_action(node: dict[str, Any]) -> dict[str, Any] | None:
    if node.get("node_type") == "action":
        return node
    for child in node.get("nodes", []):
        found = get_first_action(child)
        if found is not None:
            return found
    return None


def get_last_action(node: dict[str, Any]) -> dict[str, Any] | None:
    if node.get("node_type") == "action":
        return node
    for child in reversed(node.get("nodes", [])):
        found = get_last_action(child)
        if found is not None:
            return found
    return None


def node_length(node: dict[str, Any]) -> int:
    if node.get("node_type") == "action":
        return 1
    return sum(node_length(child) for child in node.get("nodes", []))


def annotate_state_diffs(nodes: list[dict[str, Any]], verbose: bool = False) -> list[float]:
    scores: list[float] = []
    if not nodes:
        return scores
    nodes[0].setdefault("state", {})["diff_score"] = 0.0
    prev = nodes[0]
    for idx in range(1, len(nodes)):
        curr = nodes[idx]
        curr_state = curr.setdefault("state", {})
        diff = mse(state_path(prev, reverse=True), state_path(curr, reverse=True))
        curr_state["diff_score"] = diff
        scores.append(diff)
        prev = curr
        if verbose:
            print(f"[STATE] step {idx}: {diff:.2f}")
    return scores


def annotate_transition_diffs(nodes: list[dict[str, Any]], verbose: bool = False) -> list[float]:
    transitions: list[float] = []
    if not nodes:
        return transitions
    nodes[0].setdefault("state", {})["transition_diff"] = 0.0
    prev_path = state_path(nodes[0], reverse=False)
    for idx in range(1, len(nodes)):
        curr = nodes[idx]
        curr_state = curr.setdefault("state", {})
        curr_path = state_path(curr, reverse=False)
        if prev_path and curr_path:
            diff = mse(prev_path, curr_path)
        else:
            diff = MAX_DIFF
        curr_state["transition_diff"] = diff
        transitions.append(diff)
        prev_path = curr_path
        if verbose:
            print(f"[TRANSITION] step {idx}: {diff:.2f}")
    return transitions


def get_metric_value(node: dict[str, Any]) -> float:
    """Get the combined metric value (max of transition_diff and diff_score)."""
    state = node.get("state") or {}
    transition_val = state.get("transition_diff")
    state_val = state.get("diff_score")
    transition_val = float(transition_val) if isinstance(transition_val, (int, float)) else MAX_DIFF
    state_val = float(state_val) if isinstance(state_val, (int, float)) else MAX_DIFF
    return max(transition_val, state_val)


def derive_change_threshold(scores: list[float], min_tail: int = 5) -> float | None:
    if not scores:
        return None
    arr = np.sort(np.array(scores, dtype=np.float64))
    if arr.size < 2:
        return None
    diffs = np.diff(arr)
    start = min_tail
    end = arr.size - min_tail
    if end <= start:
        pivot = int(np.argmax(diffs))
    else:
        window = diffs[start - 1 : end]
        pivot = (start - 1) + int(np.argmax(window))
    pivot = min(max(pivot, 0), diffs.size - 1)
    return float(arr[pivot + 1])


def segment_per_step(
    nodes: list[dict[str, Any]],
    threshold: float,
    verbose: bool = False,
) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []
    for node in nodes:
        diff = get_metric_value(node)
        if current and diff > threshold:
            segments.append(wrap_sequence(current))
            current = []
        current.append(clone_node(node))
    if current:
        segments.append(wrap_sequence(current))
    if verbose:
        lengths = [node_length(seg) for seg in segments]
        print(f"[SEGMENTS] {len(segments)} segments via point split: {lengths}")
    return segments


def merge_nodes(nodes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    merged: list[dict[str, Any]] = []
    for node in nodes:
        if node.get("node_type") == "action":
            merged.append(clone_node(node))
        else:
            merged.extend(clone_node(child) for child in node.get("nodes", []))
    return wrap_sequence(merged)


def get_state_similarity_neural(
    curr_node: dict[str, Any],
    prev_node: dict[str, Any],
) -> float:
    """Get neural similarity between two nodes (0.0 = same, 1.0 = different)."""
    curr_action = get_first_action(curr_node)
    prev_action = get_last_action(prev_node)
    curr_path = state_path(curr_action or {}, reverse=True)
    prev_path = state_path(prev_action or {}, reverse=True)
    return neural(prev_path, curr_path)


def remerge_segments(
    segments: list[dict[str, Any]],
    sim_threshold: float,
    verbose: bool = False,
) -> tuple[list[dict[str, Any]], bool]:
    if len(segments) <= 1:
        return segments, False
    merged: list[dict[str, Any]] = []
    idx = 0
    changed = False
    while idx < len(segments) - 1:
        curr = segments[idx]
        nxt = segments[idx + 1]
        prob_same = get_state_similarity_neural(nxt, curr)
        if prob_same >= sim_threshold:
            merged.append(merge_nodes([curr, nxt]))
            idx += 2
            changed = True
            if verbose:
                print(f"[REMERGE] merged segments {idx-1} and {idx} (p_same={prob_same:.2f})")
            continue
        merged.append(curr)
        idx += 1
    if idx == len(segments) - 1:
        merged.append(segments[idx])
    return merged, changed


def remerge_segments_iterative(
    segments: list[dict[str, Any]],
    sim_threshold: float,
    verbose: bool = False,
) -> list[dict[str, Any]]:
    while True:
        segments, changed = remerge_segments(segments, sim_threshold, verbose)
        if not changed:
            return segments


# ---------------------------------------------------------------------------
# IO helpers

def load_trajectory(path: Path) -> dict[str, Any]:
    with path.open() as fh:
        data = json.load(fh)
    if data.get("node_type") != "sequence":
        raise ValueError("Trajectory root must be a sequence node.")
    return data


def save_segments(
    segments: list[dict[str, Any]],
    *,
    output_file: Path | None,
    output_dir: Path | None,
) -> None:
    if output_file is None and output_dir is None:
        return
    if output_file is not None:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with output_file.open("w") as fh:
            json.dump(segments, fh, indent=2)
            fh.write("\n")
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        for idx, segment in enumerate(segments):
            with (output_dir / f"{idx}.json").open("w") as fh:
                json.dump(segment, fh, indent=2)
                fh.write("\n")


# ---------------------------------------------------------------------------
# Runner

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Segment a processed trajectory into raw nodes.")
    parser.add_argument("--trajectory", type=Path, required=True, help="Path to processed_trajectory.json.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=1_000.0,
        help="MSE threshold for splitting segments.",
    )
    parser.add_argument(
        "--auto-percentile",
        type=float,
        default=None,
        help="If set, derive the threshold from this percentile of the chosen metric.",
    )
    parser.add_argument(
        "--auto-change",
        action="store_true",
        help="Derive the threshold from the largest jump in the metric distribution.",
    )
    parser.add_argument(
        "--do-remerge",
        action="store_true",
        help="Enable LLM-based re-merging of adjacent segments.",
    )
    parser.add_argument(
        "--remerge-sim-threshold",
        type=float,
        default=REMERGE_SIM_THRESHOLD,
        help="Minimum probability (0-1) that adjacent segments are same session to merge.",
    )
    parser.add_argument("--verbose", action="store_true", help="Print debug information.")
    return parser


def run_segmentation(args: argparse.Namespace) -> list[dict[str, Any]]:
    trajectory_path = args.trajectory.expanduser().resolve()
    root = load_trajectory(trajectory_path)
    nodes = root.get("nodes", [])
    if not nodes:
        print("Trajectory has no nodes.")
        return []

    # Annotate nodes with diff scores
    state_scores = annotate_state_diffs(nodes, args.verbose)
    transition_scores = annotate_transition_diffs(nodes, args.verbose)

    # Determine threshold using combined metric (max of transition and state diffs)
    max_len = max(len(transition_scores), len(state_scores))
    used_scores = [
        max(
            transition_scores[i] if i < len(transition_scores) else 0,
            state_scores[i] if i < len(state_scores) else 0,
        )
        for i in range(max_len)
    ]
    threshold = args.threshold
    threshold_source = None
    
    if args.auto_percentile is not None and used_scores:
        threshold = float(np.percentile(np.array(used_scores, dtype=np.float64), args.auto_percentile))
        threshold_source = f"p{args.auto_percentile}"
    elif args.auto_change and used_scores:
        derived = derive_change_threshold(used_scores)
        if derived is not None:
            threshold = derived
            threshold_source = "change-jump"
    
    if threshold_source and args.verbose:
        print(f"[AUTO] threshold set to {threshold:.2f} via {threshold_source}")

    # Segment the trajectory (MSE-based)
    segments = segment_per_step(nodes, threshold, args.verbose)

    # Save MSE segments
    output_file_mse = trajectory_path.with_name(f"{trajectory_path.stem}_segments_mse.json")
    output_dir_mse = trajectory_path.with_name(f"{trajectory_path.stem}_segments_mse")
    save_segments(
        segments,
        output_file=output_file_mse.expanduser().resolve(),
        output_dir=output_dir_mse.expanduser().resolve(),
    )

    # Optionally re-merge short segments using LLM
    if args.do_remerge:
        segments = remerge_segments_iterative(
            segments,
            args.remerge_sim_threshold,
            args.verbose,
        )

    # Default outputs after neural remerge (or same as MSE if remerge disabled)
    output_file = trajectory_path.with_name(f"{trajectory_path.stem}_segments.json")
    output_dir = trajectory_path.with_name(f"{trajectory_path.stem}_segments")
    save_segments(
        segments,
        output_file=output_file.expanduser().resolve(),
        output_dir=output_dir.expanduser().resolve(),
    )

    if used_scores:
        high = sum(score > threshold for score in used_scores)
        print(
            f"[STATS] Combined metric | {len(used_scores)} diffs; "
            f"{high} above threshold {threshold:.2f}"
        )
    return segments


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run_segmentation(args)


if __name__ == "__main__":
    main()
