"""Combine two sources into a single processed trajectory, dedupe, and sort.

Supports TWO modes:
1) Trajectory mode: two processed_trajectory.json files.
2) Screenshot mode: two screenshot folders (filenames must be timestamped like
   1760054790.80566_click_left(100,200)_before.jpg). We will build a minimal
   processed_trajectory.json from the filenames.

Examples:
    # Trajectory mode (default)
    python 0_combine.py --traj-a .../processed_trajectory.json \
                        --traj-b .../processed_trajectory.json \
                        --output combined.json

    # Screenshot mode
    python 0_combine.py --shots-a .../screenshots \
                        --shots-b .../screenshots \
                        --output combined.json

If --output is not provided, the combined file is written next to the first
input as `processed_trajectory_combined.json`.
"""

from __future__ import annotations

import argparse
import os
import sys
import importlib.util
from pathlib import Path
from typing import Any, Dict, List, Tuple
from collections import Counter

# Ensure project root is importable for utils
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import load_json, save_json  # type: ignore

# Reuse hotkey combining logic from 0_preprocessing/1_get_trajectory.py
_gt_path = ROOT / "0_preprocessing" / "1_get_trajectory.py"
_gt_spec = importlib.util.spec_from_file_location("get_trajectory", _gt_path)
_gt_module = importlib.util.module_from_spec(_gt_spec)
assert _gt_spec.loader is not None
_gt_spec.loader.exec_module(_gt_module)
combine_modifier_key_combos = _gt_module.combine_modifier_key_combos
gt_is_scroll_action = _gt_module.is_scroll_action
merge_screenshot_actions = _gt_module.merge_screenshot_actions
merge_double_clicks = _gt_module.merge_double_clicks
ActionNode = _gt_module.ActionNode
measure_time_from_states = _gt_module.measure_time_from_states


def _time_key(n: Dict[str, Any]) -> float:
    """Sort key based on time.before with inf fallback."""
    t = n.get("time", {}) or {}
    val = t.get("before")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("inf")


def _load_nodes(path: Path) -> Dict[str, Any]:
    """Load a processed trajectory file and return its full dict."""
    data = load_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object, got {type(data)}")
    if "nodes" not in data or not isinstance(data["nodes"], list):
        raise ValueError(f"{path} does not look like a processed trajectory (missing 'nodes').")
    return data


def _node_dedupe_key(node: Dict[str, Any]) -> Tuple[Any, Any, Any, Any]:
    """Return a key used to identify duplicate nodes across files.

    We primarily key by:
      - screenshot path (state.before / state.after)
      - action string
      - time.before
      - time.after
    """
    state = node.get("state", {}) or {}
    time = node.get("time", {}) or {}
    return (
        node.get("action"),
        state.get("before"),
        time.get("before"),
        time.get("after"),
    )


def combine_trajectories(path_a: Path, path_b: Path) -> Dict[str, Any]:
    """Combine two processed_trajectory.json files (trajectory mode)."""
    data_a = _load_nodes(path_a)
    data_b = _load_nodes(path_b)

    nodes_a: List[Dict[str, Any]] = list(data_a.get("nodes", []))
    nodes_b: List[Dict[str, Any]] = list(data_b.get("nodes", []))

    combined: List[Dict[str, Any]] = []
    seen: set[Tuple[Any, Any, Any, Any]] = set()

    for node in nodes_a + nodes_b:
        key = _node_dedupe_key(node)
        if key in seen:
            continue
        seen.add(key)
        combined.append(node)

    combined.sort(key=_time_key)

    out: Dict[str, Any] = dict(data_a)
    out["nodes"] = combined
    return out


def parse_screenshot_filename(filename: str) -> dict | None:
    """Parse screenshot filename of the form '<timestamp>_action_suffix.jpg'."""
    base = os.path.basename(filename)
    if not base.endswith(".jpg"):
        return None

    parts = base.split("_", 1)
    if len(parts) < 2:
        return None

    ts_str = parts[0]
    try:
        ts_val = float(ts_str)
    except (TypeError, ValueError):
        return None

    remainder = parts[1][:-4]  # drop .jpg
    suffix_parts = remainder.rsplit("_", 1)
    if len(suffix_parts) == 2:
        action = suffix_parts[0]
        suffix = suffix_parts[1]
    else:
        action = remainder
        suffix = ""

    return {
        "timestamp": ts_val,
        "timestamp_str": ts_str,
        "action": action,
        "suffix": suffix,
        "filename": filename,
    }


def build_nodes_from_screenshots(dir_a: Path, dir_b: Path) -> Dict[str, Any]:
    """Combine two screenshot folders into a minimal processed trajectory."""
    all_entries: List[Dict[str, Any]] = []
    per_dir_counts: Counter[str] = Counter()

    for directory in (dir_a, dir_b):
        if not directory.is_dir():
            raise FileNotFoundError(f"Screenshot dir not found: {directory}")
        for fname in os.listdir(directory):
            parsed = parse_screenshot_filename(fname)
            if not parsed:
                continue
            parsed["path"] = str(directory / fname)
            all_entries.append(parsed)
            per_dir_counts[str(directory)] += 1

    print("\n[STATS] Screenshot files parsed:")
    for d, c in per_dir_counts.items():
        print(f"  {d}: {c}")
    print(f"  Total parsed entries: {len(all_entries)}")

    # Deduplicate exact screenshots across both folders using timestamp/action/suffix
    deduped_entries: List[Dict[str, Any]] = []
    seen: set[Tuple[str, str, str]] = set()
    for entry in all_entries:
        key = (entry.get("timestamp_str", ""), entry.get("action", ""), entry.get("suffix", ""))
        if key in seen:
            continue
        seen.add(key)
        deduped_entries.append(entry)

    deduped_entries.sort(key=lambda x: x["timestamp"])
    print(f"[STATS] Unique screenshots after dedupe: {len(deduped_entries)}")

    # Group by action instance (timestamp + action) to find before/after pairs
    action_groups: Dict[str, List[Dict[str, Any]]] = {}
    for ss in deduped_entries:
        key = f"{ss['timestamp_str']}_{ss['action']}"
        action_groups.setdefault(key, []).append(ss)

    screenshot_actions: List[Dict[str, Any]] = []
    processed_keys: set[str] = set()

    for ss in deduped_entries:
        key = f"{ss['timestamp_str']}_{ss['action']}"
        if key in processed_keys:
            continue
        processed_keys.add(key)
        group = action_groups[key]

        before_path = None
        after_path = None
        min_ts = min(s["timestamp"] for s in group)
        max_ts = max(s["timestamp"] for s in group)

        for s in group:
            if s["suffix"] in ("before", "first"):
                before_path = s["path"]
            elif s["suffix"] in ("after", "final"):
                after_path = s["path"]

        if before_path is None and after_path is not None:
            before_path = after_path
        elif after_path is None and before_path is not None:
            after_path = before_path
        if before_path is None and after_path is None:
            before_path = group[0]["path"]
            after_path = group[-1]["path"] if len(group) > 1 else before_path

        screenshot_actions.append(
            {
                "action": ss["action"],
                "timestamp": min_ts,
                "timestamp_end": max_ts,
                "before_path": before_path,
                "after_path": after_path,
                "has_screenshot": True,
            }
        )

    screenshot_actions.sort(key=lambda x: x["timestamp"])
    print(f"[STATS] Actions after grouping screenshots: {len(screenshot_actions)}")

    # Combine modifier+key hotkeys into a single action (ctrl+c, cmd+v, etc.)
    screenshot_actions = combine_modifier_key_combos(screenshot_actions)

    # 4. Merge adjacent keyboard/scroll actions
    original_actions, merged_action_strings = merge_screenshot_actions(
        screenshot_actions,
        enable_hotkey=True,
    )
    print(f"[STATS] After merging: {len(original_actions)} actions.")

    # 5. Build states from the action dicts (paths already included)
    states: List[Dict[str, Any]] = []
    for action_dict in original_actions:
        states.append(
            {
                "before": action_dict.get("before_path"),
                "after": action_dict.get("after_path"),
            }
        )

    # 6. Measure time from states
    time_list = measure_time_from_states(states, merged_action_strings)

    nodes: List[Dict[str, Any]] = []
    for action_dict, state, time in zip(original_actions, states, time_list):
        nodes.append(
            {
                "node_type": "action",
                "action": action_dict.get("action"),
                "state": {
                    "before": state.get("before"),
                    "after": state.get("after"),
                    "diff_score": None,
                },
                "time": time,
            }
        )

    # Merge double clicks into a single click action
    nodes = merge_double_click_nodes(nodes)

    nodes.sort(key=_time_key)
    return {"node_type": "sequence", "nodes": nodes}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Combine two processed_trajectory.json files (reviewer), "
        "deduplicate events, and sort by time."
    )
    parser.add_argument(
        "--traj-a",
        type=Path,
        help="Path to first processed_trajectory.json file.",
    )
    parser.add_argument(
        "--traj-b",
        type=Path,
        help="Path to second processed_trajectory.json file.",
    )
    parser.add_argument(
        "--shots-a",
        type=Path,
        help="Path to first screenshots directory (filenames must be timestamped).",
    )
    parser.add_argument(
        "--shots-b",
        type=Path,
        help="Path to second screenshots directory (filenames must be timestamped).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path for combined trajectory "
        "(default: <dir-of-a>/processed_trajectory_combined.json).",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    traj_mode = args.traj_a is not None or args.traj_b is not None
    shot_mode = args.shots_a is not None or args.shots_b is not None

    if traj_mode and shot_mode:
        raise ValueError("Use either trajectory mode (--traj-a/--traj-b) or screenshot mode (--shots-a/--shots-b), not both.")
    if not traj_mode and not shot_mode:
        raise ValueError("Provide inputs for either trajectory mode (--traj-a/--traj-b) or screenshot mode (--shots-a/--shots-b).")

    if traj_mode:
        if not (args.traj_a and args.traj_b):
            raise ValueError("Both --traj-a and --traj-b are required in trajectory mode.")
        path_a: Path = args.traj_a.expanduser().resolve()
        path_b: Path = args.traj_b.expanduser().resolve()
        if not path_a.exists():
            raise FileNotFoundError(f"First trajectory file not found: {path_a}")
        if not path_b.exists():
            raise FileNotFoundError(f"Second trajectory file not found: {path_b}")
        print(f"Combining trajectories:\n  A: {path_a}\n  B: {path_b}")
        combined = combine_trajectories(path_a, path_b)
        default_output = path_a.parent.parent / "processed_trajectory_combined.json"
    else:
        if not (args.shots_a and args.shots_b):
            raise ValueError("Both --shots-a and --shots-b are required in screenshot mode.")
        dir_a: Path = args.shots_a.expanduser().resolve()
        dir_b: Path = args.shots_b.expanduser().resolve()
        print(f"Combining screenshot dirs:\n  A: {dir_a}\n  B: {dir_b}")
        combined = build_nodes_from_screenshots(dir_a, dir_b)
        default_output = dir_a.parent.parent / "processed_trajectory_combined.json"

    output_path = (args.output.expanduser().resolve() if args.output else default_output)

    save_json(combined, output_path)
    print(f"Combined {len(combined.get('nodes', []))} unique nodes into {output_path}")


def combine_hotkeys(nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Combine adjacent modifier+key hotkeys using shared logic from 1_get_trajectory."""
    if not nodes:
        return nodes

    # Adapt node schema to the action dicts expected by combine_modifier_key_combos
    action_dicts: List[Dict[str, Any]] = []
    for n in nodes:
        t = n.get("time", {}) or {}
        s = n.get("state", {}) or {}
        ts = t.get("before")
        ts_end = t.get("after", ts)
        action_dicts.append(
            {
                "action": n.get("action"),
                "timestamp": ts,
                "timestamp_end": ts_end,
                "before_path": s.get("before"),
                "after_path": s.get("after"),
            }
        )

    combined_actions = combine_modifier_key_combos(action_dicts)

    # Convert back to node schema
    result: List[Dict[str, Any]] = []
    for a in combined_actions:
        ts = a.get("timestamp")
        ts_end = a.get("timestamp_end", ts)
        result.append(
            {
                "node_type": "action",
                "action": a.get("action"),
                "state": {
                    "before": a.get("before_path"),
                    "after": a.get("after_path"),
                    "diff_score": None,
                },
                "time": {
                    "before": ts,
                    "after": ts_end,
                    "range": (ts_end or ts or 0) - (ts or 0),
                },
            }
        )

    return result


def combine_scrolls(nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Combine consecutive scroll actions into one aggregated scroll node."""
    if not nodes:
        return nodes

    combined: List[Dict[str, Any]] = []
    buffer: List[Dict[str, Any]] = []

    def flush():
        nonlocal buffer
        if not buffer:
            return
        if len(buffer) == 1:
            combined.append(buffer[0])
            buffer = []
            return
        first = buffer[0]
        last = buffer[-1]
        merged_action = " + ".join(b.get("action", "") for b in buffer)
        combined.append(
            {
                "node_type": "action",
                "action": merged_action,
                "state": first.get("state", {}),
                "time": {
                    "before": first.get("time", {}).get("before", _time_key(first)),
                    "after": last.get("time", {}).get("after", _time_key(last)),
                    "range": (last.get("time", {}).get("after", _time_key(last)) or 0)
                             - (first.get("time", {}).get("before", _time_key(first)) or 0),
                },
            }
        )
        buffer = []

    for n in nodes:
        if gt_is_scroll_action(str(n.get("action", ""))):
            buffer.append(n)
            continue
        flush()
        combined.append(n)
    flush()
    return combined


def merge_double_click_nodes(nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge adjacent double clicks using shared logic from 1_get_trajectory."""
    if not nodes:
        return nodes

    action_nodes: List[ActionNode] = []
    for n in nodes:
        action_nodes.append(
            ActionNode.from_json(
                data={
                    "action": n.get("action"),
                    "state": n.get("state", {}),
                    "time": n.get("time"),
                    "annotation": n.get("annotation"),
                }
            )
        )

    merged = merge_double_clicks(action_nodes)

    merged_dicts: List[Dict[str, Any]] = []
    for m in merged:
        merged_dicts.append(
            {
                "node_type": "action",
                "action": m.action,
                "state": m.state.to_json() if hasattr(m.state, "to_json") else m.state,
                "time": m.time.to_json() if getattr(m, "time", None) else None,
                "annotation": getattr(m, "annotation", None),
            }
        )

    return merged_dicts


if __name__ == "__main__":
    main()
