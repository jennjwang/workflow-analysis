"""
Annotate action nodes with short descriptions of what is visible in the screenshots.

- Accepts a trajectory/segment JSON file (sequence root or list of nodes).
- For each action node, call an LLM with the before/after screenshots to summarize the user action.
- Writes the annotated structure back to disk.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import call_openai

MIME_MAP = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
PROMPT = """You are labeling coding workflow screenshots.
Given one action with a representative screenshot, write one sentence describing the action the user is performing.
Call out the app/context (editor, terminal, browser, docs) and the intent (editing code, running a command, browsing repo, etc.).
Example: "User is in a terminal running `npm test` to execute the project’s test suite."
Respond with text only.

Guidelines:
- Treat any red box/crosshair as a locator only; describe the underlying control or content (tab, button, code line, chat input, etc.), not the box itself.
- Be specific about the app and visible context (files/tabs/dialogs/prompts). Expect IDEs/editors, terminals, browsers, docs, or chat panes.
- Focus on the specific UI component under the red box / crosshair and what the developer is trying to do now (navigate/open a file, run/test/debug, inspect/apply AI output, send a prompt/query, or edit a particular code section/line).
- Use the action type to guide emphasis: for clicks, name the target control; for scrolls, note what content is being reviewed; for keypress/text, note what is being edited or triggered.
- If only one screenshot is present (identical/low-diff pair), describe what is visible and most likely being done based on that single view.
- If unclear, give the most plausible interpretation without inventing unseen content."""


# ---------------------------------------------------------------------------
# Image helpers

def _resolve_image(path: str | None, screenshots_dir: Path | None) -> Path | None:
    if not path:
        return None
    candidate = Path(path)
    if candidate.exists():
        return candidate
    if screenshots_dir is not None:
        fallback = screenshots_dir / candidate.name
        if fallback.exists():
            return fallback
    return None


def _encode_image(path: Path) -> dict[str, Any] | None:
    try:
        data = path.read_bytes()
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[WARN] Unable to read image {path}: {exc}")
        return None
    mime = MIME_MAP.get(path.suffix.lower(), "image/png")
    encoded = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}


# ---------------------------------------------------------------------------
# Annotation

def _build_user_content(
    action_text: str,
    before_image: Path | None,
    after_image: Path | None,
) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    header = "Describe the visible action in these screenshots."
    if action_text:
        header += f" Logged action: {action_text}"
    content.append({"type": "text", "text": header})
    if before_image is not None:
        encoded = _encode_image(before_image)
        if encoded:
            content.append({"type": "text", "text": "Before screen"})
            content.append(encoded)
    if after_image is not None:
        encoded = _encode_image(after_image)
        if encoded:
            content.append({"type": "text", "text": "After screen"})
            content.append(encoded)
    return content


def annotate_action_node(
    node: dict[str, Any],
    *,
    screenshots_dir: Path | None,
    model_name: str,
    overwrite: bool = False,
) -> bool:
    if node.get("node_type") != "action":
        return False
    if node.get("annotation") and not overwrite:
        return False

    state = node.get("state") or {}
    before = _resolve_image(state.get("before"), screenshots_dir)
    after = _resolve_image(state.get("after"), screenshots_dir)

    if before is None and after is None:
        node["annotation"] = {
            "description": node.get("action") or "No screenshot available",
            "source": "noop",
        }
        return True

    content = _build_user_content(node.get("action", ""), before, after)
    try:
        response = call_openai(prompt=PROMPT, content=content, model_name=model_name)
    except Exception as exc:  # pragma: no cover - network failures
        print(f"[ERROR] call_openai failed for action: {exc}")
        return False

    if isinstance(response, str):
        description = response.strip()
    else:
        description = ""

    if not description:
        return False

    node["annotation"] = {"description": description, "source": model_name}
    return True


def annotate_tree(
    root: Any,
    *,
    screenshots_dir: Path | None,
    model_name: str,
    overwrite: bool,
) -> dict[str, int]:
    stats = {"actions": 0, "annotated": 0, "skipped": 0}

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("node_type") == "action":
                stats["actions"] += 1
                changed = annotate_action_node(
                    node,
                    screenshots_dir=screenshots_dir,
                    model_name=model_name,
                    overwrite=overwrite,
                )
                if changed:
                    stats["annotated"] += 1
                else:
                    stats["skipped"] += 1
            children = node.get("nodes", [])
            if isinstance(children, list):
                for child in children:
                    _walk(child)
        elif isinstance(node, list):
            for child in node:
                _walk(child)

    _walk(root)
    return stats


# ---------------------------------------------------------------------------
# IO helpers

def load_input(path: Path) -> Any:
    with path.open() as fh:
        return json.load(fh)


def save_output(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        json.dump(data, fh, indent=2)
        fh.write("\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Annotate each action node with a screenshot-based description."
    )
    parser.add_argument("--input", type=Path, required=True, help="Path to trajectory or segments JSON.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path (defaults to <input> with _annotated suffix).",
    )
    parser.add_argument(
        "--local-screenshots-dir",
        type=Path,
        default=None,
        help="Optional directory to resolve screenshot filenames.",
    )
    parser.add_argument(
        "--model",
        default="gpt-4o",
        help="LLM model name to pass to call_openai.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run annotation even if an annotation already exists on the node.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    input_path = args.input.expanduser().resolve()
    output_path = args.output
    if output_path is None:
        output_path = input_path.with_name(f"{input_path.stem}_annotated.json")
    output_path = output_path.expanduser().resolve()

    screenshots_dir = args.local_screenshots_dir
    if screenshots_dir is not None:
        screenshots_dir = screenshots_dir.expanduser().resolve()

    data = load_input(input_path)
    stats = annotate_tree(
        data,
        screenshots_dir=screenshots_dir,
        model_name=args.model,
        overwrite=args.overwrite,
    )
    save_output(data, output_path)

    print(
        f"[ANNOTATE] Processed {stats['actions']} action nodes; "
        f"annotated {stats['annotated']}, skipped {stats['skipped']}."
    )
    print(f"[OUTPUT] Wrote annotations to {output_path}")


if __name__ == "__main__":
    main()
