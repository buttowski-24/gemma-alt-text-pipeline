"""Generate alt-text and search keywords for images with Gemma 3 (via Ollama)."""
import argparse
import json
import subprocess
from functools import partial
from pathlib import Path, PureWindowsPath
from typing import Callable, Dict, List, Optional

MODEL = "gemma3"
SKIP_KEYWORDS = [
    "logo", "icon", "download", "cover",
    "shadow.png", "bulb.png", "ornament.png",
]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
MAX_KEYWORDS = 10

# Ollama attaches an image when its file path appears in the prompt text.
PROMPT_TEMPLATE = (
    "Look at this image: {path}\n"
    "Reply with only JSON in exactly this form:\n"
    '{{"alt_text": "<one sentence describing the image>", '
    '"keywords": ["<keyword>", "<keyword>"]}}\n'
    "Give 5 to 10 keywords that someone could use to search for this image."
)


def should_skip(image_path: str, skip_keywords: List[str] = SKIP_KEYWORDS) -> bool:
    """True when the file name contains any skip keyword (case-insensitive).

    Only the file name is checked, never the folder names. PureWindowsPath
    understands both "\\" and "/", so Windows paths work on any system.
    """
    name = PureWindowsPath(str(image_path)).name.lower()
    return any(keyword.lower() in name for keyword in skip_keywords)


def read_image_list(list_path: str) -> List[str]:
    """Read one image path per line, ignoring blank lines."""
    with open(list_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def build_prompt(image_path: str) -> str:
    return PROMPT_TEMPLATE.format(path=image_path)


def parse_model_reply(reply: Optional[str]) -> Optional[Dict[str, object]]:
    """Turn the model's text into {"alt_text": str, "keywords": [str, ...]}.

    Handles replies wrapped in ```json fences or surrounded by extra text,
    and keywords given as one comma-separated string. Returns None when the
    reply can't be used.
    """
    if not reply:
        return None
    start, end = reply.find("{"), reply.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(reply[start:end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None

    alt_text = data.get("alt_text")
    if not isinstance(alt_text, str) or not alt_text.strip():
        return None

    keywords = data.get("keywords", [])
    if isinstance(keywords, str):
        keywords = keywords.split(",")
    if not isinstance(keywords, list):
        return None

    cleaned: List[str] = []
    for kw in keywords:
        kw = str(kw).strip().lower()
        if kw and kw not in cleaned:
            cleaned.append(kw)
    return {"alt_text": alt_text.strip(), "keywords": cleaned[:MAX_KEYWORDS]}


def run_gemma(prompt: str, model: str = MODEL, timeout: int = 180) -> Optional[str]:
    """Send the prompt to the local Ollama CLI. Returns the reply, or None on failure."""
    try:
        result = subprocess.run(
            ["ollama", "run", model],
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
            timeout=timeout,
        )
        return result.stdout.strip()
    except FileNotFoundError:
        print("Error: 'ollama' was not found. Is Ollama installed and on PATH?")
    except subprocess.TimeoutExpired:
        print(f"Error: the model took longer than {timeout}s.")
    except subprocess.CalledProcessError as e:
        print(f"Error from Ollama: {e}")
    return None


def caption_image(
    image_path: str, runner: Callable[[str], Optional[str]] = run_gemma
) -> Dict[str, object]:
    """Caption one image. The result always has a 'status' of 'ok' or 'error: ...'."""
    record: Dict[str, object] = {
        "image_path": image_path, "alt_text": None, "keywords": [], "status": "ok",
    }
    path = Path(image_path)
    # Without a real image the model only sees text and would guess from the name.
    if not path.is_file():
        record["status"] = "error: file not found"
        return record
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        record["status"] = f"error: unsupported type {path.suffix or '(none)'}"
        return record

    reply = runner(build_prompt(image_path))
    if reply is None:
        record["status"] = "error: model call failed"
        return record
    parsed = parse_model_reply(reply)
    if parsed is None:
        record["status"] = "error: could not read the model's reply"
        return record
    record.update(parsed)
    return record


def process_images(
    image_list_path: str,
    output_json_path: str,
    runner: Callable[[str], Optional[str]] = run_gemma,
) -> Dict[str, int]:
    """Caption every image in the list and write the results as JSON."""
    image_paths = read_image_list(image_list_path)
    records = []
    counts = {"ok": 0, "error": 0, "skipped": 0}

    for i, img_path in enumerate(image_paths, 1):
        if should_skip(img_path):
            print(f"[{i}/{len(image_paths)}] Skipped (matches keyword): {img_path}")
            counts["skipped"] += 1
            continue
        print(f"[{i}/{len(image_paths)}] Processing: {img_path}")
        record = caption_image(img_path, runner)
        records.append(record)
        counts["ok" if record["status"] == "ok" else "error"] += 1

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    return counts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate alt-text and keywords for images with Gemma 3 via Ollama."
    )
    parser.add_argument("image_list", help="text file with one image path per line")
    parser.add_argument("output", help="JSON file to write")
    parser.add_argument("--model", default=MODEL, help="Ollama model (default: gemma3)")
    args = parser.parse_args(argv)

    if not Path(args.image_list).is_file():
        print(f"❌ Image list not found: {args.image_list}")
        return 2

    counts = process_images(
        args.image_list, args.output, runner=partial(run_gemma, model=args.model)
    )
    print("\n===== Done =====")
    print(f"✅ Captioned : {counts['ok']}")
    print(f"⏭️  Skipped   : {counts['skipped']}")
    print(f"❌ Errors    : {counts['error']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
