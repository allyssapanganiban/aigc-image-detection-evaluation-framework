from __future__ import annotations

import os
import csv
import time
import base64
import random
import re
from pathlib import Path

import pandas as pd
from PIL import Image
from openai import OpenAI

BATCH_SIZE = 500
SEED = 42
SLEEP_BETWEEN = 0.6  # >= 0.5s between requests (course guidance)

# Paths: override with environment variables on other machines (see README).
NEWS_DIR = Path(os.getenv("NEWS_IMAGES_DIR", "/large-storage/AIGC/news-images-v2/images"))
META_CSV = Path(os.getenv("NEWS_METADATA_CSV", "/large-storage/AIGC/news-images-v2/metadata_images.csv"))
OUT_DIR = Path(os.getenv("OPENAI_EDITS_OUT_DIR", "/large-storage/AIGC/news-images-v2-run/edits_openai"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

SUCCESS_CSV = OUT_DIR / "pairs_openai_success.csv"
FAIL_CSV = OUT_DIR / "pairs_openai_fail.csv"

MODEL = "gpt-image-1.5"
OUT_SUFFIX = "_gpt.png"
SIZE = "auto"  # valid: 1024x1024, 1024x1536, 1536x1024, auto

DOWNSCALE_TO_MAX = None

PROMPT_TEMPLATE = (
    "You are editing an existing real news photograph.\n"
    "Headline context (do NOT render as text): {title}\n\n"
    "Task: Enhance this news photo for clarity and natural color only.\n"
    "- Keep it photorealistic.\n"
    "- Do NOT add or remove objects.\n"
    "- Do NOT change identities/faces.\n"
    "- Do NOT change the scene composition.\n"
    "- Do NOT add any text, captions, headlines, logos, borders, padding, or watermarks.\n"
    "Allowed edits: mild denoise, mild sharpening, mild contrast, white balance.\n"
)


def ensure_headers():
    if not SUCCESS_CSV.exists():
        with SUCCESS_CSV.open("w", newline="") as f:
            csv.writer(f).writerow(["real_filename", "ai_filename", "title", "source"])
    if not FAIL_CSV.exists():
        with FAIL_CSV.open("w", newline="") as f:
            csv.writer(f).writerow(["real_filename", "ai_filename", "title", "source", "error_type", "error_msg"])


def load_metadata():
    df = pd.read_csv(META_CSV)
    if "filename" not in df.columns or "title" not in df.columns:
        raise ValueError("metadata_images.csv must contain columns: filename, title")
    df = df.dropna(subset=["filename", "title"]).copy()
    df["filename"] = df["filename"].astype(str)
    df["title"] = df["title"].astype(str)
    return df


def out_name_for(filename: str) -> str:
    return f"{Path(filename).stem}{OUT_SUFFIX}"


def load_attempted_set(csv_path: Path) -> set:
    if not csv_path.exists():
        return set()
    try:
        df = pd.read_csv(csv_path)
        if "real_filename" in df.columns:
            return set(df["real_filename"].astype(str).tolist())
    except Exception:
        pass
    return set()


def pick_batch_unattempted(df: pd.DataFrame) -> pd.DataFrame:
    attempted = load_attempted_set(SUCCESS_CSV) | load_attempted_set(FAIL_CSV)

    def already_done(fn: str) -> bool:
        if fn in attempted:
            return True
        return (OUT_DIR / out_name_for(fn)).exists()

    remaining = df[~df["filename"].map(already_done)].copy()
    if len(remaining) == 0:
        return remaining

    rnd = random.Random(SEED)
    idx = list(remaining.index)
    rnd.shuffle(idx)
    return remaining.loc[idx[:BATCH_SIZE]].reset_index(drop=True)


def parse_retry_seconds(msg: str) -> int | None:
    m = re.search(r"try again in (\d+)s", msg, re.IGNORECASE)
    if m:
        return int(m.group(1))
    return None


def maybe_downscale(path: Path):
    if not DOWNSCALE_TO_MAX:
        return
    try:
        img = Image.open(path).convert("RGB")
        w, h = img.size
        m = max(w, h)
        if m <= DOWNSCALE_TO_MAX:
            return
        scale = DOWNSCALE_TO_MAX / float(m)
        nw, nh = int(w * scale), int(h * scale)
        img = img.resize((nw, nh))
        img.save(path, format="PNG")
    except Exception:
        pass


def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY in your environment.")

    client = OpenAI()
    ensure_headers()

    df = load_metadata()
    batch = pick_batch_unattempted(df)

    if len(batch) == 0:
        print("No remaining unattempted images for OpenAI (all done or failed already).")
        return

    n_done = n_fail = n_skip_missing = 0

    for _, row in batch.iterrows():
        filename = row["filename"]
        title = row["title"]

        real_path = NEWS_DIR / filename
        if not real_path.exists():
            n_skip_missing += 1
            continue

        out_name = out_name_for(filename)
        out_path = OUT_DIR / out_name

        if out_path.exists():
            continue

        prompt = PROMPT_TEMPLATE.format(title=title)

        try:
            with real_path.open("rb") as img_f:
                result = client.images.edit(
                    model=MODEL,
                    image=[img_f],
                    prompt=prompt,
                    size=SIZE,
                )

            img_b64 = result.data[0].b64_json
            img_bytes = base64.b64decode(img_b64)
            out_path.write_bytes(img_bytes)

            maybe_downscale(out_path)

            with SUCCESS_CSV.open("a", newline="") as f:
                csv.writer(f).writerow([filename, out_name, title, "openai"])

            n_done += 1
            time.sleep(SLEEP_BETWEEN)

        except Exception as e:
            msg = str(e)

            if "rate_limit" in msg.lower() or "429" in msg:
                wait_s = parse_retry_seconds(msg) or 15
                with FAIL_CSV.open("a", newline="") as f:
                    csv.writer(f).writerow([filename, out_name, title, "openai", "rate_limited", msg])
                print(f"[RATE_LIMIT] {filename} -> sleeping {wait_s}s")
                time.sleep(wait_s)
                continue

            if "moderation_blocked" in msg.lower() or "safety system" in msg.lower():
                with FAIL_CSV.open("a", newline="") as f:
                    csv.writer(f).writerow([filename, out_name, title, "openai", "moderation_blocked", msg])
                print(f"[BLOCKED] {filename}")
                continue

            with FAIL_CSV.open("a", newline="") as f:
                csv.writer(f).writerow([filename, out_name, title, "openai", "unknown", msg])
            n_fail += 1
            print(f"[FAIL] {filename}: {msg}")

    print("DONE (OpenAI)")
    print(f"saved={n_done} skip_missing={n_skip_missing} fail={n_fail}")
    print(f"outputs: {OUT_DIR}")
    print(f"success: {SUCCESS_CSV}")
    print(f"fail:    {FAIL_CSV}")


if __name__ == "__main__":
    main()
