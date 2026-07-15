from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import cv2

VIDEO_EXTENSIONS = {".mpg", ".mpeg", ".mp4", ".mov", ".avi", ".webm", ".mkv"}
SIL_TOKENS = {"sil", "sp", "shortpause", "pause"}


def parse_align_file(align_path: Path) -> List[Tuple[int, int, str]]:
    entries: List[Tuple[int, int, str]] = []

    for line in align_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 3:
            continue

        try:
            start = int(parts[0])
            end = int(parts[1])
        except ValueError:
            continue

        word = parts[2].lower()
        if word in SIL_TOKENS:
            continue

        entries.append((start, end, word))

    return entries


def detect_total_units(align_path: Path, parsed: List[Tuple[int, int, str]]) -> int:
    max_from_entries = max((end for _, end, _ in parsed), default=0)

    # GRID align files are often in 100ns ticks with sentence end around 7450000.
    if max_from_entries > 0:
        return max_from_entries

    # Fallback: try reading any end value from raw content.
    max_raw = 0
    for line in align_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        cols = line.strip().split()
        if len(cols) >= 2 and cols[1].isdigit():
            max_raw = max(max_raw, int(cols[1]))
    return max_raw


def find_video_for_align(align_path: Path, video_root: Path) -> Path | None:
    stem = align_path.stem
    for ext in VIDEO_EXTENSIONS:
        candidate = video_root / f"{stem}{ext}"
        if candidate.exists():
            return candidate

    for ext in VIDEO_EXTENSIONS:
        matches = list(video_root.rglob(f"{stem}{ext}"))
        if matches:
            return matches[0]

    return None


def trim_clip(src_video: Path, dst_video: Path, start_sec: float, end_sec: float) -> bool:
    cap = cv2.VideoCapture(str(src_video))
    if not cap.isOpened():
        return False

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    if width <= 0 or height <= 0:
        cap.release()
        return False

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    dst_video.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(dst_video), fourcc, fps, (width, height))

    start_frame = int(max(start_sec, 0.0) * fps)
    end_frame = int(max(end_sec, 0.0) * fps)

    if end_frame <= start_frame:
        cap.release()
        out.release()
        return False

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frame_idx = start_frame

    while frame_idx < end_frame:
        ok, frame = cap.read()
        if not ok:
            break
        out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()

    return dst_video.exists() and dst_video.stat().st_size > 0


def prepare_dataset(
    align_root: Path, video_root: Path, output_root: Path, min_word_len_sec: float = 0.08
) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    align_files = list(align_root.rglob("*.align")) + list(align_root.rglob("*.ALIGN"))
    if not align_files:
        raise ValueError(f"No .align files found in {align_root}")

    generated = 0
    skipped = 0

    for align in sorted(align_files):
        parsed = parse_align_file(align)
        if not parsed:
            skipped += 1
            continue

        video = find_video_for_align(align, video_root)
        if video is None:
            skipped += 1
            continue

        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_sec = (total_frames / fps) if fps > 0 else 0.0
        cap.release()

        if duration_sec <= 0:
            skipped += 1
            continue

        total_units = detect_total_units(align, parsed)
        if total_units <= 0:
            skipped += 1
            continue

        for idx, (start_u, end_u, word) in enumerate(parsed):
            start_sec = (start_u / total_units) * duration_sec
            end_sec = (end_u / total_units) * duration_sec

            if (end_sec - start_sec) < min_word_len_sec:
                continue

            rel = align.relative_to(align_root)
            base_name = f"{rel.parent.as_posix().replace('/', '_')}_{align.stem}_{idx}.mp4"
            out_path = output_root / word / base_name

            ok = trim_clip(video, out_path, start_sec, end_sec)
            if ok:
                generated += 1
            else:
                skipped += 1

    print(f"Generated word clips: {generated}")
    print(f"Skipped items: {skipped}")
    print(f"Output dataset: {output_root}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert GRID-style alignments + videos into label-wise word clips for training."
    )
    parser.add_argument(
        "--align-root",
        required=True,
        help="Root folder containing speaker folders (e.g., Downloads/s1) with .align and video files.",
    )
    parser.add_argument(
        "--out",
        default="dataset",
        help="Output dataset root in label-folder format.",
    )
    parser.add_argument(
        "--video-root",
        default="",
        help="Optional root folder containing source videos (if different from align-root).",
    )
    parser.add_argument(
        "--min-word-len-sec",
        type=float,
        default=0.08,
        help="Minimum word segment length in seconds to keep.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    align_root = Path(args.align_root)
    video_root = Path(args.video_root) if args.video_root else align_root
    prepare_dataset(align_root, video_root, Path(args.out), min_word_len_sec=args.min_word_len_sec)
