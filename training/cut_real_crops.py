"""Cut labelled training crops out of Pi photos of the printed sheets.

    python3 training/cut_real_crops.py --photos ~/Desktop/board-images/train_photos \\
        --ref set1/020_p092.0_t093.0.jpg --out real_crops

--photos  folder of photos from `pantilt scan --capture` (subfolders are fine)
--ref     the one photo whose sheet positions are written in print_sheets/layout.csv
--out     saves <out>/<class name>/*.png, ready for `train.py --real`

Lines every photo up with the reference photo, so the sheets are only marked once. If
the sheets or the camera move, mark a new reference. Crops are cut as the Pi does it:
from a 1280 x 720 frame, about 144 px wide. Look over <out>/check_*.jpg afterwards.
Needs numpy and opencv-python.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from make_board_crops import CLASS_NAMES, FAR, NEAR

HERE = Path(__file__).parent
FRAME = (1280, 720)
MIN_MATCHES = 40


def load(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Photo at the size the Pi scans with, plus its grey version."""
    img = cv2.imread(str(path))
    if img is None:
        raise SystemExit(f"cannot read {path}")
    img = cv2.resize(img, FRAME, interpolation=cv2.INTER_AREA)
    return img, img.astype(np.float32).mean(2).round().astype(np.uint8)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--photos", type=Path, required=True)
    p.add_argument("--ref", required=True, help="reference photo, relative to --photos")
    p.add_argument("--layout", type=Path, default=HERE / "print_sheets" / "layout.csv")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-sheet", type=int, default=3, help="crops per sheet per photo")
    p.add_argument("--others", type=int, default=6, help="crops of seams and bare board per photo")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    with open(args.layout) as f:
        rows = list(csv.DictReader(f))
    sheets = [r for r in rows if r["sheet"] != "bare"]
    mid = np.float32([[float(r["x"]), float(r["y"])] for r in sheets])
    dist = np.linalg.norm(mid[:, None] - mid[None], axis=2)
    width = np.median(np.sort(dist, axis=1)[:, 1])  # sheets touch, so spacing = sheet size
    # Not centred on any sheet: halfway between neighbours, and bare board.
    i, j = np.nonzero(np.triu(dist < 1.6 * width, 1))
    empty = np.concatenate([(mid[i] + mid[j]) / 2, np.float32(
        [[float(r["x"]), float(r["y"])] for r in rows if r["sheet"] == "bare"]).reshape(-1, 2)])
    empty = empty[np.linalg.norm(empty[:, None] - mid[None], axis=2).min(1) >= 0.95 * FAR * width]

    sift, match = cv2.SIFT_create(contrastThreshold=0.01), cv2.BFMatcher()
    _, ref = load(args.photos / args.ref)
    lo, hi = np.maximum(mid.min(0) - width, 0).astype(int), (mid.max(0) + width).astype(int)
    mask = np.zeros_like(ref)
    mask[lo[1]:hi[1], lo[0]:hi[0]] = 255  # the board only, not the room behind it
    rkp, rdes = sift.detectAndCompute(ref, mask)

    for c in CLASS_NAMES:
        (args.out / c).mkdir(parents=True, exist_ok=True)
    rng, count, skipped = np.random.default_rng(args.seed), dict.fromkeys(CLASS_NAMES, 0), []
    photos = sorted(args.photos.rglob("*.jpg"))
    for n, path in enumerate(photos):
        tag = f"{path.parent.name}_{path.stem}"
        frame, grey = load(path)
        kp, des = sift.detectAndCompute(grey, None)
        good = [m for m, k in match.knnMatch(rdes, des, k=2) if m.distance < 0.75 * k.distance]
        h = ok = None
        if len(good) >= MIN_MATCHES:
            h, ok = cv2.findHomography(np.float32([rkp[m.queryIdx].pt for m in good]),
                                       np.float32([kp[m.trainIdx].pt for m in good]), cv2.RANSAC, 4)
        if h is None or ok.sum() < MIN_MATCHES:
            skipped.append(tag)
            continue

        def here(pts):
            return cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), h)[:, 0]

        def save(centre, cls, name) -> None:
            side = int(rng.integers(136, 153))
            x, y = (here(centre)[0] - side / 2).round().astype(int)
            if x < 0 or y < 0 or x + side > FRAME[0] or y + side > FRAME[1]:
                return
            idx = ((np.arange(224) + 0.5) * side / 224).astype(int)  # same as PIL nearest
            cv2.imwrite(str(args.out / cls / f"{tag}_{name}.png"), grey[y:y + side, x:x + side][idx][:, idx])
            count[cls] += 1

        for r, c in zip(sheets, mid):
            for k in range(args.per_sheet):
                d, a = NEAR * np.sqrt(rng.random()) * width, rng.uniform(0, 2 * np.pi)
                save(c + d * np.array([np.cos(a), np.sin(a)]), r["class"], f"s{int(r['sheet']):02d}_{k}")
        for k, e in enumerate(rng.permutation(len(empty))[:args.others]):
            save(empty[e], "other", f"empty{k}")
        if n % max(1, len(photos) // 8) == 0:
            for r, (x, y) in zip(sheets, here(mid)):
                if 0 <= x < FRAME[0] and 0 <= y < FRAME[1]:
                    cv2.circle(frame, (int(x), int(y)), 4, (0, 0, 255), -1)
                    cv2.putText(frame, f"{r['sheet']} {r['class']}", (int(x) - 45, int(y) - 38),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            cv2.imwrite(str(args.out / f"check_{tag}.jpg"), frame)

    print(f"{len(photos) - len(skipped)} of {len(photos)} photos lined up with the reference")
    if skipped:
        print("skipped: " + ", ".join(skipped))
    print("crops: " + ", ".join(f"{c} {v}" for c, v in count.items()))


if __name__ == "__main__":
    main()
