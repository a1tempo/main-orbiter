"""Make fake "printed board seen by the Pi camera" crops from the HiRISE tiles.

Each crop is cut from a small fake board: tiles laid side by side with gaps,
overlaps, tilt, shadows and bare board, then printed (grey blacks, low contrast),
blurred, lit unevenly and cropped the way the Pi does (about 144 px, enlarged to
224 with nearest neighbour).

    python3 training/make_board_crops.py --data <repo>/data --out board_crops --n 2000

Labels: a crop whose centre is within NEAR of a sheet's centre gets that sheet's
class; farther than FAR from every sheet is "other"; in between is never made.
The sheets on our real board (board_sheets.csv) are left out so that the board
stays a fair test. Needs numpy and opencv-python.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import cv2
import numpy as np

CLASS_NAMES = ["other", "crater", "dark dune", "slope streak",
               "bright dune", "impact ejecta", "swiss cheese", "spider"]
TILE = 227
NEAR, FAR = 0.3, 0.5  # crop centre to sheet centre, in sheet widths


def original(name: str) -> str:
    """Dataset file -> the tile it was made from (drops -r90, -fh, -brt, ...)."""
    return re.sub(r"-(r90|r180|r270|fh|fv|brt)$", "", Path(name).stem)


def load_tiles(data: Path) -> list[tuple[Path, int]]:
    """Every tile on disk with its label, minus the ones printed on our board."""
    with open(Path(__file__).with_name("board_sheets.csv")) as f:
        printed = {original(r["dataset_file"]) for r in csv.DictReader(f) if r["dataset_file"]}
    tiles = []
    for line in open(data / "labels-map-proj-v3.txt"):
        name, label = line.split()
        path = data / "map-proj-v3" / name
        if original(name) not in printed and path.exists():
            tiles.append((path, int(label)))
    return tiles


def print_sheet(tile: np.ndarray, rng) -> np.ndarray:
    """Laser print + paper: about 0.8 * tile + 42 on our board, down to 0.5 for flat prints."""
    g = cv2.resize(tile, (TILE, TILE)).astype(np.float32)
    g = g * rng.uniform(0.5, 0.95) + rng.normal(42, 9)
    streaks = cv2.GaussianBlur(rng.normal(0, 1, (TILE, 1)).astype(np.float32), (1, 5), 1)
    return g + streaks * rng.uniform(0, 3) + rng.normal(0, rng.uniform(1, 4), g.shape)


def fake_board(tiles: list[np.ndarray | None], rng) -> tuple[np.ndarray, list[np.ndarray]]:
    """3 x 3 board from nine tiles (None = bare board). Index 4 is the middle sheet."""
    size = 5 * TILE
    board = np.full((size, size), rng.uniform(150, 225), np.float32)
    centres = [None] * 9
    for i in rng.permutation(9):
        if tiles[i] is None:
            continue
        pitch = TILE * rng.uniform(0.97, 1.06)
        c = np.array([size / 2 + (i % 3 - 1) * pitch, size / 2 + (i // 3 - 1) * pitch])
        c += rng.normal(0, 0.03 * TILE, 2)
        a, h = np.radians(rng.normal(0, 2)), TILE / 2
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        quad = np.array([[-h, -h], [h, -h], [h, h], [-h, h]]) @ rot.T + c
        quad += rng.normal(0, 0.015 * TILE, (4, 2))  # curl and perspective
        # Only touch the part of the board this sheet and its shadow can reach.
        x0, y0 = np.maximum(quad.min(0).astype(int) - 30, 0)
        x1, y1 = np.minimum(quad.max(0).astype(int) + 30, size)
        part, wh = board[y0:y1, x0:x1], (int(x1 - x0), int(y1 - y0))
        src = np.float32([[0, 0], [TILE, 0], [TILE, TILE], [0, TILE]])
        m = cv2.getPerspectiveTransform(src, (quad - [x0, y0]).astype(np.float32))
        mask = cv2.warpPerspective(np.ones((TILE, TILE), np.float32), m, wh)
        shadow = cv2.GaussianBlur(np.roll(mask, rng.integers(2, 10, 2), (0, 1)), (0, 0), 4)
        part *= 1 - rng.uniform(0, 0.4) * shadow * (1 - mask)
        sheet = cv2.warpPerspective(print_sheet(tiles[i], rng), m, wh, borderMode=cv2.BORDER_REPLICATE)
        part[:] = part * (1 - mask) + sheet * mask
        centres[i] = c
    return board, centres


def camera_crop(board: np.ndarray, centre, zoom: float, rng) -> np.ndarray:
    """Cut a square `zoom` sheets wide, as the Pi camera and preprocess() would."""
    px, side = int(rng.integers(136, 152)), zoom * TILE
    a = np.radians(rng.normal(0, 2))
    s = side / px
    m = np.array([[s * np.cos(a), -s * np.sin(a), 0], [s * np.sin(a), s * np.cos(a), 0]])
    m[:, 2] = np.asarray(centre) - m[:, :2] @ [px / 2, px / 2]
    soft = cv2.GaussianBlur(board, (0, 0), rng.uniform(0.7, 2.0))
    g = cv2.warpAffine(soft, m, (px, px), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
    yy, xx = np.mgrid[-1:1:px * 1j, -1:1:px * 1j]
    light = 1 + rng.normal(0, 0.05) * xx + rng.normal(0, 0.05) * yy
    g = g * light * rng.uniform(0.6, 1.12) + rng.normal(0, rng.uniform(0.3, 2.5), g.shape)
    g = np.clip(g, 0, 255).round().astype(np.uint8)
    idx = ((np.arange(224) + 0.5) * px / 224).astype(int)  # same as PIL nearest
    return g[idx][:, idx]


def make_crop(middle: np.ndarray | None, neighbours: list, rng, offset: float | None = None,
              zoom: float | None = None) -> np.ndarray:
    """Crop aimed `offset` sheets from the middle sheet; None = random, up to NEAR."""
    board, centres = fake_board(neighbours[:4] + [middle] + neighbours[4:], rng)
    c = centres[4] if centres[4] is not None else np.full(2, board.shape[0] / 2)
    r = NEAR * np.sqrt(rng.random()) if offset is None else offset
    a = rng.uniform(0, 2 * np.pi)
    z = rng.uniform(0.9, 1.3) if zoom is None else zoom
    return camera_crop(board, c + r * TILE * np.array([np.cos(a), np.sin(a)]), z, rng)


def make_seam(neighbours: list, rng) -> np.ndarray:
    """A crop that is not centred on any sheet -> "other"."""
    board, centres = fake_board(neighbours, rng)
    cs = [c for c in centres if c is not None]
    while True:
        p = board.shape[0] / 2 + rng.uniform(-TILE, TILE, 2)
        if all(np.hypot(*(p - c)) >= FAR * TILE for c in cs):
            return camera_crop(board, p, rng.uniform(0.9, 1.3), rng)


def pick_neighbours(tiles, rng, n: int, bare: float = 0.15) -> list:
    return [None if rng.random() < bare else
            cv2.imread(str(tiles[rng.integers(len(tiles))][0]), cv2.IMREAD_GRAYSCALE) for _ in range(n)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="folder with map-proj-v3/ and labels-map-proj-v3.txt")
    p.add_argument("--out", type=Path, required=True, help="saves <out>/<class>/*.png")
    p.add_argument("--n", type=int, default=2000, help="number of crops")
    p.add_argument("--seams", type=float, default=0.2, help="share that are seams / bare board")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    tiles = load_tiles(args.data)
    by_class = [[t for t in tiles if t[1] == k] for k in range(len(CLASS_NAMES))]
    for k in CLASS_NAMES:
        (args.out / k).mkdir(parents=True, exist_ok=True)
    for i in range(args.n):
        if rng.random() < args.seams:
            img, name = make_seam(pick_neighbours(tiles, rng, 9), rng), f"{i:06d}_seam.png"
            k = 0
        else:
            k = int(rng.integers(len(CLASS_NAMES)))
            path = by_class[k][rng.integers(len(by_class[k]))][0]
            img = make_crop(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), pick_neighbours(tiles, rng, 8), rng)
            name = f"{i:06d}_{path.stem}.png"
        cv2.imwrite(str(args.out / CLASS_NAMES[k] / name), img)
    print(f"{args.n} crops in {args.out}")


if __name__ == "__main__":
    main()
