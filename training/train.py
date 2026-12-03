"""Fine-tune Reem's crater model on printed-looking images. Runs on a TPU, GPU or CPU.

    pip install "keras>=3.10" pillow opencv-python-headless
    pip install "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

    python3 training/train.py --repo ~/mars --base ~/mars/mars_landmark_v2.keras --out ~/crater_run

--repo   Reem's repo (needs data/, train.csv, val.csv and test.csv)
--base   the model to start from (mars_landmark_v2.keras, hailo-inference branch)
--real   optional crops from new Pi photos: <real>/<class name>/*.png

It trains on a mix of original tiles, fake printed crops (make_board_crops.py) and
real crops, then scores the old and new model on images neither was trained on:
  tiles   Reem's test tiles whose original is not in her train or val set
  fakes   printed-looking crops of those same tiles
  board   real Pi crops of our own board (board_test/). Never trained on.

Saves <out>/mars_landmark_v3.keras and <out>/scores.json. Next: export_hailo.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

from make_board_crops import CLASS_NAMES, load_tiles, make_crop, make_seam, original, pick_neighbours

HERE = Path(__file__).parent
CRATER = CLASS_NAMES.index("crater")
# Class mix of the fake crops. Bright dunes are the usual false craters.
MIX = np.array([0.25, 0.35, 0.06, 0.08, 0.12, 0.04, 0.05, 0.05])
SEAMS = 0.5  # share of the "other" fakes that are seams / bare board


# -- data ----------------------------------------------------------------------
def split(repo: Path, seed: int) -> dict[str, list]:
    """Split by original tile, so copies of one tile never land in two sets."""
    names = defaultdict(set)
    for s in ("train", "val", "test"):
        with open(repo / f"{s}.csv") as f:
            names[s] = {original(r["filename"]) for r in csv.DictReader(f)}
    tiles = load_tiles(repo / "data")  # already leaves out the sheets on our board
    unseen = names["test"] - names["train"] - names["val"]
    rest = sorted({original(p.name) for p, _ in tiles} - unseen)
    val = set(np.random.default_rng(seed).permutation(rest)[:len(rest) // 10])
    # Tiles we printed for training photos must not be used for validation.
    sheets = HERE / "print_sheets" / "labels.csv"
    if sheets.exists():
        with open(sheets) as f:
            val -= {original(r["dataset_file"]) for r in csv.DictReader(f)}
    out = {"train": [], "val": [], "test": []}
    for t in tiles:
        o = original(t[0].name)
        out["test" if o in unseen else "val" if o in val else "train"].append(t)
    return out


def read(path: Path) -> np.ndarray:
    """Grey 224 x 224, nearest neighbour, like the Pi."""
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(path)
    return nearest224(g)


def nearest224(g: np.ndarray) -> np.ndarray:
    iy, ix = (((np.arange(224) + 0.5) * n / 224).astype(int) for n in g.shape)
    return g[iy][:, ix]


def _fakes(job) -> tuple[np.ndarray, np.ndarray]:
    tiles, n, seed = job
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    by_class = [[t for t in tiles if t[1] == k] for k in range(len(CLASS_NAMES))]
    mix = MIX * [bool(c) for c in by_class]
    x, y = np.empty((n, 224, 224), np.uint8), rng.choice(len(MIX), n, p=mix / mix.sum())
    for i, k in enumerate(y):
        if k == 0 and rng.random() < SEAMS:
            x[i] = make_seam(pick_neighbours(tiles, rng, 9), rng)
        else:
            path = by_class[k][rng.integers(len(by_class[k]))][0]
            x[i] = make_crop(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE),
                             pick_neighbours(tiles, rng, 8), rng)
    return x, y


def make_fakes(tiles, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """n fake printed crops, made on every CPU core."""
    size = 250
    jobs = [(tiles, min(size, n - i), [seed, i]) for i in range(0, n, size)]
    with ProcessPoolExecutor(os.cpu_count(), mp_context=get_context("spawn")) as pool:
        parts = list(pool.map(_fakes, jobs))
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def load_real(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    files = [(p, k) for k, c in enumerate(CLASS_NAMES)
             for p in sorted((folder / c).glob("*")) if p.suffix.lower() in (".png", ".jpg")]
    if not files:
        raise SystemExit(f"no images in {folder}/<class name>/ - class names: {', '.join(CLASS_NAMES)}")
    return np.stack([read(p) for p, _ in files]), np.array([k for _, k in files])


def board_crops() -> list[tuple[str, int, np.ndarray]]:
    """(sheet, class, 9 crops) of our real board: aimed at the middle and 12 px around it."""
    out, side = [], 144
    with open(HERE / "board_test" / "sheets.csv") as f:
        for r in csv.DictReader(f):
            img = cv2.imread(str(HERE / "board_test" / r["photo"]))
            if img is None:
                raise FileNotFoundError(HERE / "board_test" / r["photo"])
            g = np.pad(img.astype(np.float32).mean(2).round().astype(np.uint8), side, mode="edge")
            x, y = int(r["x"]) + side // 2, int(r["y"]) + side // 2
            out.append((r["sheet"], CLASS_NAMES.index(r["class"]), np.stack(
                [nearest224(g[y + dy:y + dy + side, x + dx:x + dx + side])
                 for dy in (-12, 0, 12) for dx in (-12, 0, 12)])))
    return out


def to_input(x: np.ndarray) -> np.ndarray:
    """uint8 grey -> what the Keras model expects: 3 equal channels in [-1, 1]."""
    return np.repeat(x[..., None].astype(np.float32) / 127.5 - 1, 3, axis=-1)


def augment(x: np.ndarray, rng) -> np.ndarray:
    """Random flips and quarter turns (no "up" in orbit photos), brightness and contrast."""
    out = np.empty_like(x)
    for i, g in enumerate(x):
        g = np.rot90(g, rng.integers(4))
        out[i] = g[:, ::-1] if rng.random() < 0.5 else g
    f = out.astype(np.float32)
    m = f.mean((1, 2), keepdims=True)
    gain, shift = rng.uniform(0.8, 1.2, (2, len(x), 1, 1))
    return np.clip((f - m) * gain + m * shift, 0, 255).round().astype(np.uint8)


def batches(sources, batch: int, seed: int):
    """Endless mixed batches. sources = [(x, y, share of the batch, power)]."""
    rng = np.random.default_rng(seed)
    total = sum(s[2] for s in sources)
    pools = []
    for x, y, share, power in sources:
        # power 0 = as it comes; 0.5 = rare classes are drawn more often than they occur
        p = np.bincount(y, minlength=len(CLASS_NAMES))[y].astype(float) ** -power
        pools.append((x, y, share / total, p / p.sum()))
    shares = [p[2] for p in pools]
    while True:
        xs, ys = [], []
        for (x, y, _, p), n in zip(pools, rng.multinomial(batch, shares)):
            i = rng.choice(len(y), n, p=p)
            xs.append(x[i])
            ys.append(y[i])
        yield to_input(augment(np.concatenate(xs), rng)), np.concatenate(ys)


# -- scoring -------------------------------------------------------------------
def score(model, sets, board, threshold: float) -> dict:
    """Old-vs-new numbers. "found" = crater score at or above the threshold."""
    def probs(x):
        return np.concatenate([np.asarray(model.predict_on_batch(to_input(x[i:i + 100])))
                               for i in range(0, len(x), 100)])

    res = {}
    for name, (x, y) in sets.items():
        p = probs(x)
        c = p[:, CRATER]
        res[name] = {"accuracy": float((p.argmax(1) == y).mean()),
                     "craters_found": float((c[y == CRATER] >= threshold).mean()),
                     "false_craters": float((c[y != CRATER] >= threshold).mean()),
                     "mean_crater_score": float(c[y == CRATER].mean())}
    res["board"] = {s: {"class": CLASS_NAMES[k], "mean": float(p.mean()), "min": float(p.min()),
                        "max": float(p.max())}
                    for s, k, x in board for p in [probs(x)[:, CRATER]]}
    return res


def report(old: dict, new: dict, threshold: float) -> None:
    print(f"\n{'':34s}{'old':>7s}{'new':>7s}")
    for s in old:
        if s != "board":
            for k in old[s]:
                print(f"{s + ': ' + k.replace('_', ' '):34s}{old[s][k]:7.2f}{new[s][k]:7.2f}")
    print("\nReal board: crater score, mean (lowest-highest) over 9 slightly different aims")
    for s, o in sorted(old["board"].items(), key=lambda kv: kv[1]["class"] != "crater"):
        n = new["board"][s]
        print(f"  {s} {o['class']:14s} old {o['mean']:.2f} ({o['min']:.2f}-{o['max']:.2f})"
              f"   new {n['mean']:.2f} ({n['min']:.2f}-{n['max']:.2f})")
    for name, r in (("old", old), ("new", new)):
        b = r["board"].values()
        hit = [v["mean"] >= threshold for v in b if v["class"] == "crater"]
        bad = [v["mean"] >= threshold for v in b if v["class"] != "crater"]
        print(f"  {name}: {sum(hit)} of {len(hit)} craters and {sum(bad)} of {len(bad)} "
              f"other sheets at {threshold:.2f} or above")


# -- main ----------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--real", type=Path, help="folder of real Pi crops, one subfolder per class")
    p.add_argument("--fakes", type=int, default=24000, help="fake printed crops to make")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--steps", type=int, default=150, help="batches per epoch")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--threshold", type=float, default=0.6, help="crater score that counts as found")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    # Here, not at the top: the worker processes must not grab the TPU.
    os.environ["KERAS_BACKEND"] = "jax"
    import jax
    import keras

    args.out.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(args.seed)
    print(f"keras {keras.__version__}, jax {jax.__version__}, devices {jax.devices()}")

    tiles = split(args.repo, args.seed)
    print("tiles: " + ", ".join(f"{k} {len(v)} ({sum(t[1] == CRATER for t in v)} craters)"
                                for k, v in tiles.items()))
    tx = {k: (np.stack([read(t[0]) for t in v]), np.array([t[1] for t in v])) for k, v in tiles.items()}
    n_check = min(2000, args.fakes)
    print(f"making {args.fakes + 2 * n_check} fake printed crops ...", flush=True)
    fx = {k: make_fakes(tiles[k], n, args.seed * 10 + i)
          for i, (k, n) in enumerate((("train", args.fakes), ("val", n_check), ("test", n_check)))}

    sources = [(*tx["train"], 0.35, 0.5), (*fx["train"], 0.5, 0.0)]
    if args.real:
        sources.append((*load_real(args.real), 0.15, 0.5))
        print(f"real crops: {len(sources[-1][1])}")
    # Validation: half tiles, half fakes, so it can't improve on one by forgetting the other.
    n = min(len(tx["val"][1]), n_check)
    val = (to_input(np.concatenate([tx["val"][0][:n], fx["val"][0][:n]])),
           np.concatenate([tx["val"][1][:n], fx["val"][1][:n]]))

    model = keras.saving.load_model(args.base, compile=False)
    sets, board = {"tiles": tx["test"], "fakes": fx["test"]}, board_crops()
    old = score(model, sets, board, args.threshold)

    # Train every layer, but keep the batch-norm averages: each batch is a mix of
    # very different images, and changing them would upset the original tiles.
    backbone = model.layers[0]
    for layer in (*backbone.layers, *model.layers[1:]):
        layer.trainable = not isinstance(layer, keras.layers.BatchNormalization)
    total = args.epochs * args.steps
    lr = keras.optimizers.schedules.CosineDecay(args.lr / 10, total, warmup_target=args.lr,
                                                warmup_steps=max(1, total // 20))
    model.compile(keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    best = args.out / "mars_landmark_v3.keras"
    model.fit(batches(sources, args.batch, args.seed), steps_per_epoch=args.steps, epochs=args.epochs,
              validation_data=val, validation_batch_size=100, verbose=2,
              callbacks=[keras.callbacks.ModelCheckpoint(best, monitor="val_loss", save_best_only=True, verbose=1)])

    new = score(keras.saving.load_model(best, compile=False), sets, board, args.threshold)
    report(old, new, args.threshold)
    (args.out / "scores.json").write_text(json.dumps({"old": old, "new": new, "args": {
        k: str(v) for k, v in vars(args).items()}}, indent=1))
    print(f"\nsaved {best} and {args.out / 'scores.json'}")


if __name__ == "__main__":
    main()
