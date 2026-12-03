"""Turn the trained model into the files the Hailo compiler needs. CPU is enough.

    python3 -m venv ~/export && source ~/export/bin/activate
    pip install tensorflow pillow opencv-python-headless
    python3 training/export_hailo.py --model ~/crater_run/mars_landmark_v3.keras \\
        --repo ~/mars --out ~/crater_run/hailo

Use a separate venv from the training one and from the Hailo one.

Writes mars_landmark_v3.tflite (float), calib_set.npy (raw 0-255 images, half tiles
and half fake printed crops) and mars_landmark.alls (puts the [-1, 1] scaling on the
chip, as in Reem's build). It then prints the three Hailo commands to run.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

ALLS = "normalization1 = normalization([127.5, 127.5, 127.5], [127.5, 127.5, 127.5])\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--repo", type=Path, required=True, help="Reem's repo (for the calibration images)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--real", type=Path, help="real Pi crops, if you trained with them")
    p.add_argument("--calib", type=int, default=1024, help="calibration images")
    args = p.parse_args()

    from train import load_real, make_fakes, read, split, to_input

    os.environ["KERAS_BACKEND"] = "tensorflow"
    import keras
    import tensorflow as tf

    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    tiles = split(args.repo, 0)["train"]  # never calibrate on the test images
    parts = [make_fakes(tiles, args.calib // 2, 999)[0]]
    if args.real:
        real = load_real(args.real)[0]
        parts.append(real[rng.permutation(len(real))[:args.calib // 8]])
    n = args.calib - sum(map(len, parts))
    parts.append(np.stack([read(tiles[i][0]) for i in rng.permutation(len(tiles))[:n]]))
    calib = rng.permutation(np.concatenate(parts))
    np.save(args.out / "calib_set.npy", np.repeat(calib[..., None].astype(np.float32), 3, axis=-1))
    (args.out / "mars_landmark.alls").write_text(ALLS)

    # Same route as Reem: Keras -> SavedModel -> float TFLite, no quantization here.
    model = keras.saving.load_model(args.model, compile=False)
    model.export(args.out / "savedmodel")
    tflite = tf.lite.TFLiteConverter.from_saved_model(str(args.out / "savedmodel")).convert()
    (args.out / "mars_landmark_v3.tflite").write_bytes(tflite)

    # The converted model must give the same answers as the trained one.
    it = tf.lite.Interpreter(model_content=tflite)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    x, got = to_input(calib[:64]), []
    for k in range(len(x)):
        it.set_tensor(i["index"], x[k:k + 1])
        it.invoke()
        got.append(it.get_tensor(o["index"])[0])
    diff = float(np.abs(np.array(got) - np.asarray(model.predict_on_batch(x))).max())
    print(f"\nlargest difference between Keras and TFLite scores: {diff:.6f}")
    if diff > 1e-3:
        raise SystemExit("the converted model does not match - don't compile it")

    print(f"""saved to {args.out}. In that folder, in the Hailo venv, run:
  hailo parser tf mars_landmark_v3.tflite --hw-arch hailo8 --har-path mars_landmark.har
  hailo optimize mars_landmark.har --hw-arch hailo8 --calib-set-path calib_set.npy --model-script mars_landmark.alls --output-har-path mars_landmark_quant.har
  hailo compiler mars_landmark_quant.har --hw-arch hailo8""")


if __name__ == "__main__":
    main()
