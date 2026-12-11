"""`pantilt demo`: one window that runs the whole demo, step by step.

Each button starts one of the tested commands (teach, live, board-scan, fi) in
its own window, with the settings chosen here. Only one runs at a time, because
only one program can use the Hailo-8 chip at once. Close that window (q) to come
back here; its report prints in the terminal as usual.
"""

from __future__ import annotations

import signal
import subprocess
import sys
from pathlib import Path

MODELS = {
    "new": ("Retrained model", "models/mars_landmark_v3.hef"),
    "old": ("Original model", "models/mars_landmark.hef"),
}
FAULT_MODES = {"input": "Camera image", "output": "Chip's answer"}
BITS = (1, 2, 4, 8, 64, 512)

# (title, what the audience will see, which settings it uses)
STEPS = [
    ("Teach the board corners",
     "Aim the cross at each outer corner of the board, Mark it, then Save.", ()),
    ("Check the board edges",
     "Visits the 4 outermost squares. Watch them in the browser view.", ()),
    ("Live classification",
     "Aim by hand with the arrow keys and see what the model thinks.", ("model",)),
    ("Board scan",
     "The camera searches the whole board and photographs every crater.", ("model",)),
    ("Fault injection, live",
     "Flip bits going into or out of the chip and watch the answer break.",
     ("model",)),
    ("Board scan with faults",
     "The full search again, with the faults chosen below switched on.", ("model", "faults")),
]


def step_args(i: int, model: str, crop: float, fault_mode: str, fault_bits: int) -> list[str]:
    """The pantilt command line for step i (0-based) with the chosen settings."""
    hef = ["--hef", MODELS[model][1]]
    c = ["--crop", f"{crop:g}"]
    return [
        ["teach", *c, "--gui"],
        ["board-scan", *c, "--trace-edges", "--hold", "3"],
        ["live", *c, *hef, "--gui"],
        ["board-scan", *c, *hef, "--gui"],
        ["fi", *c, *hef, "--fault", "output", "--fault-bits", "1", "--gui"],
        ["board-scan", *c, *hef, "--fault", fault_mode, "--fault-bits", str(fault_bits), "--gui"],
    ][i]


def full_command(args: list[str], config: str | None = None) -> list[str]:
    return [sys.executable, "-m", "pantilt", *(["--config", config] if config else []), *args]


def cmd_demo(args, cfg) -> int:
    try:
        import tkinter as tk
    except ImportError:
        print("tkinter is missing: sudo apt install python3-tk")
        return 1
    try:
        root = tk.Tk()
    except tk.TclError as e:
        print(f"can't open a window ({e}). Use ssh -Y from a Mac with XQuartz open.")
        return 1

    crop = args.crop if args.crop is not None else cfg.model.crop
    here = Path(__file__).resolve().parent.parent
    state = {"model": "new", "mode": "output", "bits": 8, "child": None, "step": None}
    root.title("Crater-Detection Orbiter: demo")

    H1, H2, BODY = ("Helvetica", 20, "bold"), ("Helvetica", 14, "bold"), ("Helvetica", 13)
    tk.Label(root, text="Crater-Detection Orbiter", font=H1).pack(anchor="w", padx=14, pady=(12, 0))
    tk.Label(root, font=BODY, fg="#444444", justify="left",
             text="A Raspberry Pi 5 with a Hailo-8 chip finds craters on a board of Mars images.\n"
                  "Run the steps in order. Each opens its own window: close it (q) to come back.").pack(
        anchor="w", padx=14, pady=(2, 10))

    toggles = []  # (button, label, is_on)

    def option_row(parent, title, items):
        tk.Label(parent, text=title, font=H2).pack(anchor="w", pady=(8, 2))
        row = tk.Frame(parent)
        row.pack(anchor="w")
        for label, action, is_on in items:
            b = tk.Button(row, text=label, font=BODY, command=action)
            b.pack(side="left", padx=2)
            toggles.append((b, label, is_on))

    settings = tk.Frame(root, padx=14)
    settings.pack(fill="x")
    option_row(settings, "Model", [
        (name, lambda k=k: state.update(model=k), lambda k=k: state["model"] == k)
        for k, (name, _) in MODELS.items()])

    steps = tk.Frame(root, padx=14, pady=8)
    steps.pack(fill="x")
    start_buttons = []

    def start(i):
        if state["child"] is not None:
            return
        cmd = full_command(step_args(i, state["model"], crop, state["mode"], state["bits"]),
                           getattr(args, "config", None))
        print("\n$ " + " ".join(cmd[1:]))
        state["child"], state["step"] = subprocess.Popen(cmd, cwd=here), i

    for i, (title, blurb, _) in enumerate(STEPS):
        row = tk.Frame(steps, pady=3)
        row.pack(fill="x")
        b = tk.Button(row, text=f"{i + 1}. {title}", font=H2, width=26, anchor="w",
                      command=lambda i=i: start(i))
        b.pack(side="left")
        start_buttons.append(b)
        tk.Label(row, text=blurb, font=BODY, justify="left", anchor="w", wraplength=520).pack(
            side="left", padx=10)

    faults = tk.Frame(root, padx=14)
    faults.pack(fill="x")
    option_row(faults, "Faults for step 6: where they go", [
        (name, lambda k=k: state.update(mode=k), lambda k=k: state["mode"] == k)
        for k, name in FAULT_MODES.items()])
    option_row(faults, "Faults for step 6: bits flipped per image", [
        (str(n), lambda n=n: state.update(bits=n), lambda n=n: state["bits"] == n) for n in BITS])

    bottom = tk.Frame(root, padx=14, pady=12)
    bottom.pack(fill="x")
    status = tk.Label(bottom, font=H2, anchor="w", justify="left")
    status.pack(side="left")

    def stop():
        child = state["child"]
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGINT)  # lets it close the chip and print its report

    tk.Button(bottom, text="Stop the running step", font=BODY, command=stop).pack(side="right")

    def tick():
        child = state["child"]
        if child is not None and child.poll() is not None:
            state["child"] = None
        running = state["child"] is not None
        if running:
            status.config(text=f"Running: {state['step'] + 1}. {STEPS[state['step']][0]}",
                          fg="#c0392b")
        else:
            status.config(text="Ready: pick a step", fg="#1e8449")
        for b in start_buttons:
            b.config(state="disabled" if running else "normal")
        for b, label, is_on in toggles:
            on = bool(is_on())
            b.config(text=("> " + label) if on else label, relief="sunken" if on else "raised")
        root.after(300, tick)

    def close():
        stop()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", close)
    tick()
    root.mainloop()
    return 0
