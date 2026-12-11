"""Gui for aiming the camera and teaching the board corners.

`pantilt keys --gui` and `pantilt teach --gui` opens a gui instead of the curses
screen, and `pantilt live --gui` adds the live classification to it. It has to
run where the camera is (the pi or through ssh with X forwarding).
"""

from __future__ import annotations

import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path

from .board_scan import STEPS, Corner, save_corners
from .config import Config
from .controller import PanTilt

CAPTION = ("Red box: the part of the picture the model judges.\n"
           "Green cross: where the camera points.")


SIDE_PX = 600  # room the text and buttons beside the picture need
# A fixed-width font so the readout's columns line up: Menlo on a Mac,
# DejaVu Sans Mono on Raspberry Pi OS (the window is drawn on the Pi, even over ssh -Y).
MONO = "Menlo" if sys.platform == "darwin" else "DejaVu Sans Mono"


def fonts(root) -> dict:
    """Font sizes for the side panel: a little smaller on short screens so nothing is cut off."""
    try:
        short = root.winfo_screenheight() < 900
    except Exception:
        short = False
    s = -2 if short else 0
    return {"head": ("Helvetica", 17 + s, "bold"), "group": ("Helvetica", 13 + s, "bold"),
            "mono": (MONO, 13 + s), "small": ("Helvetica", 12 + s)}


def keep_side_visible(root, side) -> None:
    """Stop the window being made smaller than its text and buttons need."""
    try:
        root.update_idletasks()
        w = min(side.winfo_reqwidth() + 320, root.winfo_screenwidth())
        h = min(side.winfo_reqheight() + 10, root.winfo_screenheight())
        root.minsize(w, h)
    except Exception:
        pass  # some window systems can't report sizes; the layout still works


class Picture:
    """The camera picture with the green cross and red box, filling its share of the window.

    It starts as large as the screen allows next to the side panel, then follows
    the window: maximise it and the picture grows, shrink it and it shrinks,
    always keeping the camera's shape. The side panel keeps its width, so its
    text is never cut off.
    """

    def __init__(self, tk, root, cfg, crop: float):
        self.aspect = cfg.camera.preview_width / cfg.camera.preview_height
        self.crop = crop
        try:
            room = root.winfo_screenwidth() - SIDE_PX - 40
            tall = root.winfo_screenheight() - 160
        except Exception:
            room, tall = 800, 600
        w = int(max(320, min(960, room, tall * self.aspect)))
        self.w, self.h = w, round(w / self.aspect)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(root, width=self.w, height=self.h, bg="black", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.image = self.canvas.create_image(0, 0, anchor="nw")
        self.marks = [self.canvas.create_line(0, 0, 0, 0, fill="#00ff78"),
                      self.canvas.create_line(0, 0, 0, 0, fill="#00ff78"),
                      self.canvas.create_rectangle(0, 0, 0, 0, outline="#ff4646", width=2)]
        # Bottom-left inset: the exact 224 x 224 grey image the Hailo-8 is given.
        self.inset_bg = self.canvas.create_rectangle(0, 0, 0, 0, fill="#000000", outline="#ff4646", width=2)
        self.inset = self.canvas.create_image(0, 0, anchor="sw")
        self.inset_text = self.canvas.create_text(0, 0, anchor="sw", fill="white",
                                                  text="Model input 224 x 224",
                                                  font=("Helvetica", 11, "bold"))
        self.canvas.bind("<Configure>", self._resized)
        tk.Label(root, text=CAPTION, font=("Helvetica", 12), justify="left").grid(
            row=1, column=0, sticky="w", padx=6, pady=(2, 6))
        self.size = (self.w, self.h, 0, 0)
        self._place()

    def _resized(self, event) -> None:
        self.w, self.h = max(event.width, 50), max(event.height, 50)
        self._place()

    def _place(self) -> None:
        """Fit the picture inside the canvas, centred, and move the cross and box with it."""
        w = min(self.w, round(self.h * self.aspect))
        h = round(w / self.aspect)
        ox, oy = (self.w - w) // 2, (self.h - h) // 2
        self.size = (w, h, ox, oy)
        cx, cy, b = ox + w / 2, oy + h / 2, self.crop * h / 2
        cross = 15
        c = self.canvas
        c.coords(self.image, ox, oy)
        c.coords(self.marks[0], cx - cross, cy, cx + cross, cy)
        c.coords(self.marks[1], cx, cy - cross, cx, cy + cross)
        c.coords(self.marks[2], cx - b, cy - b, cx + b, cy + b)
        # The inset: about a third of the picture's height, 224 px at most.
        self.inset_px = s = int(max(90, min(224, h * 0.36)))
        x0, y1 = ox + 10, oy + h - 10
        c.coords(self.inset, x0, y1)
        c.coords(self.inset_text, x0 + 4, y1 - s - 5)
        right = x0 + s + 3
        try:  # widen the dark backing if the label is wider than the picture
            right = max(right, c.bbox(self.inset_text)[2] + 5)
        except Exception:
            pass
        c.coords(self.inset_bg, x0 - 3, y1 - s - 24, right, y1 + 3)

    def show(self, tk, frame) -> None:
        from io import BytesIO

        from PIL import Image

        w, h, _, _ = self.size
        buf = BytesIO()
        Image.fromarray(frame[:, :, :3]).resize((w, h)).save(buf, "PPM")
        self.canvas.photo = tk.PhotoImage(data=buf.getvalue())  # kept so tkinter doesn't drop it
        self.canvas.itemconfig(self.image, image=self.canvas.photo)
        try:
            from .classify import preprocess

            small = preprocess(frame, crop=self.crop)[0]  # the array handed to the chip
            buf = BytesIO()
            Image.fromarray(small).resize((self.inset_px, self.inset_px), Image.NEAREST).save(buf, "PPM")
            self.canvas.inset_photo = tk.PhotoImage(data=buf.getvalue())
            self.canvas.itemconfig(self.inset, image=self.canvas.inset_photo)
        except Exception:
            pass  # the inset is a nice-to-have; never let it stop the picture
        for m in [*self.marks, self.inset_bg, self.inset, self.inset_text]:
            self.canvas.tag_raise(m)


class AimSession:
    """ Move, change step, mark / undo / revisit / save corners."""

    def __init__(self, pt, teach: bool, corners_file: str | Path, step: float = 2):
        self.pt = pt
        self.teach = teach
        self.corners_file = Path(corners_file)
        self.step_i = min(range(len(STEPS)), key=lambda i: abs(STEPS[i] - step))
        self.corners: list[Corner] = []
        self.msg = ""
        self.saved = False
        self.busy = False  # True while revisiting the marks

    @property
    def step(self) -> float:
        return STEPS[self.step_i]

    def move(self, pan_dir: int = 0, tilt_dir: int = 0) -> None:
        """One step in a direction: pan_dir +1 = right, tilt_dir +1 = up."""
        if self.busy:
            return
        self.msg = ""
        self.pt.nudge(dpan=pan_dir * self.step, dtilt=tilt_dir * self.step)

    def bigger_step(self) -> None:
        self.step_i = min(self.step_i + 1, len(STEPS) - 1)

    def smaller_step(self) -> None:
        self.step_i = max(self.step_i - 1, 0)

    def center(self) -> None:
        if not self.busy:
            self.pt.center()

    def release(self) -> None:
        self.pt.release()
        self.msg = "Released servos. The next move re-engages."

    def mark(self) -> None:
        if not self.teach or self.busy:
            return
        if len(self.corners) < 4:
            self.corners.append(self.pt.position)
            self.msg = f"marked corner {len(self.corners)}"
        else:
            self.msg = "Already have 4. Undo one if you want to change a corner."

    def undo(self) -> None:
        if self.teach and self.corners and not self.busy:
            self.corners.pop()
            self.msg = "Removed the last corner"

    def revisit(self) -> None:
        """Drive to each mark in turn so you can check it in the picture."""
        if self.teach and self.corners and not self.busy:
            self.busy = True
            threading.Thread(target=self._revisit_run, daemon=True).start()

    def _revisit_run(self, wait=time.sleep) -> None:
        try:
            for cp, ct in list(self.corners):
                self.pt.move_to(pan=cp, tilt=ct, ease=True)
                wait(1.5)
        finally:
            self.busy = False

    def save(self) -> bool:
        if not self.teach or self.busy:
            return False
        try:
            save_corners(self.corners_file, self.corners)
        except ValueError as e:
            self.msg = f"not saved: {e}"
            return False
        self.saved = True
        return True

    def status_text(self) -> str:
        p, t = self.pt.position
        lines = [f"Camera: pan {p:.1f}  tilt {t:.1f}  (step {self.step} deg)", ""]
        if self.teach:
            for i, (cp, ct) in enumerate(self.corners, 1):
                lines.append(f"corner {i}: {cp:6.1f} {ct:6.1f}")
            if len(self.corners) < 4:
                lines.append(f"aim at corner {len(self.corners) + 1} of 4, then Mark")
            else:
                lines.append("all 4 marked. Save or Undo the last")
            lines.append("")
        lines.append(self.msg)
        return "\n".join(lines)


def run_gui(cfg: Config, *, teach: bool, crop: float, corners_file: str | Path,
            step: float = 2, pt=None, camera=None, extra=None, on_tick=None,
            title: str | None = None, extra_actions=None, headline=None, controls=None) -> int:
    """Open the window. Pass pt / camera to reuse ones the caller already has open
    (`pantilt live` does, so the classifier keeps reading the same camera).
    extra() returns more text for the readout; on_tick() runs with every frame.
    extra_actions adds (label, keys, function) buttons, e.g. `fi`'s label key.
    headline() returns (text, colour) for a big line above the readout.
    controls is a list of (title, [(label, keys, function, is_on), ...]) rows of
    buttons; the one whose is_on() is true is shown pressed.
    """
    try:
        import tkinter as tk
    except ImportError:
        print("tkinter is missing.")
        return 1
    from .cli import _Camera

    try:
        root = tk.Tk()
    except tk.TclError as e:
        print(f"can't open a window ({e}). On the Pi, use its own monitor, or ssh -X on a remote machine.")
        return 1
    root.title(title or ("Teach the board corners" if teach else "Pan-tilt control"))
    own_camera = camera is None
    if own_camera:
        try:
            camera = _Camera(cfg, preview=False, port=None, status=None)
        except Exception as e:
            root.destroy()
            print(f"Couldn't start the camera: {e}")
            return 1

    with (PanTilt(cfg) if pt is None else nullcontext(pt)) as pt:
        pt.center(smooth=False)
        session = AimSession(pt, teach, corners_file, step)

        # The picture, with the green crosshair and the red box the model judges.
        pic = Picture(tk, root, cfg, crop)
        f = fonts(root)

        side = tk.Frame(root, padx=10, pady=10)
        side.grid(row=0, column=1, rowspan=2, sticky="n")
        big = None
        if headline:
            big = tk.Label(side, justify="left", anchor="w", font=f["head"],
                           wraplength=500, fg="white", bg="#555555", padx=8, pady=6)
            big.pack(fill="x", pady=(0, 8))
        readout = tk.Label(side, justify="left", anchor="nw", font=f["mono"],
                           width=54 if extra else 34, height=21 if extra else 8)
        readout.pack(anchor="w")

        def save():
            if session.save():
                root.destroy()

        # One table drives both the buttons and the keys. The first key shows on the button.
        actions = [
            ("Center", "c", session.center),
            ("Release servos", "r", session.release),
            ("Smaller step", "-_", session.smaller_step),
            ("Bigger step", "+=", session.bigger_step),
        ]
        if teach:
            actions += [
                ("Mark corner", "m ", session.mark),
                ("Undo last", "u", session.undo),
                ("Go to the marks", "g", session.revisit),
                ("Save and finish", "s", save),
            ]
        actions += list(extra_actions or [])
        actions.append(("Quit", "q", root.destroy))

        keys = {
            "Up": lambda: session.move(tilt_dir=+1), "Down": lambda: session.move(tilt_dir=-1),
            "Right": lambda: session.move(pan_dir=+1), "Left": lambda: session.move(pan_dir=-1),
            "Escape": root.destroy,
        }
        toggles = []  # (button, label, is_on) to show which setting is active
        for group, items in controls or []:
            tk.Label(side, text=group, font=f["group"], anchor="w").pack(
                fill="x", pady=(10, 2))
            row = tk.Frame(side)
            row.pack(fill="x")
            for label, chars, action, is_on in items:
                b = tk.Button(row, text=f"{label} ({chars[0]})", command=action)
                b.pack(side="left", padx=1)
                toggles.append((b, f"{label} ({chars[0]})", is_on))
                keys.update(dict.fromkeys(chars, action))

        tk.Label(side, text="Camera" if not teach else "Camera and corners",
                 font=f["group"], anchor="w").pack(fill="x", pady=(10, 2))
        grid = tk.Frame(side)
        grid.pack(fill="x")
        for i, (label, chars, action) in enumerate(actions):
            tk.Button(grid, text=f"{label} ({chars[0]})", command=action).grid(
                row=i // 3, column=i % 3, sticky="ew", padx=1, pady=1)
            keys.update(dict.fromkeys(chars, action))
        tk.Label(side, text="Arrow keys move the camera", fg="gray").pack(pady=(8, 0))
        keep_side_visible(root, side)

        def on_key(event):
            action = keys.get(event.keysym) or keys.get(event.char.lower())
            if action:
                action()

        root.bind("<Key>", on_key)
        root.focus_force()

        def tick():
            try:
                pic.show(tk, camera.grab())
            except Exception as e:
                session.msg = f"camera: {e}"
            text = session.status_text()
            try:
                if on_tick:
                    on_tick()
                if extra:
                    text = f"{extra()}\n\n{text}"
                if big is not None:
                    words, colour = headline()
                    big.config(text=words, bg=colour)
                for b, label, is_on in toggles:
                    on = bool(is_on())
                    b.config(text=("> " + label) if on else label, relief="sunken" if on else "raised")
            except Exception as e:  # e.g. the classifier thread died: stop, report it below
                failure.append(e)
                root.destroy()
                return
            readout.config(text=text)
            root.after(40, tick)

        failure: list = []
        tick()
        try:
            root.mainloop()
        finally:
            if own_camera:
                camera.close()
        if failure:
            raise failure[0]
        if teach:
            pt.center()

    if not teach:
        return 0
    if session.saved:
        print(f"saved {len(session.corners)} corners to {session.corners_file}")
        print("next: pantilt board-scan --crop 0.2 --dry-run")
        return 0
    print("quit without saving")
    return 1


def run_watch(cfg: Config, *, camera, crop: float, work, text, title: str,
              extra_actions=None) -> bool:
    """A window showing the camera while an automatic scan runs on its own.

    work(stop) runs in a background thread and moves the servos itself; the
    window only watches: the live picture with the crosshair and red box, and
    text() refreshed beside it. Closing the window, or Stop (q), sets `stop`,
    which the scan checks between moves. An exception from the scan (including
    the stop) is raised again here once the window has closed.

    Returns False, having started nothing, if no window can be opened.
    """
    try:
        import tkinter as tk
    except ImportError:
        print("tkinter is missing: sudo apt install python3-tk")
        return False
    try:
        root = tk.Tk()
    except tk.TclError as e:
        print(f"can't open a window ({e}). On the Pi, use its own monitor, or ssh -Y from a Mac.")
        return False
    root.title(title)

    pic = Picture(tk, root, cfg, crop)

    side = tk.Frame(root, padx=10, pady=10)
    side.grid(row=0, column=1, rowspan=2, sticky="n")
    readout = tk.Label(side, justify="left", anchor="nw", font=fonts(root)["mono"], width=56)
    readout.pack(anchor="w")

    stop = threading.Event()
    failure: list = []
    state = {"done": False}

    def run():
        try:
            work(stop)
        except BaseException as e:  # the stop arrives as KeyboardInterrupt
            failure.append(e)
        finally:
            state["done"] = True

    def close():
        stop.set()
        root.destroy()

    keys = {"Escape": close}
    for label, chars, action in list(extra_actions or []) + [("Stop and close", "q", close)]:
        tk.Button(side, text=f"{label} ({chars[0]})", command=action).pack(fill="x", pady=1)
        keys.update(dict.fromkeys(chars, action))
    root.bind("<Key>", lambda e: (keys.get(e.keysym) or keys.get(e.char.lower()) or (lambda: None))())
    keep_side_visible(root, side)
    root.protocol("WM_DELETE_WINDOW", close)
    root.focus_force()

    def tick():
        msg = ""
        try:
            pic.show(tk, camera.grab())
        except Exception as e:
            msg = f"camera: {e}"
        body = text()
        if state["done"]:
            body += "\n\nFINISHED - close the window (q) for the full report."
            root.title(f"{title} - finished")
        readout.config(text=f"{body}\n{msg}".rstrip())
        root.after(80, tick)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    tick()
    try:
        root.mainloop()
    finally:
        stop.set()
        if worker.is_alive():
            print("stopping the scan after its current step...")
        worker.join()
    if failure:
        raise failure[0]
    return True
