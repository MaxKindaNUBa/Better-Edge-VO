"""Tk window for choosing which RGB-D sequence(s) to run, when none is given on the command line.

Lists every sequence under <project>/datasets (a folder with rgb.txt + depth.txt: TUM or Bonn
layout). A click ticks / unticks a sequence, a click on TUM / BONN ticks the whole dataset, the
filter box narrows the list, Run starts on every ticked sequence. The last choice is remembered.

    python -m src.common.dataset_picker      (prints the choice)
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = PROJECT_ROOT / "datasets"
_LAST_CHOICE = PROJECT_ROOT / "output_videos" / ".last_sequence.json"


@dataclass
class SequenceInfo:
    path: Path
    dataset: str          # "tum", "bonn" (parent folder name)
    frames: int           # colour frames listed in rgb.txt
    duration_s: float
    has_groundtruth: bool


def find_sequences(root: Path = DATASETS_DIR) -> list[SequenceInfo]:
    out = []
    for rgb_txt in sorted(root.rglob("rgb.txt")):
        d = rgb_txt.parent
        if (d / "depth.txt").exists():
            t = [float(l.split()[0]) for l in rgb_txt.read_text().splitlines() if l.strip() and l[0] != "#"]
            out.append(SequenceInfo(d, d.relative_to(root).parts[0] if d.parent != root else "-", len(t),
                                    t[-1] - t[0] if len(t) > 1 else 0.0, (d / "groundtruth.txt").exists()))
    return out


def pick_sequences(title: str, root: Path = DATASETS_DIR) -> list[Path]:
    """Block until the user presses Run; the ticked sequences in list order (empty = cancelled)."""
    import tkinter as tk
    from tkinter import ttk

    seqs = find_sequences(root)
    if not seqs:
        raise FileNotFoundError(f"No sequences (folders with rgb.txt + depth.txt) under {root}")
    try:
        last = set(json.loads(_LAST_CHOICE.read_text()))
    except Exception:
        last = set()
    ticked = {s.path for s in seqs if str(s.path) in last}
    chosen: list[Path] = []

    win = tk.Tk()
    win.title(title)
    win.geometry("820x560")
    ttk.Label(win, text=f"{title}   ({len(seqs)} sequences; click to tick, click TUM / BONN for all)",
              font=("TkDefaultFont", 11, "bold")).pack(anchor="w", padx=12, pady=8)
    filt = tk.StringVar()
    entry = ttk.Entry(win, textvariable=filt)
    entry.pack(fill="x", padx=12)
    tree = ttk.Treeview(win, columns=("frames", "duration", "gt"), selectmode="none")
    for col, text, width in (("#0", "Sequence", 430), ("frames", "Frames", 90), ("duration", "Duration", 100),
                             ("gt", "Ground truth", 110)):
        tree.heading(col, text=text)
        tree.column(col, width=width, anchor="w" if col == "#0" else "center")
    tree.pack(fill="both", expand=True, padx=12, pady=8)
    members: dict[str, list[SequenceInfo]] = {}   # tree item -> the sequences it ticks

    def refresh():
        for iid, ss in members.items():
            on = all(s.path in ticked for s in ss)
            label = ss[0].path.name if len(ss) == 1 and tree.parent(iid) else f"{ss[0].dataset.upper()} ({len(ss)})"
            tree.item(iid, text=f"{'☑' if on else '☐'}  {label}")

    def populate(*_):
        tree.delete(*tree.get_children())
        members.clear()
        q = filt.get().lower().strip()
        groups: dict[str, str] = {}
        for s in seqs:
            if q and q not in str(s.path.relative_to(root)).lower():
                continue
            if s.dataset not in groups:
                groups[s.dataset] = tree.insert("", "end", open=True)
                members[groups[s.dataset]] = []
            members[groups[s.dataset]].append(s)
            iid = tree.insert(groups[s.dataset], "end", values=(s.frames, f"{s.duration_s:.0f} s",
                                                                "yes" if s.has_groundtruth else "no"))
            members[iid] = [s]
        refresh()

    def toggle(event):
        iid = tree.identify_row(event.y)
        if iid and "indicator" not in tree.identify_element(event.x, event.y):   # keep the expand arrow
            paths = {s.path for s in members[iid]}
            ticked.difference_update(paths) if paths <= ticked else ticked.update(paths)
            refresh()
            return "break"

    def run(_=None):
        chosen.extend(s.path for s in seqs if s.path in ticked)
        if chosen:
            win.destroy()

    def set_all(on: bool):
        shown = {s.path for ss in members.values() for s in ss}
        ticked.update(shown) if on else ticked.difference_update(shown)
        refresh()

    filt.trace_add("write", populate)
    tree.bind("<Button-1>", toggle)
    win.bind("<Return>", run)
    win.bind("<Escape>", lambda _: win.destroy())
    bar = ttk.Frame(win)
    bar.pack(fill="x", padx=12, pady=(0, 12))
    ttk.Button(bar, text="Select all shown", command=lambda: set_all(True)).pack(side="left")
    ttk.Button(bar, text="Clear shown", command=lambda: set_all(False)).pack(side="left", padx=6)
    ttk.Button(bar, text="Cancel", command=win.destroy).pack(side="right")
    ttk.Button(bar, text="Run", command=run).pack(side="right", padx=6)
    populate()
    entry.focus_set()
    win.mainloop()
    if chosen:
        try:
            _LAST_CHOICE.parent.mkdir(parents=True, exist_ok=True)
            _LAST_CHOICE.write_text(json.dumps([str(p) for p in chosen]))
        except OSError:
            pass
    return chosen


def sequences_from_args_or_gui(args: list[Path], title: str) -> list[Path]:
    """Command-line sequences if given, otherwise the selector window. Exits on cancel."""
    if args:
        return list(args)
    try:
        seqs = pick_sequences(title)
    except Exception as e:  # no display / no Tk
        sys.exit(f"Could not open the dataset selector ({e}); pass the sequence path(s) as arguments.")
    if not seqs:
        sys.exit("No sequence selected.")
    return seqs


if __name__ == "__main__":
    print(pick_sequences("Select RGB-D sequences"))
