"""Reading a compartmented canteen tray one cell at a time.

The tray head (mixed.py) scores the whole frame, so a four-compartment tray
comes back as "one dish on the plate".  Measured on the real tray this module
was built for (C:/Users/13561/Desktop/th.jpg): the 40-class multi-label head
named tomato_egg alone, and the canteen head answered "some dish outside the
list" with 0.99 -- one coarse answer for a tray that holds four dishes.

Cutting the frame into a fixed 2x2 grid and asking the canteen head about each
cell turns that into four answers: on the same photo the four cells come back
rice 0.88 / farmhouse_pork 0.74 (the shrimp, off-menu) / tomato_egg 0.45 / a
weak cell that stays off-menu.  The geometry is deliberately dumb -- a canteen
tray is a rectangle photographed roughly straight on, so quadrants line up with
the compartments -- and every cell keeps a small pad: a tight crop is what hurts
the head (1.6x zoom drops val top-1 88.3 -> 82.5, 2.2x to 68.5;
results/_zoom_eval.py), while 4 % pad is the setting that read synthetic 2x2
trays best (100 % cell top-1 over 200 cells, results/_tray_eval2.py).

This module holds only geometry and the assembly of scores; the forward passes
live in app.py so everything here stays testable on plain arrays.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from .classes_cn import CN_MENU_KCAL_PER_100G, CN_MENU_PORTION_G, CN_MENU_ZH
from .plate_classes import (
    PLATE_KCAL_PER_100G,
    PLATE_PORTION_G,
    PLATE_ZH,
)

#: a canteen tray: two rows of two compartments
TRAY_ROWS = 2
TRAY_COLS = 2
#: share of each cell dropped on every side (keeps the rib, drops the frame)
TRAY_PAD = 0.04
#: a cell whose best named dish scores below this is reported as "no idea"
TRAY_MIN_PROB = 0.30
#: the off-menu bucket wins a cell only when it clears this share
TRAY_OTHER_FLOOR = 0.35
#: alternates kept per cell for the "what is it really" picker
TRAY_ALTERNATIVES = 3

#: the canteen head names rice and rice is on every tray, so the tray tables are
#: the plate tables plus rice.  They stay out of plate_classes because the
#: 40-class tray checkpoint must keep exactly 40 output units.
TRAY_ZH: Dict[str, str] = {**PLATE_ZH, **CN_MENU_ZH}
TRAY_KCAL_PER_100G: Dict[str, float] = {**PLATE_KCAL_PER_100G, **CN_MENU_KCAL_PER_100G}
TRAY_PORTION_G: Dict[str, float] = {**PLATE_PORTION_G, **CN_MENU_PORTION_G}

CORNER_LABELS = {
    (0, 0): "左上格",
    (0, 1): "右上格",
    (1, 0): "左下格",
    (1, 1): "右下格",
}


def cell_boxes(width: int, height: int, rows: int = TRAY_ROWS,
               cols: int = TRAY_COLS, pad: float = TRAY_PAD) -> List[Dict]:
    """The crop of every compartment, in reading order (top row first)."""
    width, height = int(width), int(height)
    out: List[Dict] = []
    if width <= 0 or height <= 0:
        return out
    for r in range(rows):
        for c in range(cols):
            x0, x1 = c * width / cols, (c + 1) * width / cols
            y0, y1 = r * height / rows, (r + 1) * height / rows
            dx, dy = (x1 - x0) * pad, (y1 - y0) * pad
            box = (int(round(x0 + dx)), int(round(y0 + dy)),
                   int(round(x1 - dx)), int(round(y1 - dy)))
            # a zero-width crop would make PIL raise: keep one pixel of food
            box = (min(box[0], box[2] - 1), min(box[1], box[3] - 1), box[2], box[3])
            out.append({
                "row": r,
                "col": c,
                "cell": f"r{r}c{c}",
                "box": box,
                "corner": CORNER_LABELS.get((r, c), f"第 {r + 1} 行第 {c + 1} 格"),
            })
    return out


def read_cells(
    cell_probs: Sequence[np.ndarray],
    dish_names: Sequence[str],
    other_index: int | None = None,
    top_k: int = TRAY_ALTERNATIVES,
    min_prob: float = TRAY_MIN_PROB,
    other_floor: float = TRAY_OTHER_FLOOR,
    boxes: Sequence[Dict] | None = None,
) -> List[Dict]:
    """One reading per cell: its dish, its score, and what else it could be.

    ``dish_names`` are the named dishes only; ``other_index`` is the position of
    the catch-all bucket among the cells' scores (its own output unit, no name
    and no calories), so an unnamed dish is recognised as such instead of being
    forced onto the nearest named class.
    """
    names = list(dish_names)
    out: List[Dict] = []
    width = len(names) + (1 if other_index is not None else 0)
    for i, probs in enumerate(cell_probs):
        probs = np.asarray(probs, dtype=float).ravel()
        if probs.size not in (len(names), width):
            raise ValueError(f"got {probs.size} scores for {len(names)} named dishes")
        other = (float(probs[other_index])
                 if other_index is not None and probs.size > other_index else 0.0)
        ranked = [int(j) for j in np.argsort(-probs) if j != other_index][:max(int(top_k), 1)]
        best = ranked[0]
        top_prob = float(probs[best])
        alternatives = [{"class": names[j], "zh": TRAY_ZH.get(names[j], names[j]),
                         "prob": float(probs[j])} for j in ranked]
        # "not on the list" wins only when the bucket beats the best named dish:
        # otherwise every weak cell would report as off-menu
        off_menu = bool(other >= other_floor and other > top_prob)
        confident = (not off_menu) and top_prob >= min_prob
        row, col = i // TRAY_COLS, i % TRAY_COLS
        meta = dict(boxes[i]) if boxes and i < len(boxes) else {
            "row": row, "col": col, "cell": f"r{row}c{col}", "box": None,
            "corner": CORNER_LABELS.get((row, col), f"第 {i + 1} 格"),
        }
        meta.update({
            "class": None if off_menu else names[best],
            "zh": "清单外的菜" if off_menu else TRAY_ZH.get(names[best], names[best]),
            "prob": top_prob,
            "other_prob": other,
            "off_menu": off_menu,
            "confident": confident,
            "alternatives": alternatives,
        })
        out.append(meta)
    return out


def tray_parts(cells: Sequence[Dict], portion: str = "normal") -> List[Dict]:
    """The parts a tray reports: one per confident, named cell."""
    parts: List[Dict] = []
    for cell in cells:
        name = cell.get("class")
        if cell.get("off_menu") or not name or not cell.get("confident"):
            continue
        if name not in TRAY_KCAL_PER_100G:
            continue
        parts.append({
            "class": name,
            "zh": TRAY_ZH.get(name, name),
            "prob": float(cell["prob"]),
            "kcal_per_100g": TRAY_KCAL_PER_100G[name],
            "base_portion_g": TRAY_PORTION_G[name],
            "portion": portion,
            "grams": None,
            "cell": cell["cell"],
            "corner": cell["corner"],
        })
    return parts


def tray_note(cells: Sequence[Dict], parts: Sequence[Dict]) -> str:
    """One sentence that says what the tray reading did and did not see."""
    if not cells:
        return "没有读到格子：这张照片不是分格托盘，切回整盘模式再用多标签模型试试。"
    off = [c for c in cells if c.get("off_menu")]
    unsure = [c for c in cells if not c.get("off_menu") and not c.get("confident")]
    if not parts:
        return ("四个格子里没有一格给出足够确定的菜：可能是清单外的菜，也可能是光线或角度问题。"
                "换一个角度重拍，或在下面的格子里手动选菜。")
    note = (f"按 2×2 把托盘拆成四格逐格识别，认出 {len(parts)} 格；"
            "每一格的菜和克数都能改，总热量是各格区间之和。")
    extra = []
    if off:
        extra.append("、".join(c["corner"] for c in off) + " 判为清单外的菜")
    if unsure:
        extra.append("、".join(c["corner"] for c in unsure) + " 没把握，候选仅供参考")
    return note + ("；" + "；".join(extra) + "。" if extra else "")

