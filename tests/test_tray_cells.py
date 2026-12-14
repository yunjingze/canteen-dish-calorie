"""The tray tab reads a compartmented canteen tray one cell at a time.

A four-compartment tray photographed whole is one dish to the multi-label head
(measured on the real tray: tomato_egg 0.79 and nothing else), so the tray view
cuts the frame into a fixed 2x2 grid and asks the canteen head about each cell.
These tests pin the pure geometry/scoring contract in foodcls/tray.py and the
endpoint contract in app.py (the model-side evidence lives in results/).
"""
from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from foodcls import app as A  # noqa: E402
from foodcls.classes_cn import CN_MENU_NAMES, CN_MENU_ZH  # noqa: E402
from foodcls.tray import (  # noqa: E402
    TRAY_MIN_PROB,
    TRAY_OTHER_FLOOR,
    TRAY_ZH,
    cell_boxes,
    read_cells,
    tray_note,
    tray_parts,
)

NAMES = [n for n in CN_MENU_NAMES]
OTHER = len(NAMES)  # 21 named dishes + the off-menu bucket = 22 units


def scores(hits):
    """Softmax-free scores over 22 units: 21 named dishes then other_cn."""
    p = np.full(OTHER + 1, 0.004, dtype=np.float64)
    for slug, score in hits.items():
        p[OTHER if slug in ("other_cn", "other") else NAMES.index(slug)] = score
    return p


class CellBoxesTest(unittest.TestCase):
    def test_four_cells_in_reading_order(self):
        boxes = cell_boxes(400, 300)
        self.assertEqual([b["cell"] for b in boxes], ["r0c0", "r0c1", "r1c0", "r1c1"])
        self.assertEqual(boxes[0]["corner"], "左上格")
        self.assertEqual(boxes[3]["corner"], "右下格")

    def test_cells_keep_a_pad_and_do_not_overlap(self):
        boxes = cell_boxes(400, 300, pad=0.04)
        x0, y0, x1, y1 = boxes[0]["box"]
        self.assertGreater(x0, 0)
        self.assertGreater(y0, 0)
        self.assertLess(x1, 200)          # the rib between columns stays out
        self.assertLess(y1, 150)
        # every cell is a real crop: no zero-width or inverted box
        for b in boxes:
            bx0, by0, bx1, by1 = b["box"]
            self.assertLess(bx0, bx1)
            self.assertLess(by0, by1)

    def test_degenerate_sizes_do_not_raise(self):
        self.assertEqual(cell_boxes(0, 0), [])
        for b in cell_boxes(3, 3):
            self.assertLess(b["box"][0], b["box"][2])


class ReadCellsTest(unittest.TestCase):
    def test_named_dish_above_the_floor_is_confident(self):
        cells = read_cells([scores({"rice": 0.9})], NAMES, other_index=OTHER)
        self.assertEqual(cells[0]["class"], "rice")
        self.assertTrue(cells[0]["confident"])
        self.assertFalse(cells[0]["off_menu"])
        self.assertEqual(cells[0]["zh"], CN_MENU_ZH["rice"])

    def test_off_menu_bucket_claims_a_cell_only_above_its_floor(self):
        weak = read_cells([scores({"other_cn": 0.2, "rice": 0.5})], NAMES, other_index=OTHER)
        self.assertFalse(weak[0]["off_menu"])
        strong = read_cells([scores({"other_cn": 0.8, "rice": 0.5})], NAMES, other_index=OTHER)
        self.assertTrue(strong[0]["off_menu"])
        self.assertEqual(strong[0]["class"], None)
        self.assertEqual(strong[0]["zh"], "清单外的菜")

    def test_a_cell_below_the_min_prob_is_not_confident(self):
        cells = read_cells([scores({"rice": TRAY_MIN_PROB - 0.01})], NAMES, other_index=OTHER)
        self.assertFalse(cells[0]["confident"])

    def test_alternatives_never_include_the_bucket(self):
        cells = read_cells([scores({"other_cn": 0.9, "rice": 0.4, "tomato_egg": 0.2})],
                          NAMES, other_index=OTHER)
        alts = [a["class"] for a in cells[0]["alternatives"]]
        self.assertNotIn("other_cn", alts)
        self.assertEqual(alts[0], "rice")

    def test_wrong_score_vector_is_refused(self):
        with self.assertRaises(ValueError):
            read_cells([np.zeros(5)], NAMES, other_index=OTHER)


class TrayPartsTest(unittest.TestCase):
    def test_one_part_per_confident_cell(self):
        cells = read_cells([scores({"rice": 0.9}), scores({"other_cn": 0.8}),
                            scores({"tomato_egg": 0.7}), scores({"baozi": 0.1})],
                           NAMES, other_index=OTHER)
        parts = tray_parts(cells)
        self.assertEqual([p["class"] for p in parts], ["rice", "tomato_egg"])
        self.assertEqual(parts[0]["cell"], "r0c0")
        self.assertEqual(parts[1]["corner"], "左下格")

    def test_note_says_how_many_cells_were_named(self):
        cells = read_cells([scores({"rice": 0.9}), scores({"other_cn": 0.8}),
                            scores({"tomato_egg": 0.7}), scores({"baozi": 0.1})],
                           NAMES, other_index=OTHER)
        note = tray_note(cells, tray_parts(cells))
        self.assertIn("2 格", note)
        self.assertIn("右上格", note)          # the off-menu cell is called out
        self.assertIn("右下格", note)          # and so is the unsure one


class TrayEndpointTest(unittest.TestCase):
    """Only the canteen head is loaded: the tray tab must not need the others."""

    def setUp(self):
        self.saved = {k: A._state.get(k) for k in
                      ("cn_names", "cn_other_index", "cn_temperature")}
        A._state["cn_names"] = list(NAMES)
        A._state["cn_other_index"] = OTHER
        A._state["cn_temperature"] = 1.0

    def tearDown(self):
        for k, v in self.saved.items():
            if v is None:
                A._state.pop(k, None)
            else:
                A._state[k] = v

    def test_packaging_scope_is_unknown_without_the_single_dish_head(self):
        img = A.Image.new("RGB", (64, 64), (120, 120, 120))
        self.assertEqual(A._packaging_scope(img), {"in_scope": None,
                                                   "reason": "no single-dish head loaded"})

    def test_total_accepts_rice_and_the_canteen_dishes(self):
        body = {"parts": [
            {"class": "rice", "prob": 0.9, "portion": "normal", "cell": "r0c0", "corner": "左上格"},
            {"class": "tomato_egg", "prob": 0.8, "portion": "normal", "cell": "r1c0", "corner": "左下格"},
        ]}
        out = asyncio.run(A.tray_total(body))
        self.assertEqual([r["class"] for r in out["parts"]], ["rice", "tomato_egg"])
        self.assertGreater(out["total"]["kcal_point"], 0)
        self.assertIn("r0c0", out["parts"][0]["cell"])

    def test_total_refuses_an_empty_or_foreign_list(self):
        out = asyncio.run(A.tray_total({"parts": [{"class": "hamburger"}]}))
        self.assertEqual(out.status_code, 400)
        out = asyncio.run(A.tray_total({"parts": "nope"}))
        self.assertEqual(out.status_code, 400)

    def test_health_reports_the_tray_tab(self):
        from fastapi.testclient import TestClient
        body = TestClient(A.app).get("/api/health").json()
        self.assertIn("tray_min_prob", body)
        self.assertEqual(body["tray_min_prob"], TRAY_MIN_PROB)
        self.assertEqual(body["tray_other_floor"], TRAY_OTHER_FLOOR)
        self.assertEqual(body["tray_rows"], 2)
        self.assertEqual(body["tray_classes"], len(TRAY_ZH))

    def test_payload_carries_the_cells_and_the_plate(self):
        boxes = cell_boxes(400, 300)
        probs = np.stack([scores({"rice": 0.9}), scores({"other_cn": 0.8}),
                          scores({"tomato_egg": 0.7}), scores({"baozi": 0.1})])
        out = A.tray_payload(boxes, probs, source="unit-test")
        self.assertEqual(out["mode"], "tray")
        self.assertEqual(len(out["cells"]), 4)
        self.assertEqual([p["class"] for p in out["parts"]], ["rice", "tomato_egg"])
        self.assertEqual(out["parts"][0]["cuisine"], "canteen")
        self.assertGreater(out["plate"]["total"]["kcal_low"], 0)
        self.assertIn("2×2", out["note"])


if __name__ == "__main__":
    unittest.main()
