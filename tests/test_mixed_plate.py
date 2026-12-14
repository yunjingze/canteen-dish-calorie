"""The tray head now spans both menus: 20 western dishes + 20 canteen dishes.

The 40-class multi-label checkpoint must load next to the old 20-class one, and
the parts it reports must carry the right Chinese names, the right calorie
table and a cuisine tag, so one plate can mix a stir fry with fries.  These
tests pin that contract on the app side (the trainer/eval side lives in
scripts/train_mixed.py).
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
from foodcls.classes import CLASS_NAMES, KCAL_PER_100G, PORTION_G, ZH_LABELS  # noqa: E402
from foodcls.classes_cn import CN_CLASS_NAMES  # noqa: E402
from foodcls.plate_classes import (  # noqa: E402
    MENU_CLASS_NAMES,
    MENU_KCAL_PER_100G,
    MENU_PORTION_G,
    MENU_ZH,
    PLATE_CLASS_NAMES,
    PLATE_KCAL_PER_100G,
    PLATE_PORTION_G,
    PLATE_ZH,
)

OFFSET = len(CLASS_NAMES)


def plate_state(names):
    """Install the tables load_mixed_model() would have installed."""
    if names == list(CLASS_NAMES):
        zh, kcal, grams = ZH_LABELS, KCAL_PER_100G, PORTION_G
    elif names == list(MENU_CLASS_NAMES):
        zh, kcal, grams = MENU_ZH, MENU_KCAL_PER_100G, MENU_PORTION_G
    else:
        zh, kcal, grams = PLATE_ZH, PLATE_KCAL_PER_100G, PLATE_PORTION_G
    return {
        "mixed_names": list(names),
        "mixed_zh": zh,
        "mixed_kcal": kcal,
        "mixed_portion": grams,
        "mixed_threshold": 0.5,
        "mixed_class_thresholds": {},
    }


def menu(hits):
    """Sigmoid scores over the 41-unit head (40 dishes plus rice)."""
    p = np.full(len(MENU_CLASS_NAMES), 0.02, dtype=np.float64)
    for slug, score in hits.items():
        p[MENU_CLASS_NAMES.index(slug)] = score
    return p


class _State:
    """Swap a handful of _state keys for the duration of one test."""

    KEYS = ("mixed_names", "mixed_zh", "mixed_kcal", "mixed_portion",
            "mixed_threshold", "mixed_class_thresholds")

    def __init__(self, names):
        self.new = plate_state(names)

    def __enter__(self):
        self.saved = {k: A._state.get(k) for k in self.KEYS}
        A._state.update(self.new)
        return A._state

    def __exit__(self, *exc):
        for k in self.KEYS:
            if self.saved[k] is None:
                A._state.pop(k, None)
            else:
                A._state[k] = self.saved[k]
        return False


def tray(hits):
    """Sigmoid scores over 40 units; ``hits`` maps class slug -> score."""
    p = np.full(len(PLATE_CLASS_NAMES), 0.02, dtype=np.float64)
    for slug, score in hits.items():
        p[PLATE_CLASS_NAMES.index(slug)] = score
    return p


class MixedTablesTest(unittest.TestCase):
    def test_twenty_class_checkpoint_keeps_the_old_tables(self):
        names, zh, kcal, grams = A._mixed_tables({"class_names": list(CLASS_NAMES)})
        self.assertEqual(names, list(CLASS_NAMES))
        self.assertIs(zh, ZH_LABELS)
        self.assertIs(kcal, KCAL_PER_100G)
        self.assertIs(grams, PORTION_G)

    def test_forty_class_checkpoint_uses_the_bilingual_tables(self):
        names, zh, kcal, grams = A._mixed_tables({"class_names": list(PLATE_CLASS_NAMES)})
        self.assertEqual(len(names), 40)
        self.assertEqual(names[OFFSET], CN_CLASS_NAMES[0])
        self.assertIs(zh, PLATE_ZH)
        self.assertIs(kcal, PLATE_KCAL_PER_100G)
        self.assertIn(CN_CLASS_NAMES[0], kcal)

    def test_the_menu_checkpoint_adds_rice_to_the_bilingual_tables(self):
        names, zh, kcal, grams = A._mixed_tables({"class_names": list(MENU_CLASS_NAMES)})
        self.assertEqual(len(names), 41)
        self.assertEqual(names, list(MENU_CLASS_NAMES))
        # the first 40 units are identical, so one loader serves both heads
        self.assertEqual(names[:OFFSET], list(CLASS_NAMES))
        self.assertIs(zh, MENU_ZH)
        self.assertIs(kcal, MENU_KCAL_PER_100G)
        self.assertIn("rice", kcal)

    def test_a_renamed_class_list_is_refused(self):
        names = list(PLATE_CLASS_NAMES)
        names[-1] = "not_a_dish"
        with self.assertRaises(RuntimeError) as ctx:
            A._mixed_tables({"class_names": names})
        self.assertIn("refusing to load", str(ctx.exception))


class MixedPayloadTest(unittest.TestCase):
    def test_canteen_dish_is_named_and_counted(self):
        cn_slug = CN_CLASS_NAMES[0]
        # if the first dish is also a western slug this test is meaningless
        self.assertNotIn(cn_slug, CLASS_NAMES)
        with _State(PLATE_CLASS_NAMES):
            out = A.mixed_payload(tray({cn_slug: 0.93, "french_fries": 0.71}), source="unit-test")
        classes = [p["class"] for p in out["parts"]]
        self.assertEqual(classes[0], cn_slug)
        canteen = out["parts"][0]
        self.assertEqual(canteen["cuisine"], "canteen")
        self.assertEqual(canteen["zh"], PLATE_ZH[cn_slug])
        self.assertEqual(out["parts"][1]["cuisine"], "western")
        rows = {r["class"]: r for r in out["plate"]["parts"]}
        self.assertIn(cn_slug, rows)
        self.assertAlmostEqual(rows[cn_slug]["kcal_per_100g"], PLATE_KCAL_PER_100G[cn_slug])
        self.assertGreater(out["plate"]["total"]["kcal_point"], 0)
        self.assertIn("中西混搭", out["note"])

    def test_canteen_only_tray_gets_the_canteen_note(self):
        with _State(PLATE_CLASS_NAMES):
            out = A.mixed_payload(tray({CN_CLASS_NAMES[1]: 0.9}), source="unit-test")
        self.assertEqual([p["cuisine"] for p in out["parts"]], ["canteen"])
        self.assertIn("食堂托盘", out["note"])

    def test_twenty_class_payload_is_unchanged(self):
        p = np.full(len(CLASS_NAMES), 0.02)
        p[CLASS_NAMES.index("pizza")] = 0.9
        with _State(CLASS_NAMES):
            out = A.mixed_payload(p, source="unit-test")
        self.assertEqual([x["class"] for x in out["parts"]], ["pizza"])
        self.assertEqual(out["parts"][0]["zh"], ZH_LABELS["pizza"])
        self.assertNotIn("中西混搭", out["note"])


class MixedMenuPayloadTest(unittest.TestCase):
    """The 41st unit: rice, the one dish every canteen tray carries."""

    def test_rice_is_tagged_canteen_and_counted(self):
        with _State(MENU_CLASS_NAMES):
            out = A.mixed_payload(menu({"rice": 0.93, "tomato_egg": 0.81}),
                                  source="unit-test")
        classes = [p["class"] for p in out["parts"]]
        self.assertEqual(set(classes), {"rice", "tomato_egg"})
        self.assertEqual([p["cuisine"] for p in out["parts"]], ["canteen", "canteen"])
        self.assertEqual(out["parts"][0]["zh"], MENU_ZH["rice"])
        self.assertIn("食堂托盘", out["note"])

    def test_a_four_cell_tray_can_report_four_parts(self):
        hits = {"rice": 0.93, "tomato_egg": 0.88, "french_fries": 0.84,
                "chicken_wings": 0.79}
        with _State(MENU_CLASS_NAMES):
            out = A.mixed_payload(menu(hits), source="unit-test")
        self.assertEqual(len(out["parts"]), 4)
        self.assertEqual(out["max_parts"], 4)
        self.assertEqual(len(out["plate"]["parts"]), 4)


class MixedTotalEndpointTest(unittest.TestCase):
    def test_total_accepts_a_canteen_slug(self):
        cn_slug = CN_CLASS_NAMES[2]
        body = {"parts": [{"class": cn_slug, "prob": 0.9, "portion": "normal"}]}
        with _State(PLATE_CLASS_NAMES):
            out = asyncio.run(A.mixed_total(body))
        self.assertEqual(out["parts"][0]["class"], cn_slug)
        self.assertGreater(out["total"]["kcal_point"], 0)

    def test_total_still_accepts_western_slugs(self):
        body = {"parts": [{"class": "french_fries", "prob": 0.8}]}
        with _State(PLATE_CLASS_NAMES):
            out = asyncio.run(A.mixed_total(body))
        self.assertEqual(out["parts"][0]["class"], "french_fries")

    def test_total_accepts_rice_on_the_menu_head(self):
        body = {"parts": [{"class": "rice", "prob": 0.9, "portion": "normal"}]}
        with _State(MENU_CLASS_NAMES):
            out = asyncio.run(A.mixed_total(body))
        self.assertEqual(out["parts"][0]["class"], "rice")
        self.assertGreater(out["total"]["kcal_point"], 0)

    def test_health_reports_the_bilingual_head(self):
        from fastapi.testclient import TestClient
        with _State(PLATE_CLASS_NAMES):
            body = TestClient(A.app).get("/api/health").json()
        self.assertEqual(body["mixed_classes"], 40)
        self.assertEqual(body["mixed_canteen_classes"], 20)
        with _State(MENU_CLASS_NAMES):
            menu_body = TestClient(A.app).get("/api/health").json()
        self.assertEqual(menu_body["mixed_classes"], 41)
        self.assertEqual(menu_body["mixed_canteen_classes"], 21)


class CellMergeTest(unittest.TestCase):
    """The 2x2 compartments only speak when both readings see several dishes."""

    def _cells(self, tops):
        """Four cell score rows whose top answers are ``tops``."""
        rows = []
        for slug, score in tops:
            row = menu({slug: score})
            rows.append(row)
        return rows

    def test_one_array_still_reads_only_the_frame(self):
        hits = {"rice": 0.93, "tomato_egg": 0.81}
        with _State(MENU_CLASS_NAMES):
            out = A.mixed_payload(menu(hits), source="unit-test")
        self.assertFalse(out["cell_merge"])
        self.assertEqual({p["class"] for p in out["parts"]}, set(hits))

    def test_cells_take_over_when_both_readings_see_two_dishes(self):
        whole = menu({"tomato_egg": 0.97, "braised_chicken": 0.66})
        cells = self._cells([("rice", 0.95), ("pepper_pork", 0.80),
                            ("braised_chicken", 0.40), ("di_san_xian", 0.35)])
        with _State(MENU_CLASS_NAMES):
            out = A.mixed_payload(whole, source="unit-test", cell_probs=cells)
        self.assertTrue(out["cell_merge"])
        classes = [p["class"] for p in out["parts"]]
        self.assertIn("rice", classes)
        self.assertIn("pepper_pork", classes)
        self.assertIn("tomato_egg", classes)  # added back, it is 0.97
        self.assertNotIn("di_san_xian", classes)  # cells: 0.35 is under the bar

    def test_a_part_reports_the_score_its_reading_produced(self):
        whole = menu({"tomato_egg": 0.97, "braised_chicken": 0.66})
        cells = self._cells([("rice", 0.95), ("pepper_pork", 0.80),
                            ("tomato_egg", 0.12), ("di_san_xian", 0.12)])
        with _State(MENU_CLASS_NAMES):
            out = A.mixed_payload(whole, source="unit-test", cell_probs=cells)
        rows = {p["class"]: p["prob"] for p in out["parts"]}
        self.assertAlmostEqual(rows["rice"], 0.95)  # the cell's own number
        self.assertAlmostEqual(rows["tomato_egg"], 0.97)  # the frame's, added back

    def test_a_single_dish_plate_never_gets_cell_parts(self):
        whole = menu({"tomato_egg": 0.97})
        cells = self._cells([("rice", 0.95), ("tomato_egg", 0.88),
                            ("rice", 0.90), ("tomato_egg", 0.80)])
        with _State(MENU_CLASS_NAMES):
            out = A.mixed_payload(whole, source="unit-test", cell_probs=cells)
        self.assertFalse(out["cell_merge"])
        self.assertEqual([p["class"] for p in out["parts"]], ["tomato_egg"])

    def test_a_canteen_frame_never_gets_a_western_cell_answer(self):
        # a mapo-tofu photo: the frame names canteen dishes, and a 2x2 crop that
        # happened to look like pizza must not be allowed to answer it
        whole = menu({"tomato_egg": 0.74, "dry_fried_beans": 0.61})
        cells = self._cells([("pizza", 0.98), ("hot_dog", 0.97),
                            ("rice", 0.66), ("stir_fried_greens", 0.55)])
        with _State(MENU_CLASS_NAMES):
            out = A.mixed_payload(whole, source="unit-test", cell_probs=cells)
        classes = [p["class"] for p in out["parts"]]
        self.assertNotIn("pizza", classes)
        self.assertNotIn("hot_dog", classes)
        self.assertTrue(all(p["cuisine"] == "canteen" for p in out["parts"]))

    def test_a_western_frame_still_takes_western_cells(self):
        whole = menu({"hamburger": 0.99, "steak": 0.62})
        cells = self._cells([("french_fries", 0.88), ("ramen", 0.30),
                            ("sweet_sour_ribs", 0.70), ("grilled_salmon", 0.42)])
        with _State(MENU_CLASS_NAMES):
            out = A.mixed_payload(whole, source="unit-test", cell_probs=cells)
        classes = [p["class"] for p in out["parts"]]
        self.assertIn("french_fries", classes)
        self.assertIn("hamburger", classes)

    def test_the_canteen_head_drops_the_western_parts_of_an_off_list_dish(self):
        # a mapo-tofu photo: the frame *itself* answers pizza, over its own
        # cut-off, so dropping only the cell side would leave the wrong part
        whole = menu({"pizza": 0.75, "donuts": 0.27})
        cells = self._cells([("pizza", 0.92), ("hot_dog", 0.90),
                             ("donuts", 0.20), ("lasagna", 0.18)])
        with _State(MENU_CLASS_NAMES):
            off = A.mixed_payload(whole, source="unit-test", cell_probs=cells,
                                  offlist_prob=0.9995)
            near = A.mixed_payload(whole, source="unit-test", cell_probs=cells,
                                   offlist_prob=0.98)
        self.assertEqual(off["parts"], [])
        self.assertAlmostEqual(off["offlist_prob"], 0.9995)
        self.assertIn("清单外", off["note"])
        self.assertEqual([p["class"] for p in near["parts"]], ["pizza"])

    def test_an_off_list_score_keeps_the_canteen_part_it_did_name(self):
        # rice is on the 41-dish list; only the western half is guesswork
        whole = menu({"rice": 0.93, "pizza": 0.61})
        with _State(MENU_CLASS_NAMES):
            out = A.mixed_payload(whole, source="unit-test", offlist_prob=0.995)
        self.assertEqual([p["class"] for p in out["parts"]], ["rice"])

    def test_no_canteen_score_leaves_every_part_alone(self):
        whole = menu({"pizza": 0.75})
        with _State(MENU_CLASS_NAMES):
            out = A.mixed_payload(whole, source="unit-test", offlist_prob=None)
        self.assertEqual([p["class"] for p in out["parts"]], ["pizza"])
        self.assertIsNone(out["offlist_prob"])

    def test_the_off_list_score_is_absent_without_a_canteen_head(self):
        if A._state.get("cn_model") is not None:
            self.skipTest("this box has the canteen head loaded")
        from PIL import Image
        self.assertIsNone(A.mixed_offlist_prob(Image.new("RGB", (16, 16))))

    def test_cells_under_the_bar_leave_the_frame_alone(self):
        whole = menu({"tomato_egg": 0.97, "braised_chicken": 0.66})
        cells = self._cells([("rice", 0.44), ("pepper_pork", 0.40),
                            ("braised_chicken", 0.30), ("di_san_xian", 0.20)])
        with _State(MENU_CLASS_NAMES):
            out = A.mixed_payload(whole, source="unit-test", cell_probs=cells)
        self.assertFalse(out["cell_merge"])
        self.assertEqual({p["class"] for p in out["parts"]},
                         {"tomato_egg", "braised_chicken"})


class RegionRefinementTest(unittest.TestCase):
    """A second look with the single-dish ensemble fixes real composite photos."""

    def _region(self, hits):
        return [(MENU_CLASS_NAMES.index(slug), score) for slug, score in hits.items()]

    def _cells(self, tops):
        rows = []
        for slug, score in tops:
            rows.append(menu({slug: score}))
        return rows

    def test_a_weak_one_part_answer_is_replaced_by_region_votes(self):
        # the wings+fries photo: the tray head gave one weak canteen dish
        whole = menu({"sweet_sour_ribs": 0.54, "chicken_wings": 0.11})
        region = self._region({"french_fries": 0.994, "chicken_wings": 0.565})
        with _State(MENU_CLASS_NAMES):
            out = A.mixed_payload(whole, source="unit-test", region_parts=region)
        self.assertTrue(out["region_merge"])
        self.assertEqual({p["class"] for p in out["parts"]},
                         {"french_fries", "chicken_wings"})
        self.assertIn("单菜模型", out["note"])

    def test_region_votes_override_an_over_eager_cell_merge(self):
        # the steak+fries photo: cells invented rice and waffles
        whole = menu({"steak": 0.996, "grilled_salmon": 0.686,
                      "french_fries": 0.516})
        cells = self._cells([("rice", 0.86), ("rice", 0.65),
                             ("waffles", 0.84), ("steak", 0.97)])
        region = self._region({"french_fries": 0.968, "steak": 0.932})
        with _State(MENU_CLASS_NAMES):
            out = A.mixed_payload(whole, source="unit-test", cell_probs=cells,
                                  region_parts=region)
        self.assertTrue(out["region_merge"])
        self.assertFalse(out["cell_merge"])
        self.assertEqual({p["class"] for p in out["parts"]},
                         {"french_fries", "steak"})

    def test_one_region_hit_never_touches_a_canteen_tray(self):
        whole = menu({"tomato_egg": 0.97, "braised_chicken": 0.66})
        cells = self._cells([("rice", 0.95), ("pepper_pork", 0.80),
                             ("braised_chicken", 0.40), ("di_san_xian", 0.35)])
        region = self._region({"fried_rice": 0.72})
        with _State(MENU_CLASS_NAMES):
            out = A.mixed_payload(whole, source="unit-test", cell_probs=cells,
                                  region_parts=region)
        self.assertFalse(out["region_merge"])
        self.assertTrue(out["cell_merge"])
        self.assertIn("rice", {p["class"] for p in out["parts"]})

    def test_region_votes_that_disagree_with_the_frame_are_ignored(self):
        # a canteen dish must not be overridden by two wrong western windows
        whole = menu({"sweet_sour_pork": 0.987})
        region = self._region({"chicken_wings": 0.83, "fried_rice": 0.71})
        with _State(MENU_CLASS_NAMES):
            out = A.mixed_payload(whole, source="unit-test", region_parts=region)
        self.assertFalse(out["region_merge"])
        self.assertEqual([p["class"] for p in out["parts"]], ["sweet_sour_pork"])

    def test_a_confident_frame_part_survives_the_region_vote(self):
        whole = menu({"fried_rice": 1.0, "caesar_salad": 0.983,
                      "grilled_salmon": 0.449})
        region = self._region({"caesar_salad": 0.92, "fried_rice": 0.90})
        with _State(MENU_CLASS_NAMES):
            out = A.mixed_payload(whole, source="unit-test", region_parts=region)
        self.assertTrue(out["region_merge"])
        self.assertEqual({p["class"] for p in out["parts"]},
                         {"fried_rice", "caesar_salad"})

    def test_the_helper_keeps_the_frame_when_region_has_no_support(self):
        whole = menu({"pizza": 0.75})
        base = [(MENU_CLASS_NAMES.index("pizza"), 0.75)]
        region = self._region({"steak": 0.9, "french_fries": 0.8})
        self.assertIsNone(A.refine_with_region_parts(base, region, MENU_CLASS_NAMES))

    def test_a_confident_single_dish_frame_is_not_split_by_region_windows(self):
        # fried_rice test photos: one real dish, but half-frame windows named
        # three other dishes with high confidence; the whole frame was sure.
        whole = menu({"fried_rice": 0.8})
        region = self._region({"fried_rice": 0.9, "chicken_wings": 0.7})
        with _State(MENU_CLASS_NAMES):
            out = A.mixed_payload(whole, source="unit-test", region_parts=region,
                                  region_whole_prob=0.96)
        self.assertFalse(out["region_merge"])
        self.assertEqual([p["class"] for p in out["parts"]], ["fried_rice"])

    def test_a_whole_frame_just_under_the_guard_may_be_repaired(self):
        # the real steak+fries feedback photo: whole-frame narrow top-1 is
        # 0.919, so the fries window still gets to name the second dish.
        whole = menu({"steak": 0.999})
        region = self._region({"french_fries": 0.974, "steak": 0.957})
        with _State(MENU_CLASS_NAMES):
            out = A.mixed_payload(whole, source="unit-test", region_parts=region,
                                  region_whole_prob=0.919)
        self.assertTrue(out["region_merge"])
        self.assertEqual({p["class"] for p in out["parts"]},
                         {"french_fries", "steak"})

    def test_an_ambiguous_whole_frame_may_still_be_repaired(self):
        whole = menu({"fried_rice": 0.8})
        region = self._region({"fried_rice": 0.9, "chicken_wings": 0.7})
        with _State(MENU_CLASS_NAMES):
            out = A.mixed_payload(whole, source="unit-test", region_parts=region,
                                  region_whole_prob=0.6)
        self.assertTrue(out["region_merge"])
        self.assertEqual({p["class"] for p in out["parts"]},
                         {"fried_rice", "chicken_wings"})

    def test_a_weak_frame_dish_that_tops_the_region_votes_is_kept(self):
        whole = menu({"sweet_sour_ribs": 0.54})
        region = self._region({"sweet_sour_ribs": 0.9, "chicken_wings": 0.6})
        with _State(MENU_CLASS_NAMES):
            out = A.mixed_payload(whole, source="unit-test", region_parts=region,
                                  region_whole_prob=0.3)
        self.assertFalse(out["region_merge"])
        self.assertEqual([p["class"] for p in out["parts"]], ["sweet_sour_ribs"])


if __name__ == "__main__":
    unittest.main()