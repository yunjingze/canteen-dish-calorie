"""Class table for the multi-label tray model.

The tray head answers "which dishes are on this plate".  A campus tray can hold
either the Food-101 dishes the single-dish demo knows or the 20 canteen dishes
from the Chinese head, so the tray model is trained on composites built from
both pools and its class order is: the 20 Food-101 slugs first, then the canteen
slugs.  That keeps the old 20-class checkpoints usable (their class list is just
the first half) and keeps slug -> Chinese label / calorie lookups in one place.

Two canteen widths exist on purpose.  The 40-class table is the one the shipped
plate40 checkpoint was trained against, so it must not grow: a 41st output unit
would invalidate those weights.  Rice is therefore only in the *menu* table,
which the 41-class tray-v2 head reports with.  The first 40 units are identical
in both orders, so one loader serves either checkpoint.
"""
from .classes import CLASS_NAMES, KCAL_PER_100G, PORTION_G, ZH_LABELS
from .classes_cn import (
    CN_CLASS_NAMES,
    CN_KCAL_PER_100G,
    CN_MENU_KCAL_PER_100G,
    CN_MENU_NAMES,
    CN_MENU_PORTION_G,
    CN_MENU_ZH,
    CN_PORTION_G,
    CN_ZH,
)

WESTERN_CLASS_NAMES = list(CLASS_NAMES)
CANTEEN_CLASS_NAMES = list(CN_CLASS_NAMES)
PLATE_CLASS_NAMES = WESTERN_CLASS_NAMES + CANTEEN_CLASS_NAMES
PLATE_NUM_CLASSES = len(PLATE_CLASS_NAMES)

#: the canteen menu table: the same 20 dishes plus rice, which the 22-class
#: single-dish head already reports and every real tray carries.  Only the
#: v2 plate head (41 units) uses it; plate40 must keep the 40-class order.
MENU_CLASS_NAMES = WESTERN_CLASS_NAMES + list(CN_MENU_NAMES)
MENU_NUM_CLASSES = len(MENU_CLASS_NAMES)
PLATE_MENU_NAMES = MENU_CLASS_NAMES          # alias: "the tray table with rice"

PLATE_ZH = {**ZH_LABELS, **CN_ZH}
PLATE_KCAL_PER_100G = {**KCAL_PER_100G, **CN_KCAL_PER_100G}
PLATE_PORTION_G = {**PORTION_G, **CN_PORTION_G}

MENU_ZH = {**ZH_LABELS, **CN_MENU_ZH}
MENU_KCAL_PER_100G = {**KCAL_PER_100G, **CN_MENU_KCAL_PER_100G}
MENU_PORTION_G = {**PORTION_G, **CN_MENU_PORTION_G}

#: which single-image head knows this slug; used by reports and by the app when
#: it has to explain why a tray part is served by one head or the other
PLATE_CUISINE = {**{c: "western" for c in WESTERN_CLASS_NAMES},
                 **{c: "canteen" for c in MENU_CLASS_NAMES[len(WESTERN_CLASS_NAMES):]}}

# The two pools must not share a slug: a collision would silently map two
# different dishes onto one output unit.
_overlap = set(WESTERN_CLASS_NAMES) & set(MENU_CLASS_NAMES[len(WESTERN_CLASS_NAMES):])
if _overlap:                                        # pragma: no cover
    raise RuntimeError(f"duplicate dish slugs across heads: {sorted(_overlap)}")

__all__ = [
    "WESTERN_CLASS_NAMES",
    "CANTEEN_CLASS_NAMES",
    "PLATE_CLASS_NAMES",
    "PLATE_NUM_CLASSES",
    "PLATE_MENU_NAMES",
    "MENU_CLASS_NAMES",
    "MENU_NUM_CLASSES",
    "PLATE_ZH",
    "PLATE_KCAL_PER_100G",
    "PLATE_PORTION_G",
    "MENU_ZH",
    "MENU_KCAL_PER_100G",
    "MENU_PORTION_G",
    "PLATE_CUISINE",
]
