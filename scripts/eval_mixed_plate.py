"""Sweep thresholds for the western+canteen plate model (40 or 41 classes).

Rebuilds the same deterministic validation plates the trainer uses (600 western
+ 600 canteen), sweeps the detection threshold, fits per-class cut-offs, and
reports the exact-match / parts-per-plate numbers the README quotes.  The class
list is read from the checkpoint, so the 41-class head that also names rice is
scored against the cn241_22 val split (the only one carrying rice units) and
writes its own table, results/tables/mixed_plate_menu.json.

    python scripts/eval_mixed_plate.py --ckpt results/runs/resnet18_multilabel_plate40/best.pt
    python scripts/eval_mixed_plate.py --ckpt results/runs/resnet18_multilabel_plate41_tray/best.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from foodcls.classes import CLASS_NAMES                      # noqa: E402
from foodcls.classes_cn import CN_CLASS_NAMES, CN_MENU_NAMES   # noqa: E402
from foodcls.data import SplitDataset                        # noqa: E402
from foodcls.mixed import build_eval_set, detect_parts        # noqa: E402
from foodcls.models import build_model                        # noqa: E402
from foodcls.plate_classes import (                           # noqa: E402
    MENU_CLASS_NAMES,
    MENU_KCAL_PER_100G,
    MENU_PORTION_G,
    MENU_ZH,
    PLATE_CLASS_NAMES,
    PLATE_KCAL_PER_100G,
    PLATE_PORTION_G,
    PLATE_ZH,
)
from foodcls.utils import pick_device                         # noqa: E402
from train_mixed import (                                     # noqa: E402
    PlateEvalSet,
    SampleList,
    component_metrics,
    per_class_thresholds,
    real_canteen_samples,
)
from foodcls.data import build_transforms                     # noqa: E402
from torch.utils.data import DataLoader                        # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=str(ROOT / "results/runs/resnet18_multilabel_plate40/best.pt"))
    p.add_argument("--data-root", default=str(ROOT / "data"))
    p.add_argument("--cn-root", default=None,
                   help="canteen val split used to build the tray plates; defaults "
                        "to cn241_21 for the 40-class head and cn241_22 for the "
                        "41-class one (only that split has rice)")
    p.add_argument("--pairing-prior", action="store_true",
                   help="build eval plates with the role-based pairing prior")
    p.add_argument("--n-west", type=int, default=600)
    p.add_argument("--n-cn", type=int, default=600)
    p.add_argument("--lo", type=float, default=0.05)
    p.add_argument("--hi", type=float, default=0.90)
    p.add_argument("--step", type=float, default=0.05)
    p.add_argument("--out", default=None,
                   help="defaults to results/tables/mixed_plate40.json or "
                        "mixed_plate_menu.json, following the class width")
    p.add_argument("--figure", default=None,
                   help="defaults to results/figures/mixed_plate40.png or "
                        "mixed_plate41.png")
    return p.parse_args(argv)


@torch.no_grad()
def probs_for(model, plates, device, batch_size=64, num_classes=None, workers=0):
    # workers=0 on purpose: a worker process re-imports torch, and on a box that
    # is also training that spawn dies on a page-file limit instead of scoring.
    loader = DataLoader(PlateEvalSet(plates, num_classes=num_classes), batch_size=batch_size,
                        shuffle=False, num_workers=workers)
    out = []
    for x, _ in loader:
        x = x.to(device)
        n = x.shape[0]
        probs = torch.sigmoid(model(torch.cat([x, torch.flip(x, dims=[3])], dim=0)).float())
        probs = torch.maximum(probs[:n], probs[n:])
        out.append(probs.cpu().numpy())
    return np.concatenate(out, axis=0)


def targets_for(plates, num_classes):
    t = np.zeros((len(plates), num_classes), dtype=np.float32)
    for i, (_, labels) in enumerate(plates):
        t[i, labels] = 1.0
    return t


def main(argv=None):
    args = parse_args(argv)
    device = pick_device()
    ckpt = torch.load(Path(args.ckpt), map_location=device, weights_only=False)
    names = list(ckpt.get("class_names") or PLATE_CLASS_NAMES)
    # two shipped widths: the western 20 + the 20 canteen dishes, and those plus
    # rice (41).  Anything else is a class table the app would refuse to load.
    if names == list(PLATE_CLASS_NAMES):
        cn_names, zh, kcal, grams, tag = list(CN_CLASS_NAMES), PLATE_ZH, PLATE_KCAL_PER_100G, PLATE_PORTION_G, "plate40"
    elif names == list(MENU_CLASS_NAMES):
        cn_names, zh, kcal, grams, tag = list(CN_MENU_NAMES), MENU_ZH, MENU_KCAL_PER_100G, MENU_PORTION_G, "plate41"
    else:
        raise SystemExit(f"checkpoint has {len(names)} classes, neither the 40-class "
                         f"western+canteen table nor the 41-class one with rice")
    cn_root = Path(args.cn_root) if args.cn_root else (
        ROOT / ("data/splits/cn241_22" if tag == "plate41" else "data/splits/cn241_21"))
    out_json = Path(args.out) if args.out else (
        ROOT / ("results/tables/mixed_plate_menu.json" if tag == "plate41"
                else "results/tables/mixed_plate40.json"))
    out_fig = Path(args.figure) if args.figure else (
        ROOT / ("results/figures/mixed_plate41.png" if tag == "plate41"
                else "results/figures/mixed_plate40.png"))
    model = build_model(ckpt["arch"], len(names), pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    print(f"ckpt {Path(args.ckpt).name} epoch {ckpt.get('epoch')} classes {len(names)} "
          f"cn_root {cn_root.name}", flush=True)

    root = Path(args.data_root)
    offset = len(CLASS_NAMES)
    west_src = SplitDataset(root / "splits/val", CLASS_NAMES, transform=None)
    cn_src = SplitDataset(cn_root / "val", cn_names, transform=None)
    west = build_eval_set(west_src.samples, args.n_west, seed=1234, num_classes=offset,
                          prior=args.pairing_prior)
    cn = build_eval_set(
        cn_src.samples,
        args.n_cn,
        seed=4321,
        num_classes=len(cn_names),
        label_map=[offset + i for i in range(len(cn_names))],
        prior=args.pairing_prior,
        prior_names=list(cn_names),
    )

    # the layout the demo is judged on: three or four dishes, i.e. a bento box
    # or a compartmented canteen tray.  The 2-3 mix above is the old number;
    # this set is the one that says whether a fourth cell survives
    tray = build_eval_set(
        cn_src.samples,
        args.n_cn,
        seed=2024,
        sizes=(3, 4),
        probs=(0.5, 0.5),
        num_classes=len(cn_names),
        label_map=[offset + i for i in range(len(cn_names))],
        prior=args.pairing_prior,
        prior_names=list(cn_names),
    )

    wp = probs_for(model, west, device, num_classes=len(names))
    cp = probs_for(model, cn, device, num_classes=len(names))
    tp = probs_for(model, tray, device, num_classes=len(names))
    wt = targets_for(west, len(names))
    ct = targets_for(cn, len(names))
    tt = targets_for(tray, len(names))

    grid = np.round(np.arange(args.lo, args.hi + 1e-9, args.step), 3)
    rows = []
    for thr in grid:
        rows.append((float(thr), component_metrics(wt, wp, thr, class_names=names),
                     component_metrics(ct, cp, thr, class_names=names)))
    best = max(rows, key=lambda r: (r[1]["f1"], r[1]["exact_match"], r[0]))

    print(f"{'thr':>5} {'wP':>6} {'wR':>6} {'wF1':>6} {'wExact':>7} {'cP':>6} {'cR':>6} {'cF1':>6} {'cExact':>7}")
    for thr, m, c in rows:
        mark = " <-" if thr == best[0] else ""
        print(f"{thr:5.2f} {m['precision']*100:6.2f} {m['recall']*100:6.2f} {m['f1']*100:6.2f} "
              f"{m['exact_match']*100:7.2f} {c['precision']*100:6.2f} {c['recall']*100:6.2f} "
              f"{c['f1']*100:6.2f} {c['exact_match']*100:7.2f}{mark}")

    thr, m, c = best
    # Each dish only appears on one cuisine's plates, so its cut-off is fitted
    # there.  Slice both the targets *and* the probability matrix: passing the
    # 20 canteen names with 40-wide arrays paired them with columns 0-19 (the
    # western ones), which are all zero on canteen plates, so every canteen
    # cut-off collapsed to the bottom of the grid.  0.17-0.37 F1 point bug.
    class_thr = per_class_thresholds(wt[:, :offset], wp[:, :offset],
                                     class_names=names[:offset])
    class_thr.update(per_class_thresholds(ct[:, offset:], cp[:, offset:],
                                          class_names=names[offset:]))
    m_t = component_metrics(wt, wp, thr, class_thresholds=class_thr, class_names=names)
    c_t = component_metrics(ct, cp, thr, class_thresholds=class_thr, class_names=names)
    print(f"\nper-class cut-offs ({len(class_thr)} classes, {min(class_thr.values()):.2f}-{max(class_thr.values()):.2f}): "
          f"wF1 {m_t['f1']*100:.2f} wExact {m_t['exact_match']*100:.2f} "
          f"cF1 {c_t['f1']*100:.2f} cExact {c_t['exact_match']*100:.2f}")

    table = {"western": {}, "canteen": {}, "per_class": {}}
    for group, probs, tgts, plates in (("western", wp, wt, west), ("canteen", cp, ct, cn)):
        glob = component_metrics(tgts, probs, thr, class_names=names)
        tuned = component_metrics(tgts, probs, thr, class_thresholds=class_thr, class_names=names)
        hits = 0
        empties = 0
        for row, (_, labels) in zip(probs, plates):
            picked = {p["class"] for p in detect_parts(row, threshold=thr, class_thresholds=class_thr, class_names=names,
                                                        zh_table=zh, kcal_table=kcal,
                                                        portion_table=grams)}
            hits += picked == {names[i] for i in labels}
            empties += not picked
        table[group] = {
            "global": glob,
            "per_class": tuned,
            "exact_match_detect_parts": hits / len(plates),
            "empty_plates": empties / len(plates),
        }
        print(f"{group:8s} global F1 {glob['f1']*100:.2f} P {glob['precision']*100:.2f} R {glob['recall']*100:.2f} "
              f"exact {glob['exact_match']*100:.2f} parts {glob['parts_per_plate']:.2f} | "
              f"per-class F1 {tuned['f1']*100:.2f} exact {tuned['exact_match']*100:.2f} | "
              f"detect_parts exact {100*hits/len(plates):.2f} empty {100*empties/len(plates):.1f}")

    # three- and four-dish trays: the tray cell count is what the demo promises
    t_glob = component_metrics(tt, tp, thr, class_names=names)
    t_tuned = component_metrics(tt, tp, thr, class_thresholds=class_thr, class_names=names)
    t_best = max((component_metrics(tt, tp, t, class_names=names) for t in grid),
                 key=lambda m: m["f1"])
    tray_hits, tray_parts = 0, 0
    for row, (_, labels) in zip(tp, tray):
        picked = detect_parts(row, threshold=thr, class_thresholds=class_thr,
                              class_names=names, zh_table=zh, kcal_table=kcal,
                              portion_table=grams)
        tray_hits += {p["class"] for p in picked} == {names[i] for i in labels}
        tray_parts += len(picked)
    table["tray"] = {
        "global": t_glob,
        "per_class": t_tuned,
        "sweep_best": t_best,
        "exact_match_detect_parts": tray_hits / len(tray),
        "parts_per_plate_detect": tray_parts / len(tray),
    }
    print(f"{'tray':8s} global F1 {t_glob['f1']*100:.2f} P {t_glob['precision']*100:.2f} "
          f"R {t_glob['recall']*100:.2f} exact {t_glob['exact_match']*100:.2f} "
          f"parts {t_glob['parts_per_plate']:.2f} | per-class F1 {t_tuned['f1']*100:.2f} "
          f"exact {t_tuned['exact_match']*100:.2f} | best sweep F1 "
          f"{t_best['f1']*100:.2f}@{t_best['threshold']:.2f} | detect_parts exact "
          f"{100*tray_hits/len(tray):.2f} parts {tray_parts/len(tray):.2f}")

    # single-dish photos: does adding 20 canteen rows cost the western classes?
    singles = {}
    real = real_canteen_samples(root)
    cn_test = SplitDataset(cn_root / "test", cn_names, transform=None)
    for name, samples, shift in (("western_real", real, 0), ("canteen_test", cn_test.samples, offset)):
        if not samples:
            continue
        ds = SampleList(samples, build_transforms(False, False))
        loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=2)
        preds, truths = [], []
        with torch.no_grad():
            for x, y in loader:
                preds.append(model(x.to(device)).argmax(1).cpu().numpy())
                truths.append(y.numpy() + shift)
        preds, truths = np.concatenate(preds), np.concatenate(truths)
        top1 = float((preds == truths).mean())
        top_cn = float((preds >= offset).mean())
        singles[name] = {"n": int(len(truths)), "top1": top1, "share_canteen_pred": top_cn}
        print(f"{name:13s} n {len(truths):5d} top-1 {top1*100:6.2f}% (canteen class predicted {top_cn*100:.1f}%)")

    out = {
        "singles": singles,
        "checkpoint": str(Path(args.ckpt)),
        "cn_split": cn_root.name,
        "epoch": ckpt.get("epoch"),
        "num_classes": len(names),
        "threshold": thr,
        "class_thresholds": class_thr,
        "checkpoint_threshold": ckpt.get("threshold"),
        "plates": {"western": len(west), "canteen": len(cn)},
        "sweep": [{"threshold": r[0], **{f"w_{k}": v for k, v in r[1].items()},
                   **{f"c_{k}": v for k, v in r[2].items()}} for r in rows],
        **table,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_json}", flush=True)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        ax.plot([r[0] for r in rows], [r[1]["f1"] * 100 for r in rows], marker="o", label="western plates")
        ax.plot([r[0] for r in rows], [r[2]["f1"] * 100 for r in rows], marker="s", label="canteen plates")
        ax.axvline(thr, color="grey", ls="--", lw=1, label=f"chosen {thr:.2f}")
        ax.set_xlabel("detection threshold")
        ax.set_ylabel("component F1 (%)")
        ax.set_title(f"{len(names)}-class plate model: threshold sweep")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        out_fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_fig, dpi=150)
        print(f"wrote {out_fig}", flush=True)
    except Exception as exc:  # pragma: no cover - plotting is optional
        print(f"skip figure: {exc}", flush=True)


if __name__ == "__main__":
    main()
