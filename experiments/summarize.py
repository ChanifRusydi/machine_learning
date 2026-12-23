"""Turn results/quality and results/speed into results/summary.md."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from videos import PAIRS_FILE

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
USABLE_PX = 25           # about 2 % of the image width
STILL_PX_S = 6           # below this the car counts as standing still
MIN_SYNC = 0.05          # standing recordings give no motion to align in time
MAX_REPEAT_PX = 15       # a reference less repeatable than this is not used


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(str(c) for c in r) + " |" for r in rows), ""]


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "-"


def mean(values, digits=2):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return f"{np.mean(values):.{digits}f}" if values else "-"


def group_of(frame):
    m = frame["motion_px_s"]
    return "unknown" if m is None else "still" if m < STILL_PX_S else "moving"


def quality(lines):
    recs = [json.loads(p.read_text()) for p in sorted((RES / "quality").glob("*.json"))]
    if not recs:
        return
    pairs = {p["id"]: p for p in json.loads(PAIRS_FILE.read_text())["pairs"]}
    good = [r for r in recs
            if pairs[r["id"]]["alignment"]["repeatability_px"] <= MAX_REPEAT_PX
            and pairs[r["id"]]["sync_score"] >= MIN_SYNC]
    left_out = [r["id"] for r in recs if r not in good]
    frames = [(r, f) for r in good for f in r["frames"]]
    lines += ["## Data", "",
              f"{len(good)} recordings, {len(frames)} frame pairs. "
              f"Left out (no reliable time offset or reference): {', '.join(left_out) or 'none'}.", ""]

    lines += ["## Per-frame stitching (app method)", "",
              f"Usable = median misalignment to the reference of at most {USABLE_PX} px.", ""]
    rows = defaultdict(list)
    for r, f in frames:
        for s in f["stitching"]:
            rows[s["finder"], s["match_conf"], s["estimator"]].append((r, s))
    out = []
    for (finder, conf, est), items in sorted(rows.items(), key=str):
        s = [x[1] for x in items]
        done = [x for x in s if not x["error"]]
        ok = [x for x in done if x["misalignment_px"] <= USABLE_PX]
        why = Counter(x["error"] for x in s if x["error"]).most_common(1)
        out.append([finder, conf, est, len(s), mean([x["matches"] for x in s], 0),
                    pct(len(done), len(s)), pct(len(ok), len(s)),
                    mean([x["misalignment_px"] for x in done], 0),
                    mean([x["ssim"] for x in done], 3), why[0][0] if why else "-"])
    lines += table(["Method", "match conf", "Estimator", "Pairs", "Matches", "Completed",
                    "Usable", "Misalign. px", "SSIM (completed)", "Main failure"], out)

    path = RES / "affine.json"
    if path.exists():
        groups = defaultdict(list)
        data = json.loads(path.read_text())
        for r in good:
            for x in data.get(r["id"], []):
                groups[x["finder"], x["match_conf"], x["model"]].append(x)
        out = []
        for key, items in sorted(groups.items(), key=str):
            done = [x for x in items if not x["error"]]
            ok = [x for x in done if x["misalignment_px"] <= USABLE_PX]
            out.append([*key, len(items), pct(len(done), len(items)),
                        pct(len(ok), len(items)),
                        pct(sum(x["misalignment_px"] <= 2 * USABLE_PX for x in done),
                            len(items)),
                        mean([np.median([x["misalignment_px"] for x in done])]
                             if done else [], 0)])
        lines += ["## Per-frame stitching, consistent affine pipeline", "",
                  "Even the best possible affine map is about 21 px off for these "
                  "cameras, so a limit of twice the size is shown as well.", ""]
        lines += table(["Method", "match conf", "Model", "Pairs", "Completed",
                        "Usable", f"Within {2 * USABLE_PX} px", "Median misalign. px"], out)

    lines += ["## Fixed alignment, by light and movement", ""]
    out = []
    keys = ([("light", k) for k in ("day", "dusk", "night")]
            + [("movement", k) for k in ("still", "moving")] + [("all", "all")])
    for kind, key in keys:
        sel = [(r, f) for r, f in frames if kind == "all"
               or (r["light"] if kind == "light" else group_of(f)) == key]
        if not sel:
            continue
        best = []
        for m in sorted(rows, key=str):
            hit = sum(not s["error"] and s["misalignment_px"] <= USABLE_PX
                      for _, f in sel for s in f["stitching"]
                      if (s["finder"], s["match_conf"], s["estimator"]) == m)
            best.append((hit, m))
        hit, m = max(best, key=lambda x: x[0])
        out.append([key, len(sel), mean([f["fixed"]["ssim"] for _, f in sel], 3),
                    mean([f["fixed"]["psnr"] for _, f in sel], 1),
                    f"{pct(hit, len(sel))} ({m[0]} {m[1]} {m[2]})"])
    lines += table(["Group", "Pairs", "SSIM", "PSNR dB", "Best per-frame method, usable"], out)

    lines += ["## Detected objects per frame pair", "",
              "There are no hand labels: 'found' is the share of the objects "
              "detected in the two camera images that are also detected in the "
              "panorama. It measures consistency, not accuracy. The strict and "
              "loose rules for recognising the same object in both cameras give "
              "a lower and an upper limit for the objects counted twice.", ""]
    count, found = [], []
    for key in ("day", "dusk", "night", "all"):
        d = [f["detections"] for r, f in frames if key in (r["light"], "all")]
        if not d:
            continue
        n = len(d)
        per = lambda k, rule=None: f"{sum((x[rule] if rule else x)[k] for x in d) / n:.2f}"
        count.append([key, n, per("left"), per("right"), per("two_cameras_raw"),
                      f"{per('duplicates', 'strict')} - {per('duplicates', 'loose')}",
                      f"{per('unique', 'loose')} - {per('unique', 'strict')}",
                      *(per(f"panorama_{s}") for s in (640, 832, 1280))])
        for zone in ("overlap", "outside"):
            found.append([key, zone, *(
                " - ".join(pct(sum(x[rule][f"found_{zone}_{s}"] for x in d),
                               sum(x[rule][f"unique_{zone}"] for x in d))
                           for rule in ("strict", "loose"))
                for s in (640, 832, 1280))])
    lines += table(["Light", "Pairs", "Left", "Right", "Both, raw", "Counted twice",
                    "Both, unique", "Panorama 640", "Panorama 832", "Panorama 1280"], count)
    lines += table(["Light", "Zone", "Found 640", "Found 832", "Found 1280"], found)

    lines += ["## Recordings", ""]
    lines += table(["ID", "Light", "Offset s", "Camera angle deg", "Held-out matches < 10 px",
                    "Held-out RMSE px", "Repeatability px", "Panorama deg", "Pairs"],
                   [[r["id"], r["light"], pairs[r["id"]]["offset_s"],
                     pairs[r["id"]]["alignment"]["total"],
                     pairs[r["id"]]["alignment"]["heldout_within_10px"],
                     pairs[r["id"]]["alignment"]["heldout_rmse_px"],
                     pairs[r["id"]]["alignment"]["repeatability_px"],
                     f"{r['panorama_fov_deg']:.0f}", len(r["frames"])] for r in recs])


def speed(lines):
    for path in sorted((RES / "speed").glob("*.json")):
        d = json.loads(path.read_text())
        lines += [f"## Speed: {d['device']}, mode {d['power_mode']}", "",
                  f"Source: {d.get('source', 'recorded frames, capture not included')}. "
                  f"Inference on {d['inference_device']}, idle power "
                  f"{d['idle']['power_w']} W, {d['date']}.", ""]
        lines += table(["Configuration", "Frames", "FPS", "p5 ms", "Median ms", "p95 ms",
                        "p99 ms", "Stages ms", "Power W", "J/frame", "Max temp C"],
                       [[k, c["frames"], c["fps"], c["p5_ms"], c["p50_ms"], c["p95_ms"],
                         c["p99_ms"], ", ".join(f"{s} {v}" for s, v in c["stage_ms"].items()),
                         c["power_w"], c["energy_j_per_frame"], c["max_temp_c"]]
                        for k, c in d["configs"].items()])


def main():
    lines = ["# Results", ""]
    quality(lines)
    speed(lines)
    RES.mkdir(exist_ok=True)
    (RES / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
