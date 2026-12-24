# Evaluation of one test sequence.
# Usage:  python3 evaluate.py H
# Reads (in the current folder):
#   results_H.csv  frame,signs,reading,candidate,count,shown   (written by video_viewer)
#   boxes_H.csv    frame,minx,miny,maxx,maxy,reading          (written by video_viewer)
#   truth_H.csv    start,end,speed     frames where a real sign is visible (you write it)
#   gt_H.csv       frame,x1,y1,x2,y2   true sign boxes in a few frames  (you write it, optional)
import csv, os, sys

IOU_MIN = 0.5            # a detection is correct if IoU >= 0.5
name = sys.argv[1]

def load(fname):
    if not os.path.exists(fname):
        return []
    with open(fname) as f:
        return [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]

res   = load("results_%s.csv" % name)
boxes = load("boxes_%s.csv" % name)
truth = load("truth_%s.csv" % name)
gt    = load("gt_%s.csv" % name)
print("===== sequence %s : %d frames =====" % (name, len(res)))

def true_speed(frame):                      # real sign at this frame (0 = none)
    for t in truth:
        if t["start"] <= frame <= t["end"]:
            return t["speed"]
    return 0

# ---------- 1. DETECTION (annotated frames only) ----------
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]) + 1)
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]) + 1)
    inter = ix * iy
    area = lambda r: (r[2] - r[0] + 1) * (r[3] - r[1] + 1)
    return inter / float(area(a) + area(b) - inter)

if gt:
    frames = sorted(set(g["frame"] for g in gt))
    found, false_cand = 0, 0
    for fr in frames:
        g_boxes = [(g["x1"], g["y1"], g["x2"], g["y2"]) for g in gt if g["frame"] == fr]
        d_boxes = [(b["minx"], b["miny"], b["maxx"], b["maxy"]) for b in boxes if b["frame"] == fr]
        used = set()
        for gb in g_boxes:
            best, best_j = 0, -1
            for j, db in enumerate(d_boxes):
                if j not in used and iou(gb, db) > best:
                    best, best_j = iou(gb, db), j
            if best >= IOU_MIN:
                found += 1
                used.add(best_j)
        false_cand += len(d_boxes) - len(used)
    print("\n[DETECTION] annotated frames: %d, true signs: %d" % (len(frames), len(gt)))
    print("  detection recall          : %d / %d = %.2f   (IoU >= %.1f)" % (found, len(gt), found / float(len(gt)), IOU_MIN))
    print("  false candidates per image: %d / %d = %.2f" % (false_cand, len(frames), false_cand / float(len(frames))))

# ---------- 2. RECOGNITION: confusion matrix ----------
# Only frames with exactly 1 circle (the program reads only then).
conf = {}
for r in res:
    if r["signs"] != 1:
        continue
    t = true_speed(r["frame"])
    read = r["reading"]
    key_t = t if t > 0 else "no sign"
    key_r = read if read > 0 else "?"
    conf.setdefault(key_t, {})
    conf[key_t][key_r] = conf[key_t].get(key_r, 0) + 1
print("\n[RECOGNITION] frames with one circle, true sign -> read (frames)")
for t in sorted(conf, key=str):
    row = conf[t]
    correct  = row.get(t, 0)
    rejected = row.get("?", 0)
    wrong    = sum(v for k, v in row.items() if k not in (t, "?"))
    print("  true %-8s: %s   -> correct %d, cautious rejections %d, WRONG values %d"
          % (t, dict(sorted(row.items(), key=lambda kv: str(kv[0]))), correct, rejected, wrong))

# ---------- 3. COMPLETE SYSTEM: updates and delay ----------
print("\n[SYSTEM] display changes (frame: value)")
prev, wrong_upd = -1, 0
for r in res:
    if r["shown"] != prev:
        fr, v = r["frame"], r["shown"]
        # correct if it matches the last sign that has appeared before this frame
        started = [t for t in truth if t["start"] <= fr]
        expected = started[-1]["speed"] if started else 0
        ok = (v == expected)
        if not ok:
            wrong_upd += 1
        delay = ""
        if ok and started:
            d = fr - started[-1]["start"]
            delay = "  delay %d frames after the sign appeared" % d
        print("  frame %4d: %4s  %s%s" % (fr, v if v > 0 else "--", "OK" if ok else "WRONG UPDATE", delay))
        prev = v
print("  incorrect state updates: %d" % wrong_upd)
missed = [t["speed"] for t in truth
          if not any(r["shown"] == t["speed"] and t["start"] <= r["frame"] for r in res)]
print("  signs never confirmed  : %s" % (missed if missed else "none"))
