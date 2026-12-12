"""Copy/compute overlap from an nsys trace (run_one.py --profile wraps each measured prompt in an NVTX range).

overlap_pct  = time where an H2D copy AND a kernel are both running / total H2D copy time   (union of intervals)
exposed_ms   = H2D copy time with no kernel running (the transfer cost the GPU actually waits on)
Only the measured prompts count: everything is clipped to the NVTX ranges named prompt*, so warm-up, the
H2D counting pass and model loading are excluded. Numbers are per image (divided by the number of ranges).

python src/overlap.py $RESULTS/traces/flux_planned_1024_16.nsys-rep --out $RESULTS/overlap.jsonl
(the trace name model_mode_res_budget is parsed into the record; .sqlite is exported next to it if missing)"""
import argparse, json, os, re, sqlite3, subprocess, sys

HTOD = 1   # ENUM_CUDA_MEMCPY_OPER: 1 = host to device


def union(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def length(iv):
    return sum(e - s for s, e in iv)


def intersect(a, b):
    """Intersection of two sorted disjoint interval lists."""
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if s < e:
            out.append([s, e])
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def tables(db):
    return {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def nvtx_ranges(db, prefix="prompt"):
    t = tables(db)
    if "NVTX_EVENTS" not in t:
        return []
    cols = {r[1] for r in db.execute("PRAGMA table_info(NVTX_EVENTS)")}
    if "textId" in cols and "StringIds" in t:
        q = ("SELECT n.start, n.end FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id "
             "WHERE COALESCE(n.text, s.value) LIKE ? AND n.end IS NOT NULL")
    else:
        q = "SELECT start, end FROM NVTX_EVENTS WHERE text LIKE ? AND end IS NOT NULL"
    return union([list(r) for r in db.execute(q, (prefix + "%",))])


def analyse(path):
    if path.endswith(".nsys-rep"):
        sq = path[:-len(".nsys-rep")] + ".sqlite"
        if not os.path.exists(sq):
            subprocess.run(["nsys", "export", "--type", "sqlite", "--output", sq, path], check=True)
        path = sq
    db = sqlite3.connect(path)
    t = tables(db)
    copies = [list(r) for r in db.execute("SELECT start, end, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind = ?",
                                          (HTOD,))] if "CUPTI_ACTIVITY_KIND_MEMCPY" in t else []
    kernels = [list(r) for r in db.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL")] \
        if "CUPTI_ACTIVITY_KIND_KERNEL" in t else []
    win = nvtx_ranges(db)
    if not win:
        print("WARNING: no NVTX prompt* ranges; using the whole trace", file=sys.stderr)
        lo = min([c[0] for c in copies] + [k[0] for k in kernels] + [0])
        hi = max([c[1] for c in copies] + [k[1] for k in kernels] + [0])
        win = [[lo, hi]]
    n_img = len(win)
    h2d = intersect(union([c[:2] for c in copies]), win)
    ker = intersect(union(kernels), win)
    both = intersect(h2d, ker)
    # bytes of copies that start inside a measured range
    nbytes = sum(c[2] for c in copies if any(s <= c[0] < e for s, e in win))
    ms = lambda ns: ns / 1e6 / n_img
    h2d_ms, both_ms = ms(length(h2d)), ms(length(both))
    return dict(images=n_img, wall_ms=ms(length(win)), h2d_gb=nbytes / 1024 ** 3 / n_img, h2d_ms=h2d_ms,
                kernel_ms=ms(length(ker)), overlap_ms=both_ms, exposed_h2d_ms=h2d_ms - both_ms,
                overlap_pct=100 * both_ms / h2d_ms if h2d_ms else None,
                h2d_copies=sum(1 for c in copies if any(s <= c[0] < e for s, e in win)) / n_img)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+"); ap.add_argument("--out")
    a = ap.parse_args()
    for p in a.traces:
        rec = analyse(p)
        name = re.sub(r"\.(nsys-rep|sqlite)$", "", os.path.basename(p))
        mt = re.match(r"^([^_]+)_(.+)_([^_]+)_([0-9.]+)(?:_L(.+))?$", name)   # model_mode_res_budget[_Llink]
        if mt:
            rec.update(model=mt[1], mode=mt[2], res=mt[3], budget_gb=float(mt[4]), link=mt[5] or "1.0")
        rec["trace"] = p
        print(json.dumps(rec))
        if a.out:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from jsonl import append
            append(a.out, rec)
