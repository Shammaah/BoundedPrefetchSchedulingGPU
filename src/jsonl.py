"""Append one JSON line with an exclusive file lock, so concurrent array tasks on a shared filesystem
(NFS/Lustre/GPFS) never interleave half-written lines in runs.jsonl."""
import fcntl, json, os


def append(path, rec):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
