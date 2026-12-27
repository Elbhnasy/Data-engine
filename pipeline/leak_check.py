"""Day 3. Split by group on your machine, then prove any dataset still respects it.
python pipeline/leak_check.py split                 -> rf-splits.json: train / valid, from the 160 dev images only
python pipeline/leak_check.py check exports/rf_v1   -> holdout images, groups in two splits, look-alikes across splits
"""
import sys
from collections import defaultdict
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import IMAGES, persons, read_json, rng, write_json

NEAR = 6  # different bits out of 64. Small on purpose: look at the pairs before you raise it


def groups_of(names, hashes, start):
    """Join images that look the same into one group (union-find)."""
    parent = {n: start.get(n, n) for n in names}
    parent.update({p: p for p in list(parent.values()) if p not in parent})

    def top(n):
        while parent[n] != n:
            n = parent[n]
        return n
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if int((hashes[a] != hashes[b]).sum()) <= NEAR:
                parent[top(a)] = top(b)
    return {n: top(n) for n in names}


def assign(group, positive, share=0.2):
    """Whole groups go to valid until it has its share, separately for images with and without people."""
    out, members = {}, defaultdict(list)
    for n, g in sorted(group.items()):
        members[g].append(n)
    for kind in (True, False):
        mine = [g for g, ns in members.items() if any(positive[n] for n in ns) == kind]
        rng(3).shuffle(mine)
        want, got = share * sum(len(members[g]) for g in mine), 0
        for g in mine:
            side = "valid" if got < want else "train"
            got += len(members[g]) if side == "valid" else 0
            out.update({n: side for n in members[g]})
    return out


def split():
    from roadmap.d03_split import dhash
    s, gt = read_json("splits.json"), read_json("data/gt.json")
    hashes = {n: dhash(IMAGES / n) for n in s["dev"]}
    group = groups_of(s["dev"], hashes, s["group_id"])
    out = assign(group, {n: bool(persons(gt[n])) for n in s["dev"]})
    write_json("rf-splits.json", {"split": out, "group_id": group, "near_bits": NEAR})
    count = {k: sum(v == k for v in out.values()) for k in ("train", "valid")}
    print(f"rf-splits.json: {count}, {len(set(group.values()))} groups, largest {max(map(list(group.values()).count, set(group.values())))}")


def problems(images, held, group):
    """images = {name: split}. Returns a list of plain sentences."""
    out = [f"{n}: holdout image is in '{s}'" for n, s in sorted(images.items()) if n in held]
    where = defaultdict(set)
    for n, s in images.items():
        where[group.get(n, n)].add(s)
    return out + [f"group {g} is in {sorted(v)}" for g, v in sorted(where.items()) if len(v) > 1]


def check(path):
    from pipeline.adapters import load
    held, group = set(read_json("splits.json")["holdout"]), read_json("rf-splits.json")["group_id"]
    found = problems({n: r["split"] for n, r in load(path)["images"].items()}, held, group)
    print("\n".join(found) or f"{Path(path)}: no holdout image, no group in two splits")
    return not found


if __name__ == "__main__":
    if sys.argv[1] == "split":
        split()
    else:
        sys.exit(not check(sys.argv[2]))
