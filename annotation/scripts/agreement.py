"""Inter-annotator agreement on double_150.

Usage: python agreement.py A.csv B.csv [--key double_150_key.csv]
Prints Cohen's kappa per label, mean over the 8 event types (the number we report),
exact-match count and the list of disagreements. With --key, also the test-only kappa.
"""
import argparse
import sys
from common import EVENTS, ALL, load, kappa, vec


def kappas(ids, A, B):
    out = {}
    for l in ALL:
        out[l] = kappa([int(A[i][l]) for i in ids], [int(B[i][l]) for i in ids])
    ev = [out[l] for l in EVENTS if out[l] is not None]
    return out, sum(ev) / len(ev), len(ev)


def fmt(x):
    return "  n/a" if x is None else f"{x:5.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--key")
    args = ap.parse_args()
    A, _ = load(args.a); B, _ = load(args.b)
    if set(A) != set(B):
        sys.exit(f"id mismatch: {sorted(set(A) ^ set(B))}")
    for i in A:
        for l in ALL:
            for who, R in (("A", A), ("B", B)):
                if R[i][l] not in ("0", "1"):
                    sys.exit(f"{who} id {i} {l}: not 0/1")
    groups = {"all": sorted(A, key=int)}
    if args.key:
        K, _ = load(args.key)
        for s in ("test", "train"):
            groups[s] = [i for i in groups["all"] if K[i]["split"] == s]
    print(f"{'label':20s} " + " ".join(f"{g:>12s}" for g in groups))
    res = {g: kappas(ids, A, B) for g, ids in groups.items()}
    for l in ALL:
        print(f"{l:20s} " + " ".join(f"{fmt(res[g][0][l]):>12s}" for g in groups))
    print(f"{'MEAN (8 events)':20s} " + " ".join(f"{res[g][1]:12.3f}" for g in groups))
    for g, ids in groups.items():
        ex = sum(vec(A[i], ALL) == vec(B[i], ALL) for i in ids)
        print(f"{g}: n={len(ids)}  exact matches {ex}/{len(ids)}  labels in mean: {res[g][2]}")
    print("\nDisagreements:")
    for i in groups["all"]:
        if vec(A[i], ALL) != vec(B[i], ALL):
            la = "+".join(l for l in ALL if A[i][l] == "1")
            lb = "+".join(l for l in ALL if B[i][l] == "1")
            print(f"  #{i:>4s} {A[i]['ticker']:5s} A={la:22s} B={lb:22s} {A[i]['headline'][:70]}")


if __name__ == "__main__":
    main()
