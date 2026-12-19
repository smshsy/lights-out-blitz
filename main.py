import sys
from functools import lru_cache


@lru_cache(maxsize=None)
def build(h, w):
    # Equation rows over GF(2): pressing cell j toggles itself and neighbours.
    n = h * w
    eqs = []
    for r in range(h):
        for c in range(w):
            mask = 0
            for dr, dc in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < h and 0 <= cc < w:
                    mask |= 1 << (rr * w + cc)
            eqs.append(mask)
    # Gaussian elimination to reduced row echelon form, tracking row ops.
    rows = eqs[:]
    ops = [1 << i for i in range(n)]
    pivots = []
    rank = 0
    for col in range(n):
        piv = -1
        for r in range(rank, n):
            if (rows[r] >> col) & 1:
                piv = r
                break
        if piv == -1:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        ops[rank], ops[piv] = ops[piv], ops[rank]
        for r in range(n):
            if r != rank and ((rows[r] >> col) & 1):
                rows[r] ^= rows[rank]
                ops[r] ^= ops[rank]
        pivots.append(col)
        rank += 1
    pivot_set = set(pivots)
    free = [c for c in range(n) if c not in pivot_set]
    # Null-space basis vectors (press patterns that change nothing).
    basis = []
    for f in free:
        vec = 1 << f
        for i, p in enumerate(pivots):
            if (rows[i] >> f) & 1:
                vec |= 1 << p
        basis.append(vec)
    return tuple(rows), tuple(ops), tuple(pivots), tuple(basis), rank


def solve_board(h, w, lit):
    rows, ops, pivots, basis, rank = build(h, w)
    n = h * w
    # Consistency: rows below rank must have zero RHS.
    sol = 0
    for i in range(n):
        rhs = bin(ops[i] & lit).count("1") & 1
        if i < rank:
            if rhs:
                sol |= 1 << pivots[i]
        elif rhs:
            return -1
    best = bin(sol).count("1")
    # Enumerate null-space combinations for the minimum press count.
    for combo in range(1, 1 << len(basis)):
        cand = sol
        m = combo
        j = 0
        while m:
            if m & 1:
                cand ^= basis[j]
            m >>= 1
            j += 1
        cnt = bin(cand).count("1")
        if cnt < best:
            best = cnt
    return best


def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    it = iter(data)
    t = int(next(it))
    out = []
    for _ in range(t):
        h = int(next(it)); w = int(next(it))
        lit = 0
        for r in range(h):
            line = next(it).strip()
            for c, ch in enumerate(line[:w]):
                if ch == "1":
                    lit |= 1 << (r * w + c)
        out.append(str(solve_board(h, w, lit)))
    sys.stdout.write("\n".join(out))


if __name__ == "__main__":
    main()
