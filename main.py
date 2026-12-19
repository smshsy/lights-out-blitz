import sys


def _precompute(h: int, w: int):
    mask_h = (1 << h) - 1
    col_m = [0] * h
    e_full = [0] * h

    for i in range(h):
        c_prev = 0
        c_cur = 1 << i
        full = c_cur
        for _ in range(w):
            c_next = ((c_cur ^ (c_cur << 1) ^ (c_cur >> 1)) & mask_h) ^ c_prev
            c_prev = c_cur
            c_cur = c_next
            full = (full << h) | c_next
        col_m[i] = c_cur
        e_full[i] = full >> h

    rows = [0] * h
    aug = [1 << r for r in range(h)]
    for c in range(h):
        mc = col_m[c]
        bit_c = 1 << c
        for r in range(h):
            if (mc >> r) & 1:
                rows[r] |= bit_c

    pivot_cols = []
    rank = 0
    for c in range(h):
        bit_c = 1 << c
        pivot = -1
        for r in range(rank, h):
            if rows[r] & bit_c:
                pivot = r
                break
        if pivot == -1:
            continue
        if pivot != rank:
            rows[rank], rows[pivot] = rows[pivot], rows[rank]
            aug[rank], aug[pivot] = aug[pivot], aug[rank]
        prow = rows[rank]
        paug = aug[rank]
        for r in range(h):
            if r != rank and (rows[r] & bit_c):
                rows[r] ^= prow
                aug[r] ^= paug
        pivot_cols.append(c)
        rank += 1

    zero_aug = tuple(aug[rank:])

    rhs_full = [0] * h
    for r, pc in enumerate(pivot_cols):
        a = aug[r]
        epc = e_full[pc]
        while a:
            lsb = a & -a
            rhs_full[lsb.bit_length() - 1] ^= epc
            a ^= lsb

    pivot_set = set(pivot_cols)
    basis = []
    for f in range(h):
        if f in pivot_set:
            continue
        bit_f = 1 << f
        v = e_full[f]
        for r, pc in enumerate(pivot_cols):
            if rows[r] & bit_f:
                v ^= e_full[pc]
        basis.append(v)

    k = len(basis)
    if k == 0:
        all_null = ()
    elif k == 1:
        all_null = (basis[0],)
    else:
        ns = [0]
        for b in basis:
            ns.extend(map(b.__xor__, list(ns)))  # fix: snapshot, else map reads growing list forever
        all_null = tuple(ns)

    return mask_h, zero_aug, tuple(rhs_full), all_null


def main() -> None:
    data = sys.stdin.buffer.read().split()
    if not data:
        return

    t = int(data[0])
    idx = 1
    cache = {}
    out = []
    bc = int.bit_count

    for _ in range(t):
        H = int(data[idx])
        W = int(data[idx + 1])
        idx += 2

        if H <= W:
            h, w = H, W
            cols = [0] * W
            bit = 1
            for r in range(H):
                row = data[idx + r]
                for c in range(W):
                    if row[c] & 1:
                        cols[c] |= bit
                bit <<= 1
        else:
            h, w = W, H
            cols = [int(data[idx + r], 2) for r in range(H)]
        idx += H

        if not any(cols):
            out.append("0")
            continue

        key = (h, w)
        entry = cache.get(key)
        if entry is None:
            entry = _precompute(h, w)
            cache[key] = entry
        mask_h, zero_aug, rhs_full, all_null = entry

        c_prev = 0
        c_cur = 0
        p_full = 0
        for c in cols:
            c_next = c ^ ((c_cur ^ (c_cur << 1) ^ (c_cur >> 1)) & mask_h) ^ c_prev
            c_prev = c_cur
            c_cur = c_next
            p_full = (p_full << h) | c_next
        rhs = c_cur

        if zero_aug:
            ok = True
            for a in zero_aug:
                if (a & rhs).bit_count() & 1:
                    ok = False
                    break
            if not ok:
                out.append("-1")
                continue

        sol = p_full >> h
        tmp = rhs
        while tmp:
            lsb = tmp & -tmp
            sol ^= rhs_full[lsb.bit_length() - 1]
            tmp ^= lsb

        n = len(all_null)
        if n == 0:
            best = sol.bit_count()
        elif n == 1:
            w0 = sol.bit_count()
            w1 = (sol ^ all_null[0]).bit_count()
            best = w0 if w0 < w1 else w1
        else:
            best = min(map(bc, map(sol.__xor__, all_null)))

        out.append(str(best))

    sys.stdout.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
