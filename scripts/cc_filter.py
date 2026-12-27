#!/usr/bin/env python3
"""Connected-component ghost filter for binary PLY point clouds (numpy only).

Voxelize at `vox` units, label 26-connected components of occupied voxels,
and drop every point whose component holds fewer than `min_pts` points.

Rationale: real scene geometry forms giant connected components (surfaces are
dense and contiguous), while reconstruction ghosts — crowd mismatches, light
halos, stray specks floating in voids — are tiny isolated components. Adaptive
radius filters (radius_filter.py) miss clustered ghosts; this does not.

Usage: cc_filter.py in.ply out.ply [vox=0.1] [min_pts=100] [--stats-only]
"""
import sys
import numpy as np


def read_ply(path):
    with open(path, 'rb') as f:
        assert f.readline().strip() == b'ply'
        assert b'binary_little_endian' in f.readline()
        n = None
        props = []
        dt = {b'float': '<f4', b'float32': '<f4', b'double': '<f8',
              b'uint': '<u4', b'uchar': 'u1', b'ubyte': 'u1', b'int': '<i4',
              b'short': '<i2', b'ushort': '<u2', b'int8': 'i1'}
        while True:
            line = f.readline().strip()
            if line.startswith(b'element vertex'):
                n = int(line.split()[-1])
            elif line.startswith(b'property '):
                p = line.split()
                props.append((p[2].decode(), dt[p[1]]))
            elif line.startswith(b'end_header'):
                break
        rec = np.dtype([(a, b) for a, b in props])
        data = np.fromfile(f, dtype=rec, count=n)
    return data, rec


def main():
    inp, outp = sys.argv[1], sys.argv[2]
    rest = [a for a in sys.argv[3:] if not a.startswith('--')]
    stats_only = '--stats-only' in sys.argv
    vox = float(rest[0]) if len(rest) > 0 else 0.1
    min_pts = int(rest[1]) if len(rest) > 1 else 100

    data, rec = read_ply(inp)
    X = np.stack([data['x'], data['y'], data['z']], 1)
    N = len(X)
    print(f'loaded {N:,} points from {inp}', flush=True)

    ix = np.floor(X[:, 0] / vox).astype(np.int64)
    iy = np.floor(X[:, 1] / vox).astype(np.int64)
    iz = np.floor(X[:, 2] / vox).astype(np.int64)
    uk, inv = np.unique(np.stack([ix, iy, iz], 1), axis=0, return_inverse=True)
    inv = inv.ravel()
    M = len(uk)
    print(f'{M:,} occupied voxels @ {vox}u', flush=True)

    B = 1 << 20
    assert int(uk.max()) + B < (1 << 21) and int(uk.min()) + B >= 0, 'voxel range exceeds packing'

    def pack(a, b, c):
        return ((a + B) << 42) | ((b + B) << 21) | (c + B)

    ukp = pack(uk[:, 0], uk[:, 1], uk[:, 2])
    order = np.argsort(ukp)
    ukp_s = ukp[order]
    pos_of = np.empty(M, np.int64)
    pos_of[order] = np.arange(M)

    offsets = [(dx, dy, dz)
               for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
               if (dx, dy, dz) != (0, 0, 0)]
    ea_parts, eb_parts = [], []
    for dx, dy, dz in offsets:
        nb = pack(uk[:, 0] + dx, uk[:, 1] + dy, uk[:, 2] + dz)
        pos = np.searchsorted(ukp_s, nb)
        np.clip(pos, 0, M - 1, out=pos)
        hit = ukp_s[pos] == nb
        ii = np.nonzero(hit)[0]
        js = pos_of[pos[ii]]
        m = ii < js  # keep one direction per pair
        ea_parts.append(ii[m])
        eb_parts.append(js[m])
    ea = np.concatenate(ea_parts)
    eb = np.concatenate(eb_parts)
    print(f'{len(ea):,} unique voxel-voxel edges', flush=True)

    parent = list(range(M))

    def find(a):
        r = a
        while parent[r] != r:
            r = parent[r]
        while parent[a] != r:
            parent[a], a = r, parent[a]
        return r

    for a, b in zip(ea.tolist(), eb.tolist()):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    roots = np.fromiter((find(i) for i in range(M)), dtype=np.int64, count=M)

    sizes = np.bincount(roots)
    vox_n = np.bincount(inv, minlength=M)
    comp_n = np.bincount(roots, weights=vox_n.astype(np.float64))
    pt_size = comp_n[roots[inv]]
    n_phantom = int((comp_n == 0).sum())
    print('component stats (points per connected component):')
    for thr in (1, 5, 20, 50, 100, 500, 1000):
        sel = comp_n < thr
        n_pts = int(comp_n[sel].sum())
        n_comp = int(sel.sum()) - n_phantom
        print(f'  comps < {thr:5d} pts: {n_comp:>9,} comps, {n_pts:>10,} points ({100.0 * n_pts / N:.2f}%)')
    if stats_only:
        return

    keep = pt_size >= min_pts
    out = data[keep]
    with open(inp, 'rb') as fi:
        header = b''
        while True:
            line = fi.readline()
            header += line
            if line.startswith(b'end_header'):
                break
    header = header.replace(b'element vertex %d' % N, b'element vertex %d' % len(out))
    with open(outp, 'wb') as f:
        f.write(header)
        out.tofile(f)
    print(f'cutoff min_pts={min_pts}: kept {len(out):,} / {N:,} ({100.0 * len(out) / N:.1f}%) -> {outp}')


if __name__ == '__main__':
    main()