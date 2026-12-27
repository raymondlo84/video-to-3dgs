#!/usr/bin/env python3
"""Sanity-scan web PLYs: vertex count, bbox, opacity/scale/color stats."""
import struct, math, re, sys

def scan(path, n=2000):
    with open(path, 'rb') as f:
        head = f.read(1 << 16)
    end = head.index(b'end_header\n') + len(b'end_header\n')
    hdr = head[:end].decode()
    vc = int(re.search(r'element vertex (\d+)', hdr).group(1))
    props = [l.split() for l in hdr.split('\n') if l.startswith('property ')]
    names = [p[2] for p in props]
    idx = {nm: i for i, nm in enumerate(names)}
    row = sum({'float': 4, 'uchar': 1}[p[1]] for p in props)
    fmt = '<' + ''.join({'float': 'f', 'uchar': 'B'}[p[1]] for p in props)
    xs = []; ys = []; zs = []; op = []; sc = []; cr = []
    step = max(1, vc // n)
    with open(path, 'rb') as f:
        for k in range(0, vc, step):
            f.seek(end + k * row)
            v = struct.unpack(fmt, f.read(row))
            xs.append(v[idx['x']]); ys.append(v[idx['y']]); zs.append(v[idx['z']])
            op.append(1 / (1 + math.exp(-v[idx['opacity']])))
            sc.append(math.exp(v[idx['scale_0']]))
            cr.append(v[idx['f_dc_0']])
    print(f"{path.split('/')[-1]}: vc={vc} row={row}B sampled={len(xs)}")
    print(f"  x[{min(xs):.2f},{max(xs):.2f}] y[{min(ys):.2f},{max(ys):.2f}] z[{min(zs):.2f},{max(zs):.2f}]")
    print(f"  opacity mean={sum(op)/len(op):.3f} max={max(op):.3f} | "
          f"scale mean={sum(sc)/len(sc):.4f} | f_dc0 mean={sum(cr)/len(cr):.3f}")

for p in sys.argv[1:]:
    scan(p)