#!/usr/bin/env python3
"""Convert a stripped 3DGS PLY (x,y,z,scale_*,opacity,rot_*,f_dc_*) to .splat.

.splat row = 32 bytes: position 3xf32 | scales 3xf32 | rgba 4xu8 | rot 4xu8.
Rows sorted by importance (scale-product * opacity) descending so the viewer's
progressive loader shows the biggest/most visible splats first.

Usage: ply2splat.py in.ply out.splat [--max N]
"""
import sys, math, struct

SH_C0 = 0.28209479177387814
SZ = {'float': 4, 'double': 8, 'int': 4, 'uint': 4, 'short': 2,
      'ushort': 2, 'uchar': 1, 'int8': 1, 'uint8': 1}


def main(src, dst, max_splats=None):
    with open(src, 'rb') as f:
        head = f.read(1 << 16)
        end = head.index(b'end_header\n') + len(b'end_header\n')
        hdr = head[:end].decode()
        props = [l.split() for l in hdr.split('\n') if l.startswith('property ')]
        names = [p[2] for p in props]
        idx = {n: i for i, n in enumerate(names)}
        row = sum(SZ[p[1]] for p in props)
        fmt = '<' + ''.join({'float': 'f', 'double': 'd', 'int': 'i',
                             'uint': 'I', 'short': 'h', 'ushort': 'H',
                             'uchar': 'B', 'int8': 'b', 'uint8': 'B'}[p[1]]
                            for p in props)
        vc = int([l for l in hdr.split('\n') if l.startswith('element vertex')][0].split()[-1])
        if max_splats:
            vc = min(vc, max_splats)

        # pass 1: read all rows, compute importance, keep needed fields
        recs = []
        f.seek(end)
        CH = 1 << 22
        done = 0
        while done < vc:
            n = min(CH // row + 1, vc - done)
            chunk = f.read(row * n)
            if len(chunk) < row * n:
                raise SystemExit('truncated vertex data')
            for i in range(n):
                v = struct.unpack_from(fmt, chunk, i * row)
                x, y, z = v[idx['x']], v[idx['y']], v[idx['z']]
                s0 = math.exp(v[idx['scale_0']])
                s1 = math.exp(v[idx['scale_1']])
                s2 = math.exp(v[idx['scale_2']])
                op = 1.0 / (1.0 + math.exp(-v[idx['opacity']]))
                r0, r1, r2, r3 = (v[idx['rot_0']], v[idx['rot_1']],
                                  v[idx['rot_2']], v[idx['rot_3']])
                ql = math.sqrt(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3) or 1e-12
                cr = min(255, max(0, (0.5 + SH_C0 * v[idx['f_dc_0']]) * 255))
                cg = min(255, max(0, (0.5 + SH_C0 * v[idx['f_dc_1']]) * 255))
                cb = min(255, max(0, (0.5 + SH_C0 * v[idx['f_dc_2']]) * 255))
                recs.append((s0 * s1 * s2 * op, x, y, z, s0, s1, s2,
                             int(cr), int(cg), int(cb), int(op * 255),
                             int(r0 / ql * 128 + 128), int(r1 / ql * 128 + 128),
                             int(r2 / ql * 128 + 128), int(r3 / ql * 128 + 128)))
            done += n

    recs.sort(key=lambda r: -r[0])
    with open(dst, 'wb') as g:
        out = bytearray()
        for r in recs:
            out += struct.pack('<6f4B4B', r[1], r[2], r[3], r[4], r[5], r[6],
                               r[7], r[8], r[9], r[10],  # rgba (alpha = sigmoid opacity)
                               r[11], r[12], r[13], r[14])
            if len(out) > (1 << 24):
                g.write(out)
                out = bytearray()
        g.write(out)
    import os
    print(f'wrote {dst}: {len(recs)} splats ({os.path.getsize(dst)/1e6:.1f} MB)')


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    mx = None
    if '--max' in sys.argv:
        mx = int(sys.argv[sys.argv.index('--max') + 1])
    main(args[0], args[1], mx)