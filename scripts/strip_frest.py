#!/usr/bin/env python3
"""Strip f_rest_* (higher-order SH) properties from a 3DGS PLY, keeping
x/y/z, rot_*, scale_*, opacity, f_dc_* — the fields web splat viewers use.

Usage: strip_frest.py in.ply out.ply
Rewrites header (binary_le preserved) and copies vertex rows compactly.
"""
import sys, struct

def main(src, dst):
    with open(src, 'rb') as f:
        # parse header
        line_no = 0
        header_lines = []
        magic = f.readline().strip()
        assert magic == b'ply', f'not a ply: {magic!r}'
        fmt = f.readline().strip()
        assert fmt in (b'format binary_little_endian 1.0', b'format binary_little_endian 1.0\n'), fmt
        vertex_count = None
        props = []  # (type, name)
        elem_sizes = {}
        while True:
            line = f.readline()
            if not line:
                raise SystemExit('unexpected EOF in header')
            line_no += 1
            s = line.decode('ascii', 'replace').strip()
            header_lines.append(line)
            if s.startswith('element vertex'):
                vertex_count = int(s.split()[-1])
            elif s.startswith('property ') and vertex_count is not None:
                parts = s.split()
                props.append((parts[1], parts[2]))
            elif s == 'end_header':
                break
            elif s.startswith(('comment', 'format', 'ply', 'element')):
                pass
            else:
                raise SystemExit(f'unexpected header line: {s!r}')
        # 3DGS exports are vertex-only: data starts right after end_header
        data_start = f.tell()

        TYPE_SIZES = {'float': 4, 'double': 8, 'int': 4, 'uint': 4, 'short': 2,
                      'ushort': 2, 'uchar': 1, 'int8': 1, 'uint8': 1}
        keep = [(t, n) for (t, n) in props if not n.startswith('f_rest_')]
        dropped = len(props) - len(keep)
        row_in = sum(TYPE_SIZES[t] for t, _ in props)
        row_out = sum(TYPE_SIZES[t] for t, _ in keep)
        # input byte offset of each kept property within a vertex row
        in_off = {}
        off = 0
        for t, nm in props:
            in_off[nm] = off
            off += TYPE_SIZES[t]
        print(f'vertices={vertex_count} props_in={len(props)} props_out={len(keep)} '
              f'dropped={dropped} row_in={row_in}B row_out={row_out}B')

        # new header
        out_header = [magic, fmt]
        for hl in header_lines:
            s = hl.decode('ascii', 'replace').strip()
            if s.startswith('property ') and vertex_count is not None:
                t, n = s.split()[1], s.split()[2]
                if n.startswith('f_rest_'):
                    continue
            out_header.append(hl)
        with open(dst, 'wb') as g:
            for hl in out_header:
                g.write(hl if hl.endswith(b'\n') else hl + b'\n')
            # stream vertex rows
            CH = 1 << 22
            buf = bytearray(row_in * min(CH // row_in + 1, vertex_count))
            done = 0
            out = bytearray(row_out * 4096)
            op = 0
            while done < vertex_count:
                n = min(CH // row_in + 1, vertex_count - done)
                chunk = f.read(row_in * n)
                if len(chunk) < row_in * n:
                    raise SystemExit('truncated vertex data')
                for i in range(n):
                    base = i * row_in
                    for t, nm in keep:
                        sz = TYPE_SIZES[t]
                        src = base + in_off[nm]
                        out[op:op+sz] = chunk[src:src+sz]
                        op += sz
                    if op + 64 > len(out):
                        g.write(out[:op]); op = 0
                done += n
            g.write(out[:op])
    import os
    print(f'wrote {dst} ({os.path.getsize(dst)/1e6:.1f} MB)')

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])