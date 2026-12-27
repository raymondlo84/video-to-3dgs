#!/usr/bin/env python3
"""Generate viewer/cameras.js from a COLMAP-derived trajectory JSON.

Conventions (verified analytically against the antimatter15 viewer's own
hardcoded demo cameras and its getViewMatrix()):

  * viewer `cameras[]` entries are camera-to-world (c2w):
      position = camera center C (world coords)
      rotation = R_c2w as a row-major nested 3x3, i.e.
        rows of R_c2w = [right.x, down.x, fwd.x] per column of the axes;
        concretely rotation[i] = [right_i, down_i, fwd_i]
    because getViewMatrix() transposes it: M = [R^T | -R^T t] = w2c.
  * hash `viewMatrix` (and SCENE_DEFAULT_VIEW) is a flat column-major
    world-to-camera (view) matrix:
      [right.x, down.x, fwd.x, 0,  right.y, down.y, fwd.y, 0,
       right.z, down.z, fwd.z, 0,  t.x, t.y, t.z, 1]
    with t = -R_w2c * C.

COLMAP camera axes: x=right, y=down, z=fwd (right-handed).
Trajectory JSON (extract_traj.py): images[] with name, C, fwd, up, q, t;
focal_px; up = scene up in world coords (= -camera y axis).

Usage: make_cameras.py trajectory.json out.js [--width W] [--height H]
                              [--default-image NAME|index] [--every N]
"""
import json, math, sys, argparse


def qvec_to_R(q):
    """COLMAP world->camera rotation from quaternion (w,x,y,z)."""
    w, x, y, z = q
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def norm(a):
    n = math.sqrt(dot(a, a))
    return [x / n for x in a]


def axes_from_traj(im):
    """Camera axes (right, down, fwd) in world coords from a trajectory entry."""
    fwd = norm(im['fwd'])
    down = [-u for u in im['up']]           # COLMAP y = -scene up
    right = norm(cross(down, fwd))          # x = y z
    down = norm(cross(fwd, right))          # re-orthogonalize y = z x
    return right, down, fwd


def view_flat(C, right, down, fwd):
    """Flat column-major world->cam matrix for the viewer hash format."""
    t = [-dot(right, C), -dot(down, C), -dot(fwd, C)]
    return [right[0], down[0], fwd[0], 0,
            right[1], down[1], fwd[1], 0,
            right[2], down[2], fwd[2], 0,
            t[0], t[1], t[2], 1]


def orbit_view(eye, target, up_hint=(0.0, -1.0, 0.0)):
    """Flat world->cam matrix for a synthetic look-at orbit camera."""
    f = norm([target[i] - eye[i] for i in range(3)])
    d0 = [-u for u in up_hint]                       # desired down
    fu = dot(f, d0)
    d = norm([f[i] * fu - d0[i] for i in range(3)])  # project out fwd
    r = norm(cross(d, f))
    d = norm(cross(f, r))
    return view_flat(eye, r, d, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('traj')
    ap.add_argument('out')
    ap.add_argument('--width', type=int, default=1920)
    ap.add_argument('--height', type=int, default=1080)
    ap.add_argument('--default-image', default=None,
                    help='image name or index for the default carousel pose')
    ap.add_argument('--every', type=int, default=1,
                    help='keep every Nth trajectory image')
    args = ap.parse_args()

    d = json.load(open(args.traj))
    images = d['images'][::args.every]
    fx = fy = float(d['focal_px'])

    cams = []
    for i, im in enumerate(images):
        # Viewer convention (derived from getViewMatrix + GPU column-major
        # read): camera.rotation = R_w2c (rows = camera axes in world),
        # camera.position = COLMAP translation t. The viewer builds
        # camToWorld = [R^T | -R^T t], i.e. rotation^T = R_c2w and
        # translation = -R_w2c^T t = camera center C.
        R = qvec_to_R(im['q'])          # R_w2c, row-major nested 3x3
        right, down, fwd = axes_from_traj(im)
        # sanity: rows of R_w2c must equal the camera axes
        for k, ax in enumerate((right, down, fwd)):
            for j in range(3):
                assert abs(ax[j] - R[k][j]) < 1e-3, (im['name'], k, j, ax, R)
        # sanity: camera center C = -R^T t must match the trajectory's C
        for j in range(3):
            Cj = -sum(R[k][j] * im['t'][k] for k in range(3))
            assert abs(Cj - im['C'][j]) < 1e-3, (im['name'], 'C', j, Cj, im['C'])
        cams.append({
            'id': i,
            'img_name': im['name'].rsplit('.', 1)[0],
            'width': args.width,
            'height': args.height,
            'position': [round(x, 6) for x in im['t']],
            'rotation': [[round(x, 6) for x in row] for row in R],
            'fx': round(fx, 4),
            'fy': round(fy, 4),
        })

    if args.default_image is not None:
        sel = None
        for j, im in enumerate(images):
            if im['name'] == args.default_image or str(j) == args.default_image:
                sel = j
                break
        if sel is None:
            sys.exit(f'default image not found: {args.default_image}')
    else:
        sel = len(images) // 2
    im = images[sel]
    right, down, fwd = axes_from_traj(im)
    default_view = view_flat(im['C'], right, down, fwd)

    Cs = [im['C'] for im in images]
    lo = [min(c[i] for c in Cs) for i in range(3)]
    hi = [max(c[i] for c in Cs) for i in range(3)]
    center = [(lo[i] + hi[i]) / 2 for i in range(3)]

    with open(args.out, 'w') as g:
        g.write('// Generated by make_cameras.py from %s — do not edit.\n' % args.traj)
        g.write('// %d cameras (every %dth of %d), fx=fy=%.3f @ %dx%d\n'
                % (len(cams), args.every, len(d['images']), fx, args.width, args.height))
        g.write('window.SCENE_CAMERAS = %s;\n' % json.dumps(cams, separators=(',', ':')))
        g.write('window.SCENE_DEFAULT_VIEW = %s;\n'
                % json.dumps([round(x, 6) for x in default_view]))
        g.write('window.SCENE_INFO = %s;\n' % json.dumps({
            'n_images': len(d['images']), 'kept': len(cams),
            'focal_px': fx, 'width': args.width, 'height': args.height,
            'path_lo': [round(x, 3) for x in lo],
            'path_hi': [round(x, 3) for x in hi],
            'path_center': [round(x, 3) for x in center],
            'default_image': im['name'],
        }))
    print(f'wrote {args.out}: {len(cams)} cameras, default pose from {im["name"]}')
    print(f'path bbox lo={[round(x,2) for x in lo]} hi={[round(x,2) for x in hi]} '
          f'center={[round(x,2) for x in center]}')
    print(f'default_view={default_view}')


if __name__ == '__main__':
    main()