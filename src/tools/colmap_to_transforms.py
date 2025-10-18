import argparse
import math
from pathlib import Path
from typing import Dict, Tuple, List
import json


def parse_cameras_txt(path: Path) -> Dict[int, dict]:
    cams = {}
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            # CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS...
            toks = line.split()
            cam_id = int(toks[0])
            model = toks[1]
            width = int(toks[2])
            height = int(toks[3])
            params = list(map(float, toks[4:]))
            cams[cam_id] = dict(model=model, width=width, height=height, params=params)
    return cams


def qvec2rotmat(qw, qx, qy, qz):
    # normalized quaternion to rotation matrix
    R = [
        [1 - 2*qy*qy - 2*qz*qz, 2*qx*qy - 2*qz*qw,     2*qx*qz + 2*qy*qw],
        [2*qx*qy + 2*qz*qw,     1 - 2*qx*qx - 2*qz*qz, 2*qy*qz - 2*qx*qw],
        [2*qx*qz - 2*qy*qw,     2*qy*qz + 2*qx*qw,     1 - 2*qx*qx - 2*qy*qy],
    ]
    return R


def parse_images_txt(path: Path) -> List[dict]:
    images = []
    with open(path, 'r') as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith('#')]
    # images.txt uses two lines per image when points are present; we only need the first of each pair
    i = 0
    while i < len(lines):
        toks = lines[i].split()
        img_id = int(toks[0])
        qw, qx, qy, qz = map(float, toks[1:5])
        tx, ty, tz = map(float, toks[5:8])
        cam_id = int(toks[8])
        name = toks[9]
        images.append(dict(id=img_id, q=(qw,qx,qy,qz), t=(tx,ty,tz), cam_id=cam_id, name=name))
        i += 1
        # skip points line if present
        if i < len(lines) and len(lines[i].split()) > 10:
            i += 1
    return images


def camera_angle_x_from_cam(cam: dict) -> float:
    model = cam['model']
    w = cam['width']
    params = cam['params']
    if model in ('SIMPLE_PINHOLE', 'PINHOLE'):
        fx = params[0]
    elif model in ('SIMPLE_RADIAL', 'RADIAL', 'OPENCV', 'OPENCV_FISHEYE', 'FULL_OPENCV'):
        fx = params[0]
    else:
        # fallback best-effort
        fx = params[0]
    return 2 * math.atan(0.5 * w / fx)


def world_to_camera_to_c2w(R: List[List[float]], t: Tuple[float,float,float]):
    # Given world-to-camera: x_cam = R * x_world + t
    # camera-to-world: R_cw = R^T, t_cw = -R^T t
    Rt = [[R[0][0], R[1][0], R[2][0]],
          [R[0][1], R[1][1], R[2][1]],
          [R[0][2], R[1][2], R[2][2]]]
    tx, ty, tz = t
    t_cw = [-(Rt[0][0]*tx + Rt[0][1]*ty + Rt[0][2]*tz),
            -(Rt[1][0]*tx + Rt[1][1]*ty + Rt[1][2]*tz),
            -(Rt[2][0]*tx + Rt[2][1]*ty + Rt[2][2]*tz)]
    # build 4x4
    m = [
        [Rt[0][0], Rt[0][1], Rt[0][2], t_cw[0]],
        [Rt[1][0], Rt[1][1], Rt[1][2], t_cw[1]],
        [Rt[2][0], Rt[2][1], Rt[2][2], t_cw[2]],
        [0, 0, 0, 1],
    ]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sparse', type=str, required=True, help='Path to COLMAP model TXT folder (contains cameras.txt, images.txt)')
    ap.add_argument('--images', type=str, required=True, help='Path to image folder used by COLMAP')
    ap.add_argument('--out', type=str, required=True, help='Output transforms json path')
    ap.add_argument('--scale', type=float, default=1.0, help='Optional scene scale factor')
    args = ap.parse_args()

    sparse = Path(args.sparse)
    images_dir = Path(args.images)
    cams = parse_cameras_txt(sparse / 'cameras.txt')
    imgs = parse_images_txt(sparse / 'images.txt')

    # assume single camera for simplicity
    cam_meta = cams[imgs[0]['cam_id']]
    angle_x = camera_angle_x_from_cam(cam_meta)

    frames = []
    for im in imgs:
        qw,qx,qy,qz = im['q']
        tx,ty,tz = im['t']
        R = qvec2rotmat(qw,qx,qy,qz)
        c2w = world_to_camera_to_c2w(R, (tx,ty,tz))
        # file path relative to dataset root
        img_path = images_dir / im['name']
        rel = img_path.name  # keep simple; loader will join with root
        frames.append({
            'file_path': str(Path('train') / rel) if (images_dir.name == 'train') else rel,
            'transform_matrix': c2w
        })

    out = {
        'camera_angle_x': angle_x,
        'frames': frames,
        'scale': args.scale
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f'Wrote {args.out} with {len(frames)} frames')


if __name__ == '__main__':
    main()
