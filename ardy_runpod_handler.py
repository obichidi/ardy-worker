"""
RunPod serverless handler for NVIDIA ARDY text-to-motion.

ARDY (github.com/nv-tlabs/ardy, Apache-2.0 / NVIDIA Open Model License)
generates 3D human motion from text via autoregressive diffusion. It outputs
npz motion (local_rot_mats [T,J,3,3] + root_positions [T,3] + fps against one
of its skeletons, e.g. cskel27). The Gothos pipeline speaks BVH, so this
handler converts in-worker and returns BVH text directly.

Input:
  {prompt: str, duration?: float (2-30, default 5), seed?: int,
   model?: str (default "core"), cfg_weight?: float}

Output:
  {bvh: str, fps: float, duration: float, joints: int, prompt: str,
   fk_error_m: float}   # fk_error_m = round-trip FK sanity check (meters)

Conversion strategy (deliberately independent of ARDY attribute names):
  Rest offsets are derived NUMERICALLY by running the model skeleton's own
  fk() with identity rotations and a zero root — offset[j] = rest[j] -
  rest[parent[j]]. Local rotation matrices are then written verbatim as
  BVH Euler ZXY (BVH composes channels left-to-right, matching R = Rz·Rx·Ry).
  Units: ARDY works in meters; BVH is written in centimeters (x100), the
  convention ARDY's own bvh loader assumes (it converts cm -> m on read) and
  the one the Gothos BVH library uses.

BVH output size: 10s @ 30fps, 27 joints ≈ a few hundred KB — under RunPod's
output cap, so no chunking (unlike OmniVoice audio).
"""

import os
import time
import traceback

import numpy as np
import torch

MODEL_NAME = os.getenv("ARDY_MODEL", "core")
_GEN = None  # lazy singleton


# ─────────────────────────── math helpers ───────────────────────────

def _mat_to_euler_zxy_deg(m: np.ndarray) -> tuple[float, float, float]:
    """Decompose a rotation matrix as R = Rz·Rx·Ry, returning degrees.

    For R = Rz(c)·Rx(a)·Ry(b):
      R[2,1] = sin(a)
      R[0,1] = -cos(a)·sin(c),  R[1,1] = cos(a)·cos(c)
      R[2,0] = -cos(a)·sin(b)?  — derived below from the composed matrix:
        R = | cb·cc - sa·sb·sc,  -ca·sc,  sb·cc + sa·cb·sc |
            | cb·sc + sa·sb·cc,   ca·cc,  sb·sc - sa·cb·cc |
            | -ca·sb,             sa,     ca·cb            |
      (a=x, b=y, c=z; s=sin, c=cos)
    So: x = asin(R[2,1]); z = atan2(-R[0,1], R[1,1]); y = atan2(-R[2,0], R[2,2]).
    Gimbal lock (|R[2,1]|≈1): fold y into z.
    """
    sx = float(np.clip(m[2, 1], -1.0, 1.0))
    x = np.arcsin(sx)
    # atan2 of the cos(x)-scaled terms stays numerically exact arbitrarily
    # close to the pole (the ratios are what matter), so only fall back when
    # cos(x) is truly zero — a wider band (e.g. 0.9999) injects ~0.015 error.
    if abs(sx) < 1.0 - 1e-12:
        z = np.arctan2(-m[0, 1], m[1, 1])
        y = np.arctan2(-m[2, 0], m[2, 2])
    else:
        z = np.arctan2(m[1, 0], m[0, 0])
        y = 0.0
    return float(np.degrees(z)), float(np.degrees(x)), float(np.degrees(y))


def _euler_zxy_deg_to_mat(z: float, x: float, y: float) -> np.ndarray:
    rz, rx, ry = np.radians([z, x, y])

    def _rx(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    def _ry(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    def _rz(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    return _rz(rz) @ _rx(rx) @ _ry(ry)


# ─────────────────────────── skeleton probing ───────────────────────────

def _skeleton_for(nbjoints: int):
    # SKELETON_BY_NBJOINTS is local to scripts/visualize.py upstream; the
    # classes themselves are the public surface of ardy.skeleton.
    from ardy.skeleton import (  # type: ignore
        CoreSkeleton27, G1Skeleton34, SOMASkeleton30, SOMASkeleton77,
    )
    by_joints = {27: CoreSkeleton27, 30: SOMASkeleton30, 34: G1Skeleton34, 77: SOMASkeleton77}
    if nbjoints not in by_joints:
        raise RuntimeError(f"unsupported joint count {nbjoints}; expected {sorted(by_joints)}")
    return by_joints[nbjoints]()


def _joint_names(skel) -> list[str]:
    for attr in ("bone_order_names", "joint_names", "names"):
        v = getattr(skel, attr, None)
        if v is not None:
            return [str(n) for n in v]
    raise RuntimeError("could not find joint names on the ARDY skeleton")


def _parents(skel) -> list[int]:
    for attr in ("joint_parents", "parents", "parent_idx"):
        v = getattr(skel, attr, None)
        if v is not None:
            return [int(p) for p in (v.tolist() if hasattr(v, "tolist") else v)]
    raise RuntimeError("could not find parent indices on the ARDY skeleton")


def _rest_positions(skel, nbjoints: int) -> np.ndarray:
    """Rest global joint positions via the skeleton's own fk() at identity."""
    eye = torch.eye(3).expand(1, nbjoints, 3, 3).contiguous()
    root = torch.zeros(1, 3)
    out = skel.fk(eye, root)
    # fk returns (global rots, posed joints, ...) — find the [1, J, 3] tensor.
    for t in (out if isinstance(out, (tuple, list)) else [out]):
        if torch.is_tensor(t) and t.shape[-1] == 3 and t.dim() == 3 and t.shape[1] == nbjoints:
            return t[0].cpu().numpy()
    raise RuntimeError(f"could not locate posed joints in fk() output: {[getattr(t, 'shape', None) for t in out]}")


# ─────────────────────────── BVH writer ───────────────────────────

def motion_to_bvh(local_rot_mats: np.ndarray, root_positions: np.ndarray, fps: float) -> tuple[str, float]:
    """Convert ARDY npz motion arrays to BVH text (centimeters, Euler ZXY).

    Returns (bvh_text, fk_error_m): fk_error_m is the max joint-position error
    (meters) between the skeleton's own fk() and an independent FK re-run from
    the values written to the BVH — a round-trip proof the file is faithful.
    """
    T, J = local_rot_mats.shape[0], local_rot_mats.shape[1]
    skel = _skeleton_for(J)
    names = _joint_names(skel)
    parents = _parents(skel)
    rest = _rest_positions(skel, J)  # [J, 3] meters

    order = list(range(J))  # BVH hierarchy in skeleton bone order
    children = {j: [k for k in order if parents[k] == j] for j in order}
    roots = [j for j in order if parents[j] < 0]
    if len(roots) != 1:
        raise RuntimeError(f"expected 1 root joint, found {len(roots)}")
    root_j = roots[0]

    # Hierarchy — DFS in bone order; offsets = rest deltas in cm.
    lines = ["HIERARCHY"]
    flat: list[int] = []  # channel order

    def _write(j: int, depth: int):
        ind = "  " * depth
        off = (rest[j] - (rest[parents[j]] if parents[j] >= 0 else np.zeros(3))) * 100.0
        kw = "ROOT" if parents[j] < 0 else "JOINT"
        # BVH joint names must not contain whitespace
        name = str(names[j]).replace(" ", "_")
        lines.append(f"{ind}{kw} {name}")
        lines.append(ind + "{")
        lines.append(f"{ind}  OFFSET {off[0]:.5f} {off[1]:.5f} {off[2]:.5f}")
        chan = "6 Xposition Yposition Zposition Zrotation Xrotation Yrotation" if parents[j] < 0 else "3 Zrotation Xrotation Yrotation"
        lines.append(f"{ind}  CHANNELS {chan}")
        flat.append(j)
        kids = children[j]
        if kids:
            for k in kids:
                _write(k, depth + 1)
        else:
            lines.append(f"{ind}  End Site")
            lines.append(ind + "  {")
            lines.append(f"{ind}    OFFSET 0.00000 0.00000 0.00000")
            lines.append(ind + "  }")
        lines.append(ind + "}")

    _write(root_j, 0)

    lines.append("MOTION")
    lines.append(f"Frames: {T}")
    lines.append(f"Frame Time: {1.0 / fps:.7f}")

    eulers = np.zeros((T, J, 3))
    for f in range(T):
        vals = []
        for j in flat:
            if j == root_j:
                p = root_positions[f] * 100.0
                vals += [f"{p[0]:.5f}", f"{p[1]:.5f}", f"{p[2]:.5f}"]
            z, x, y = _mat_to_euler_zxy_deg(local_rot_mats[f, j])
            eulers[f, j] = (z, x, y)
            vals += [f"{z:.5f}", f"{x:.5f}", f"{y:.5f}"]
        lines.append(" ".join(vals))

    # Round-trip sanity: independent FK from the written Euler/offset values
    # vs the model skeleton's own fk(), on a few frames.
    check_frames = list({0, T // 2, T - 1})
    lr = torch.from_numpy(local_rot_mats[check_frames]).float()
    rp = torch.from_numpy(root_positions[check_frames]).float()
    out = skel.fk(lr, rp)
    ref = None
    for t in (out if isinstance(out, (tuple, list)) else [out]):
        if torch.is_tensor(t) and t.dim() == 3 and t.shape[-1] == 3 and t.shape[1] == J:
            ref = t.cpu().numpy()
            break
    err = 0.0
    if ref is not None:
        for fi, f in enumerate(check_frames):
            g_rot = {root_j: _euler_zxy_deg_to_mat(*eulers[f, root_j])}
            g_pos = {root_j: root_positions[f]}
            stack = list(children[root_j])
            while stack:
                j = stack.pop()
                pj = parents[j]
                g_rot[j] = g_rot[pj] @ _euler_zxy_deg_to_mat(*eulers[f, j])
                g_pos[j] = g_pos[pj] + g_rot[pj] @ (rest[j] - rest[pj])
                stack += children[j]
            mine = np.stack([g_pos[j] for j in order])
            err = max(err, float(np.abs(mine - ref[fi]).max()))

    return "\n".join(lines) + "\n", err


# ─────────────────────────── generation ───────────────────────────

def _get_generator():
    """Load the ARDY model once per worker. Kept import-late so the container
    can boot (and report errors) even while weights download."""
    global _GEN
    if _GEN is None:
        from ardy.model.load_model import load_model  # type: ignore
        _GEN = load_model(MODEL_NAME)
    return _GEN


def _generate_npz(prompt: str, duration: float, seed, cfg_weight) -> dict:
    """Run generation via ARDY's CLI script — the most stable public surface —
    and load the resulting npz arrays."""
    import subprocess
    import tempfile

    out_stem = os.path.join(tempfile.mkdtemp(), "motion")
    cmd = [
        "python", "/opt/ardy-src/scripts/generate.py", prompt,
        "--duration", str(duration),
        "--model", MODEL_NAME,
        "--output", out_stem,
    ]
    if seed is not None:
        cmd += ["--seed", str(int(seed))]
    if cfg_weight is not None:
        cmd += ["--cfg_weight", str(float(cfg_weight))]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"ardy generate failed: {proc.stderr[-2000:]}")

    npz_path = out_stem + ".npz"
    if not os.path.exists(npz_path):
        # generate.py may suffix sample indices; take the first npz produced.
        d = os.path.dirname(out_stem)
        cands = sorted(f for f in os.listdir(d) if f.endswith(".npz"))
        if not cands:
            raise RuntimeError(f"no npz produced (stdout: {proc.stdout[-500:]})")
        npz_path = os.path.join(d, cands[0])

    data = np.load(npz_path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def handler(job):
    t0 = time.time()
    try:
        inp = job.get("input") or {}
        prompt = (inp.get("prompt") or "").strip()
        if not prompt:
            return {"error": "prompt is required"}
        duration = max(2.0, min(30.0, float(inp.get("duration", 5.0))))

        arrays = _generate_npz(prompt, duration, inp.get("seed"), inp.get("cfg_weight"))

        local_rot = arrays.get("local_rot_mats")
        root_pos = arrays.get("root_positions")
        fps = float(arrays.get("fps", 20.0))
        if local_rot is None or root_pos is None:
            return {"error": f"npz missing motion arrays; keys={list(arrays.keys())}"}
        local_rot = np.asarray(local_rot, dtype=np.float64)
        root_pos = np.asarray(root_pos, dtype=np.float64)

        bvh, fk_err = motion_to_bvh(local_rot, root_pos, fps)
        return {
            "bvh": bvh,
            "fps": fps,
            "duration": local_rot.shape[0] / fps,
            "joints": int(local_rot.shape[1]),
            "prompt": prompt,
            "fk_error_m": fk_err,
            "inference_time_seconds": round(time.time() - t0, 2),
        }
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:]}


if __name__ == "__main__":
    import runpod
    runpod.serverless.start({"handler": handler})
