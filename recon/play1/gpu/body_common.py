"""Body-model helpers for the v4 player: Meta's Momentum Human Rig (MHR, Apache-2.0) and small geometry tools.

MHR conventions used here
  * mhr(identity[B,45], model_params[B,204], expr[B,72]) -> verts [B,18439,3] (cm), skel_state [B,127,8]
  * model_params = [global_trans*10 (3) | global_rot (3) | body+hands (130) | scales (68)]
  * Native frame: y up, centimetres. We always keep MHR's own global trans/rot at zero and place the body in the
    court with our own rotation R and translation T:   X_court = R @ (v_native / 100) + T
"""
import os

import torch
import torch.nn.functional as F

N_PARAMS = 204
BODY = slice(6, 136)        # local joint parameters (body + hands): view-independent
SCALES = slice(136, 204)    # bone-length scales: one person, shared by all frames


def load_mhr(path, device):
    m = torch.jit.load(path, map_location=device)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def mhr_forward(mhr, shape, params):
    """shape [B,45], params [B,204] with global trans/rot zero -> verts [B,V,3] m, joints [B,127,3] m (native frame)."""
    B = params.shape[0]
    expr = torch.zeros(B, 72, device=params.device, dtype=params.dtype)
    v, s = mhr(shape.expand(B, -1), params, expr)
    return v / 100.0, s[..., :3] / 100.0


def rot6d_to_matrix(x):
    a, b = x[..., :3], x[..., 3:]
    a = F.normalize(a, dim=-1)
    b = F.normalize(b - (a * b).sum(-1, keepdim=True) * a, dim=-1)
    return torch.stack([a, b, torch.cross(a, b, dim=-1)], -2)   # rows


def matrix_to_rot6d(R):
    return torch.cat([R[..., 0, :], R[..., 1, :]], -1)


def axis_angle_to_matrix(v):
    th = v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    k = v / th
    K = torch.zeros(*v.shape[:-1], 3, 3, device=v.device, dtype=v.dtype)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K = K - K.transpose(-1, -2)
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    I = torch.eye(3, device=v.device, dtype=v.dtype).expand(K.shape)
    return I + s * K + (1 - c) * (K @ K)


def matrix_to_quat(R):
    """[...,3,3] -> [...,4] (w,x,y,z), numerically safe branchless version."""
    m = R
    w = torch.sqrt((1 + m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]).clamp(min=1e-8)) / 2
    x = torch.sqrt((1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2]).clamp(min=1e-8)) / 2
    y = torch.sqrt((1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2]).clamp(min=1e-8)) / 2
    z = torch.sqrt((1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2]).clamp(min=1e-8)) / 2
    x = torch.copysign(x, m[..., 2, 1] - m[..., 1, 2])
    y = torch.copysign(y, m[..., 0, 2] - m[..., 2, 0])
    z = torch.copysign(z, m[..., 1, 0] - m[..., 0, 1])
    return F.normalize(torch.stack([w, x, y, z], -1), dim=-1)


def quat_to_matrix(q):
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def kabsch(A, B):
    """Rigid R,T (no scale) with R @ A_i + T ~= B_i. A,B: [N,3]."""
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, S, Vt = torch.linalg.svd(H)
    d = torch.sign(torch.det(Vt.T @ U.T))
    D = torch.diag(torch.tensor([1.0, 1.0, float(d)], device=A.device, dtype=A.dtype))
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def project(K, V, X):
    """K [C,3,3], V [C,4,4] cam_from_court, X [...,N,3] court -> uv [C,...,N,2], depth [C,...,N]."""
    Xc = torch.einsum("cij,...nj->c...ni", V[:, :3, :3], X) + V[:, :3, 3].reshape(-1, *([1] * (X.dim() - 1)), 3)
    z = Xc[..., 2]
    xy = Xc[..., :2] / z.clamp(min=1e-3)[..., None]
    f = K[:, [0, 1], [0, 1]].reshape(-1, *([1] * (X.dim() - 1)), 2)
    c = K[:, [0, 1], [2, 2]].reshape(-1, *([1] * (X.dim() - 1)), 2)
    return xy * f + c, z


def face_frames(verts, faces):
    """Per-triangle orthonormal frame (rows: e1, e2, n) and area. verts [V,3] or [B,V,3]."""
    v0, v1, v2 = verts[..., faces[:, 0], :], verts[..., faces[:, 1], :], verts[..., faces[:, 2], :]
    e1 = F.normalize(v1 - v0, dim=-1)
    n = torch.cross(v1 - v0, v2 - v0, dim=-1)
    area = n.norm(dim=-1) / 2
    n = F.normalize(n, dim=-1)
    e2 = torch.cross(n, e1, dim=-1)
    return torch.stack([e1, e2, n], -2), area, (v0, v1, v2)


def find_mhr(root):
    """mhr_model.pt ships inside the SAM 3D Body checkpoint folder (assets/) and in MHR's own release."""
    for p in (os.path.join(root, "assets", "mhr_model.pt"), os.path.join(root, "mhr_model.pt")):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"mhr_model.pt not found under {root}")
