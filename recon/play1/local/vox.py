import numpy as np
def components(occ_idx, shape):
    """6-connected components of occupied voxels (flat indices). Returns list of index arrays, largest first."""
    nx, ny, nz = shape; S = set(occ_idx.tolist()); comps = []
    while S:
        seed = S.pop(); stack = [seed]; comp = [seed]
        while stack:
            v = stack.pop(); z = v % nz; y = (v // nz) % ny; x = v // (ny * nz)
            for d, okk in ((1, z < nz - 1), (-1, z > 0), (nz, y < ny - 1), (-nz, y > 0), (ny * nz, x < nx - 1), (-ny * nz, x > 0)):
                w = v + d
                if okk and w in S: S.remove(w); stack.append(w); comp.append(w)
        comps.append(np.array(comp))
    return sorted(comps, key=len, reverse=True)
