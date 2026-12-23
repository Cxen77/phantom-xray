"""Joint refinement of a room scan (bundle adjustment), used by room_map.py.

frames: [{K (fx, fy, cx, cy), R (camera <- world), C (centre), kp (N, 2)}];  x_cam = R (X - C).
"""
import cv2
import numpy as np

MIN_TRACK_DEG = 1.2        # a point must be seen from directions at least this far apart


def kmat(K):
    fx, fy, cx, cy = K
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)


def add_at(idx, v, n):
    """Sum of the rows of v that share an index (much faster than np.add.at)."""
    f = v.reshape(len(v), -1)
    return np.stack([np.bincount(idx, f[:, k], n) for k in range(f.shape[1])], 1).reshape((n,) + v.shape[1:])


def tracks(frames, pairs):
    """Join matches (i, j, features of i, features of j): the same spot seen in many key images.
    Returns (offset of each frame's features, frame of each feature, feature groups)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    off = np.cumsum([0] + [len(f["kp"]) for f in frames])
    a = np.concatenate([off[i] + x for i, _, x, _ in pairs])
    b = np.concatenate([off[j] + y for _, j, _, y in pairs])
    _, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(off[-1], off[-1])), directed=False)
    fid = np.repeat(np.arange(len(frames)), np.diff(off))
    order = np.lexsort((fid, lab))
    out = []
    for g in np.split(order, np.flatnonzero(np.diff(lab[order])) + 1):
        if len(g) >= 2:
            g = g[np.unique(fid[g], return_index=True)[1]]            # one feature per picture
            if len(g) >= 2:
                out.append(g)
    return off, fid, out


def triangulate(groups, uv, fid, frames, px):
    """Points from all their views; a view more than px off is dropped. Returns (points, point of each observation, feature of each)."""
    P = np.array([kmat(f["K"]) @ np.hstack([f["R"], -(f["R"] @ f["C"])[:, None]]) for f in frames])
    Cs = np.array([f["C"] for f in frames])
    by = {}
    for g in groups:
        by.setdefault(len(g), []).append(g)
    X, obs_p, obs_i, n = [np.zeros((0, 3))], [np.zeros(0, int)], [np.zeros(0, int)], 0
    for L, gs in by.items():                                          # all groups with the same number of views at once
        g = np.array(gs)
        Pg, z = P[fid[g]], uv[g]
        rows = np.stack([z[..., :1] * Pg[:, :, 2] - Pg[:, :, 0], z[..., 1:] * Pg[:, :, 2] - Pg[:, :, 1]], 2)
        rows /= np.linalg.norm(rows, axis=3, keepdims=True)
        use = np.ones(g.shape, bool)
        for _ in range(3):
            x = np.linalg.svd((rows * use[..., None, None]).reshape(len(g), 2 * L, 4), full_matrices=2 * L < 4)[2][:, -1]
            x = x[:, :3] / np.where(np.abs(x[:, 3:]) > 1e-9, x[:, 3:], 1e-9)
            q = np.einsum("nvij,nj->nvi", Pg, np.hstack([x, np.ones((len(x), 1))]))
            e = np.where(q[..., 2] > 0.2, np.linalg.norm(q[..., :2] / np.maximum(q[..., 2:], 1e-6) - z, axis=2), 1e3)
            new = e < px
            if (new == use).all():
                break
            use = new & (new.sum(1, keepdims=True) >= 2)
        use = use & (e < px)
        v = x[:, None] - Cs[fid[g]]
        d = np.linalg.norm(v, axis=2)
        v = v / d[..., None]
        cos = np.einsum("nai,nbi->nab", v, v)
        cos = np.where(use[:, :, None] & use[:, None, :], cos, 1.0).reshape(len(g), -1).min(1)
        ok = (use.sum(1) >= 2) & (np.where(use, d, 1e9).min(1) < 15) & (cos < np.cos(np.radians(MIN_TRACK_DEG)))
        k = np.flatnonzero(ok)
        X.append(x[k])
        r, c = np.nonzero(use[k])
        obs_p.append(n + r)
        obs_i.append(g[k][r, c])
        n += len(k)
    return np.vstack(X), np.concatenate(obs_p), np.concatenate(obs_i)


def adjust(frames, X, op, oi, uv, fid, iters=12, s_pos=0.04, s_yaw=1.0, s_tilt=0.3, px=1.5, links=None):
    """Move key image poses and points together until the pictures agree (Levenberg-Marquardt, Schur complement).

    The poses the phone reported (R0, C0) hold everything in place: position +- s_pos metres, direction +- s_yaw degrees,
    gravity +- s_tilt degrees. So the map keeps its size, its origin and its upright.
    links: motion between two key images as the phone measured it, (i, j, turn camera j <- i, position of j seen from i, +- metres,
    +- radians). A phone knows its last step far better than its place after a long walk: with links the place can be held loosely,
    so the drift of the scan walk is taken out instead of being built into the map.
    Returns (R, C, X, median reprojection error in pixels)."""
    from scipy.sparse import csr_matrix
    n, m = len(frames), len(X)
    K = np.array([f["K"] for f in frames])
    R0, C0 = np.array([f.get("R0", f["R"]) for f in frames]), np.array([f.get("C0", f["C"]) for f in frames])
    R, C, X = np.array([f["R"] for f in frames]), np.array([f["C"] for f in frames]), X.copy()
    of, z = fid[oi], uv[oi]
    wa, wc = 1 / np.radians([s_tilt, s_tilt, s_yaw]) ** 2, 1 / s_pos ** 2
    i3 = np.arange(3)
    br = (6 * of[:, None, None] + np.arange(6)[None, :, None] + np.zeros((1, 1, 3), int)).ravel()      # places of the 6x3 blocks
    bc = (3 * op[:, None, None] + np.arange(3)[None, None, :] + np.zeros((1, 6, 1), int)).ravel()

    def view(R, C, X):
        d = X[op] - C[of]
        c = np.einsum("nij,nj->ni", R[of], d)
        zc = np.maximum(c[:, 2], 0.05)
        return np.stack([K[of, 0] * c[:, 0] / zc + K[of, 2], K[of, 1] * c[:, 1] / zc + K[of, 3]], 1) - z, c, zc, d

    def turn_back(R):
        """World-axis turn t with R = R0 exp(-[t]x) (small), i.e. how far each frame has been turned."""
        D = np.einsum("nji,njk->nik", R, R0)
        return 0.5 * np.stack([D[:, 2, 1] - D[:, 1, 2], D[:, 0, 2] - D[:, 2, 0], D[:, 1, 0] - D[:, 0, 1]], 1)

    if links:
        li, lj = np.array([k[0] for k in links]), np.array([k[1] for k in links])
        lM, lv = np.array([k[2] for k in links]), np.array([k[3] for k in links])
        lwp, lwr = np.array([k[4] for k in links]) ** -2.0, np.array([k[5] for k in links]) ** -2.0

    def step_error(R, C):
        """How far the motion between linked key images is from what the phone measured: (position, turn, how much each link counts)."""
        ep = np.einsum("nij,nj->ni", R[li], C[lj] - C[li]) - lv
        D = np.einsum("nij,nkj,nlk->nil", R[lj], R[li], lM)
        er = 0.5 * np.stack([D[:, 2, 1] - D[:, 1, 2], D[:, 0, 2] - D[:, 2, 0], D[:, 1, 0] - D[:, 0, 1]], 1)
        s = np.sum(ep * ep, 1) * lwp + np.sum(er * er, 1) * lwr
        return ep, er, s

    def cost(R, C, X):
        r = view(R, C, X)[0]
        E = np.sum(px * px * np.log1p(np.sum(r * r, 1) / (px * px))) + np.sum(turn_back(R) ** 2 * wa) + np.sum((C - C0) ** 2) * wc
        return E + np.sum(9 * np.log1p(step_error(R, C)[2] / 9)) if links else E        # a link that is plainly wrong (tracking jumped) lets go

    E, lam = cost(R, C, X), 1e-3
    for _ in range(iters):
        r, c, zc, d = view(R, C, X)
        w = 1 / (1 + np.sum(r * r, 1) / (px * px))
        Jc = np.zeros((len(op), 2, 3))
        Jc[:, 0, 0], Jc[:, 0, 2] = K[of, 0] / zc, -K[of, 0] * c[:, 0] / zc ** 2
        Jc[:, 1, 1], Jc[:, 1, 2] = K[of, 1] / zc, -K[of, 1] * c[:, 1] / zc ** 2
        Jx = np.einsum("nij,njk->nik", Jc, R[of])
        sk = np.zeros((len(op), 3, 3))                                # -[t]x d = [d]x t
        sk[:, 0, 1], sk[:, 0, 2], sk[:, 1, 0], sk[:, 1, 2], sk[:, 2, 0], sk[:, 2, 1] = -d[:, 2], d[:, 1], d[:, 2], -d[:, 0], -d[:, 1], d[:, 0]
        Jp = np.concatenate([np.einsum("nij,njk->nik", Jx, sk), -Jx], 2)
        U, V = add_at(of, np.einsum("nki,nkj,n->nij", Jp, Jp, w), n), add_at(op, np.einsum("nki,nkj,n->nij", Jx, Jx, w), m)
        gu, gv = -add_at(of, np.einsum("nki,nk,n->ni", Jp, r, w), n), -add_at(op, np.einsum("nki,nk,n->ni", Jx, r, w), m)
        W = np.einsum("nki,nkj,n->nij", Jp, Jx, w)
        U[:, i3, i3] += wa
        gu[:, :3] -= wa * turn_back(R)
        U[:, i3 + 3, i3 + 3] += wc
        gu[:, 3:] -= wc * (C - C0)
        L = np.zeros((n, n, 6, 6))
        if links:
            ep, er, s = step_error(R, C)
            k, v = 1 / (1 + s / 9), C[lj] - C[li]
            Ji, Jj = np.zeros((len(li), 6, 6)), np.zeros((len(li), 6, 6))
            vx = np.zeros((len(li), 3, 3))
            vx[:, 0, 1], vx[:, 0, 2], vx[:, 1, 0], vx[:, 1, 2], vx[:, 2, 0], vx[:, 2, 1] = -v[:, 2], v[:, 1], v[:, 2], -v[:, 0], -v[:, 1], v[:, 0]
            Ji[:, :3, :3], Ji[:, :3, 3:], Jj[:, :3, 3:] = np.einsum("nij,njk->nik", R[li], vx), -R[li], R[li]
            Ji[:, 3:, :3], Jj[:, 3:, :3] = R[lj], -R[lj]
            w6, e6 = np.concatenate([np.repeat((k * lwp)[:, None], 3, 1), np.repeat((k * lwr)[:, None], 3, 1)], 1), np.concatenate([ep, er], 1)
            for a, Ja in ((li, Ji), (lj, Jj)):
                gu -= add_at(a, np.einsum("nki,nk,nk->ni", Ja, w6, e6), n)
                for b, Jb in ((li, Ji), (lj, Jj)):
                    np.add.at(L, (a, b), np.einsum("nki,nk,nkj->nij", Ja, w6, Jb))
            U += L[np.arange(n), np.arange(n)]
            L[np.arange(n), np.arange(n)] = 0
        better = False
        for _try in range(6):
            Vi = np.linalg.inv(V + np.eye(3) * (lam * np.trace(V, axis1=1, axis2=2)[:, None, None] / 3 + 1e-9))
            Y = np.einsum("nij,njk->nik", W, Vi[op])
            # observations of the same point tie frames together
            S = -(csr_matrix((Y.ravel(), (br, bc)), (6 * n, 3 * m)) @ csr_matrix((W.ravel(), (br, bc)), (6 * n, 3 * m)).T).toarray()
            S = S.reshape(n, 6, n, 6).transpose(0, 2, 1, 3).copy()
            Ud = U.copy()
            Ud[:, np.arange(6), np.arange(6)] *= 1 + lam
            S[np.arange(n), np.arange(n)] += Ud
            S += L
            b = gu - add_at(of, np.einsum("nij,nj->ni", Y, gv[op]), n)
            du = np.linalg.solve(S.transpose(0, 2, 1, 3).reshape(6 * n, 6 * n), b.ravel()).reshape(n, 6)
            dv = np.einsum("nij,nj->ni", Vi, gv - add_at(op, np.einsum("nji,nj->ni", W, du[of]), m))
            Q = np.array([cv2.Rodrigues(t)[0] for t in du[:, :3]])
            R2, C2, X2 = np.einsum("nij,nkj->nik", R, Q), C + du[:, 3:], X + dv
            E2 = cost(R2, C2, X2)
            if E2 < E:
                better, gain = True, E - E2
                R, C, X, E, lam = R2, C2, X2, E2, max(lam / 5, 1e-7)
                break
            lam *= 8
        if not better or gain < 1e-4 * E:
            break
    return R, C, X, float(np.median(np.linalg.norm(view(R, C, X)[0], axis=1)))
