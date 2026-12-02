"""Camera rotation between frames = the player's aim movement.

The crosshair is always at the screen center, so how the view rotates between two frames is
exactly how the aim moved. We track image features between consecutive (new) frames and fit a
pure rotation to their viewing directions:

    b2 = R b1      (b = unit ray K^-1 [x, y, 1])

2-point RANSAC rejects moving things (enemies, effects) and near geometry that shifts from
walking (parallax). Result per frame: yaw / pitch / roll increments in degrees in the camera
frame (yaw + = right, pitch + = up), independent of resolution thanks to the focal length.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from ow_aim.analysis.recording import Camera

RAD2DEG = 180.0 / math.pi


@dataclass
class MotionParams:
    max_corners: int = 260
    redetect_below: int = 160
    quality: float = 0.005
    min_distance: int = 7
    lk_win: int = 17
    lk_levels: int = 4
    fb_check: bool = False
    fb_max_px: float = 1.0
    ransac_iters: int = 64
    inlier_px: float = 1.2
    min_inliers: int = 15
    border: int = 6
    # Rotation + translation (essential matrix) when pure rotation explains few points. Off by default:
    # on real footage it halves speed and does not improve per-frame accuracy (only long-term drift),
    # and it is degenerate when the player does not move. Low-inlier frames are flagged instead.
    translation_model: bool = False
    translation_gate: float = 0.85  # try rotation+translation when < 85% of points fit pure rotation
    translation_gain: float = 1.15  # ...and use it only if it explains 15% more points


@dataclass
class MotionStep:
    yaw: float  # degrees, + = turned right
    pitch: float  # degrees, + = looked up
    roll: float
    inliers: int
    tracked: int
    ok: bool


def _rays(pts: np.ndarray, cam: Camera) -> np.ndarray:
    x = (pts[:, 0] - cam.cx) / cam.focal_px
    y = (pts[:, 1] - cam.cy) / cam.focal_px
    v = np.stack([x, y, np.ones_like(x)], axis=1)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _kabsch(a: np.ndarray, b: np.ndarray, w: Optional[np.ndarray] = None) -> np.ndarray:
    """Rotation R minimizing sum w |b - R a|^2 (rows are vectors)."""
    if w is None:
        H = a.T @ b
    else:
        H = (a * w[:, None]).T @ b
    U, _S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    D = np.diag([1.0, 1.0, d])
    return Vt.T @ D @ U.T


def _project(rays: np.ndarray, cam: Camera) -> np.ndarray:
    z = np.clip(rays[:, 2], 1e-6, None)
    return np.stack([rays[:, 0] / z * cam.focal_px + cam.cx, rays[:, 1] / z * cam.focal_px + cam.cy], axis=1)


def rotation_to_angles(R_cam: np.ndarray) -> tuple[float, float, float]:
    """Camera rotation (new camera axes in old camera coords) -> (yaw right, pitch up, roll) degrees.

    Camera coords: x right, y down, z forward. Turning right = rotation about +y (down) axis
    by a positive angle moves the forward axis toward +x.
    """
    rvec, _ = cv2.Rodrigues(R_cam)
    rx, ry, rz = (float(v) * RAD2DEG for v in rvec.ravel())
    return ry, rx, rz


def angles_to_rotation(yaw: float, pitch: float, roll: float = 0.0) -> np.ndarray:
    rvec = np.array([pitch, yaw, roll], dtype=np.float64) / RAD2DEG
    R, _ = cv2.Rodrigues(rvec)
    return R


class RotationEstimator:
    """Feed consecutive *new* frames (gray, already cropped/downscaled); get rotation steps."""

    def __init__(self, cam: Camera, mask: Optional[np.ndarray] = None, params: Optional[MotionParams] = None, seed: int = 0):
        self.cam = cam
        self.p = params or MotionParams()
        self.mask = mask
        self.prev: Optional[np.ndarray] = None
        self._prev_pyr = None
        self._pts: Optional[np.ndarray] = None  # tracked feature positions in `prev`
        self.prev_R: Optional[np.ndarray] = None  # last ray-rotation (for prediction)
        self.rng = np.random.default_rng(seed)
        self._mask_full: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.prev = None
        self._prev_pyr = None
        self._pts = None
        self.prev_R = None

    def _feature_mask(self, shape) -> np.ndarray:
        if self._mask_full is None or self._mask_full.shape != shape:
            m = np.full(shape, 255, np.uint8) if self.mask is None else self.mask.copy()
            b = self.p.border
            m[:b, :] = 0
            m[-b:, :] = 0
            m[:, :b] = 0
            m[:, -b:] = 0
            self._mask_full = m
        return self._mask_full

    def _top_up(self, img: np.ndarray, pts: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Keep tracking existing features; detect new ones only when they run low."""
        p = self.p
        have = 0 if pts is None else len(pts)
        if have >= p.redetect_below:
            return pts
        mask = self._feature_mask(img.shape)
        if have:
            mask = mask.copy()
            for x, y in pts:
                cv2.circle(mask, (int(x), int(y)), p.min_distance, 0, -1)
        new = cv2.goodFeaturesToTrack(
            img, maxCorners=max(1, p.max_corners - have), qualityLevel=p.quality, minDistance=p.min_distance, mask=mask
        )
        if new is None:
            return pts
        new = new.reshape(-1, 2).astype(np.float32)
        return new if not have else np.vstack([pts, new])

    def step(self, img: np.ndarray) -> Optional[MotionStep]:
        pyr = img  # (OpenCV's Python binding can't take prebuilt pyramids here)
        if self.prev is None:
            self.prev, self._prev_pyr = img, pyr
            self._pts = self._top_up(img, None)
            return None
        res, tracked = self._estimate(pyr, img)
        self.prev, self._prev_pyr = img, pyr
        self._pts = self._top_up(img, tracked)
        return res

    def _lk(self, pyr_a, pyr_b, pts: np.ndarray, guess: np.ndarray, use_guess: bool):
        p = self.p
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        flags = cv2.OPTFLOW_USE_INITIAL_FLOW if use_guess else 0
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(
            pyr_a, pyr_b, pts, guess.copy(), winSize=(p.lk_win, p.lk_win), maxLevel=p.lk_levels, criteria=crit, flags=flags
        )
        good = st.ravel() == 1
        if p.fb_check:
            back, st2, _ = cv2.calcOpticalFlowPyrLK(
                pyr_b, pyr_a, nxt, pts.copy(), winSize=(p.lk_win, p.lk_win), maxLevel=p.lk_levels, criteria=crit,
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            )
            good &= (st2.ravel() == 1) & (np.linalg.norm(back - pts, axis=1) < p.fb_max_px)
        return nxt, good

    def _estimate(self, pyr_b, b: np.ndarray) -> tuple[MotionStep, Optional[np.ndarray]]:
        p = self.p
        pts = self._pts
        if pts is None or len(pts) < p.min_inliers:
            pts = self._top_up(self.prev, None)
        if pts is None or len(pts) < p.min_inliers:
            self.prev_R = None
            return MotionStep(0.0, 0.0, 0.0, 0, 0, False), None

        h, w = b.shape
        inside = lambda q: (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)  # noqa: E731
        # constant-velocity prediction helps LK through fast flicks
        use_guess = self.prev_R is not None
        guess = (
            _project(_rays(pts.astype(np.float64), self.cam) @ self.prev_R.T, self.cam).astype(np.float32)
            if use_guess
            else pts.copy()
        )
        nxt, good = self._lk(self._prev_pyr, pyr_b, pts, guess, use_guess)
        good &= inside(nxt)
        if good.sum() < p.min_inliers and use_guess:
            # prediction was wrong (sudden direction change) -> retry without it
            nxt, good = self._lk(self._prev_pyr, pyr_b, pts, pts.copy(), False)
            good &= inside(nxt)
        if good.sum() < p.min_inliers:
            self.prev_R = None
            return MotionStep(0.0, 0.0, 0.0, 0, int(good.sum()), False), None

        r1 = _rays(pts[good].astype(np.float64), self.cam)
        r2 = _rays(nxt[good].astype(np.float64), self.cam)
        n = len(r1)
        thr = p.inlier_px / self.cam.focal_px  # radians ~ pixels / f

        # batched 2-point RANSAC: all hypotheses in one go
        K = p.ransac_iters
        i = self.rng.integers(0, n, K)
        j = (i + 1 + self.rng.integers(0, n - 1, K)) % n
        A = np.stack([r1[i], r1[j]], axis=1)  # (K, 2, 3)
        B = np.stack([r2[i], r2[j]], axis=1)
        U, _S, Vt = np.linalg.svd(np.einsum("kpi,kpj->kij", A, B))
        V = np.transpose(Vt, (0, 2, 1))
        Ut = np.transpose(U, (0, 2, 1))
        d = np.sign(np.linalg.det(V @ Ut))
        d[d == 0] = 1.0
        V[:, :, 2] *= d[:, None]
        Rs = V @ Ut  # (K, 3, 3) with b = R a
        err = np.linalg.norm(r2[None, :, :] - np.einsum("kij,nj->kni", Rs, r1), axis=2)
        counts = (err < thr).sum(axis=1)
        best = int(np.argmax(counts))
        if counts[best] < p.min_inliers:
            self.prev_R = None
            return MotionStep(0.0, 0.0, 0.0, int(counts[best]), n, False), None
        inl = err[best] < thr
        R = _kabsch(r1[inl], r2[inl])
        # one refinement pass with the fitted model
        inl2 = np.linalg.norm(r2 - r1 @ R.T, axis=1) < thr
        if inl2.sum() >= p.min_inliers:
            R = _kabsch(r1[inl2], r2[inl2])
            inl = inl2
        translated = False
        if p.translation_model and inl.mean() < p.translation_gate and n >= 20:
            # Many points don't fit a pure rotation: the player is probably moving and near
            # surfaces shift (parallax). Fit rotation + translation (essential matrix) and use it
            # if it explains clearly more of the static scene.
            x1 = np.ascontiguousarray(r1[:, :2] / r1[:, 2:3])
            x2 = np.ascontiguousarray(r2[:, :2] / r2[:, 2:3])
            E, maskE = cv2.findEssentialMat(x1, x2, focal=1.0, pp=(0.0, 0.0), method=cv2.RANSAC, prob=0.999, threshold=thr)
            if E is not None and E.shape == (3, 3) and maskE is not None:
                cnt_e = int(maskE.sum())
                if cnt_e > inl.sum() * p.translation_gain + 5:
                    _, R_e, t_e, mask_p = cv2.recoverPose(E, x1, x2, focal=1.0, pp=(0.0, 0.0), mask=maskE.copy())
                    if mask_p is not None and int((mask_p > 0).sum()) >= p.min_inliers:
                        R = R_e  # recoverPose: X2 = R X1 + t, same ray convention as b2 = R b1
                        inl = (mask_p.ravel() > 0)
                        translated = True
        self.prev_R = R
        # keep tracking only points that move with the camera (static world)
        tracked = nxt[good][inl]
        # rays rotate opposite to the camera: b2 = Rc^T b1  ->  Rc = R^T
        yaw, pitch, roll = rotation_to_angles(R.T)
        return MotionStep(yaw, pitch, roll, int(inl.sum()), n, True), tracked


def world_angles(C: np.ndarray) -> tuple[float, float]:
    """Camera-to-world matrix -> (yaw right, pitch up) in degrees."""
    f = C[:, 2]
    return math.degrees(math.atan2(f[0], f[2])), math.degrees(math.asin(max(-1.0, min(1.0, -f[1]))))


def world_matrix(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    yw, pt = math.radians(yaw_deg), math.radians(pitch_deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(pt), -math.sin(pt)], [0, math.sin(pt), math.cos(pt)]])
    Ry = np.array([[math.cos(yw), 0, math.sin(yw)], [0, 1, 0], [-math.sin(yw), 0, math.cos(yw)]])
    return Ry @ Rx


class OrientationTracker:
    """Integrates per-frame camera rotations into a world yaw/pitch track (no roll in Overwatch)."""

    def __init__(self, yaw: float = 0.0, pitch: float = 0.0):
        self.yaw = yaw  # unwrapped (can exceed 360)
        self.pitch = pitch
        self._C = world_matrix(yaw, pitch)

    def apply(self, step: MotionStep) -> tuple[float, float]:
        C = self._C @ angles_to_rotation(step.yaw, step.pitch, step.roll)
        y, p = world_angles(C)
        # unwrap yaw relative to the previous value
        d = (y - self.yaw + 180.0) % 360.0 - 180.0
        self.yaw += d
        self.pitch = p
        self._C = world_matrix(self.yaw, self.pitch)  # drop accumulated roll
        return self.yaw, self.pitch
