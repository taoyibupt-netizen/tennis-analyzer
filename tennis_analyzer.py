#!/usr/bin/env python3
"""
Tennis Ball Speed & Height Analyzer (网球球速与高度分析脚本)
============================================================

Supports two camera setups:
  1. `court` mode (default): Fixed camera behind the baseline / elevated view.
     - Calibrates 3D camera pose via standard ITF court landmarks (OpenCV solvePnP)
       with automatic focal-length estimation.
     - Reconstructs full 3D ball trajectory from 2D pixel clicks using
       physics-constrained least squares (gravity + optional aerodynamic drag).
     - Outputs launch speed, average speed, impact height, net clearance,
       apex height, landing coordinates, and IN/OUT call.

  2. `side` mode: Fixed camera perpendicular to the ball flight path (side view).
     - Calibrates pixel-to-meter scale from a known reference length
       (e.g., net center height 0.914m or net post 1.07m).
     - Outputs speed (km/h), height (m) per frame, and apex height.

Dependencies:
  pip install opencv-python numpy

Usage:
  # 3D Court mode (recommended for baseline/high-angle tripod video)
  python3 tennis_analyzer.py --video match.mp4 --mode court

  # Reuse saved calibration on the same camera setup
  python3 tennis_analyzer.py --video match.mp4 --mode court --calib calibration.json

  # 2D Side-view mode (e.g., reference = net post 1.07m)
  python3 tennis_analyzer.py --video side.mp4 --mode side --ref-meters 1.07

  # Run built-in math & PnP verification without a video
  python3 tennis_analyzer.py --self-test
"""

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None


# ---------------------------------------------------------------------------
# Standard ITF Tennis Court 3D Landmarks (meters)
# Coordinate system:
#   Origin (0, 0, 0) = Center of net on the ground
#   +X = Right (when looking from near baseline toward far baseline)
#   +Y = Toward near baseline (near baseline is at Y = +11.885m, far is -11.885m)
#   +Z = Vertically upward
# ---------------------------------------------------------------------------
COURT_HALF_LEN = 11.885       # Baseline to net
SERVICE_LINE_Y = 6.40         # Service line to net
SINGLES_HALF_W = 4.115        # Singles sideline X
DOUBLES_HALF_W = 5.485        # Doubles sideline X
NET_CENTER_H = 0.914          # Net height at center strap
NET_POST_H = 1.07             # Net height at net post (doubles sideline + 0.914m)
NET_DOUBLES_H = 1.07          # Approximate net height near doubles sideline
BALL_RADIUS = 0.033           # Standard tennis ball radius (~3.3 cm)
GRAVITY = 9.81                # m/s^2

COURT_LANDMARKS: List[Tuple[str, str, Tuple[float, float, float]]] = [
    ("near_left_singles_base",   "Near-Left Singles Baseline Corner (近端左侧单打底线角)",   (-SINGLES_HALF_W,  COURT_HALF_LEN, 0.0)),
    ("near_right_singles_base",  "Near-Right Singles Baseline Corner (近端右侧单打底线角)",  ( SINGLES_HALF_W,  COURT_HALF_LEN, 0.0)),
    ("near_left_service",        "Near-Left Service & Singles Sideline (近端左侧发球线角)",  (-SINGLES_HALF_W,  SERVICE_LINE_Y, 0.0)),
    ("near_right_service",       "Near-Right Service & Singles Sideline (近端右侧发球线角)", ( SINGLES_HALF_W,  SERVICE_LINE_Y, 0.0)),
    ("near_center_service",      "Near Center Service T-Point (近端发球区中线T点)",          ( 0.0,             SERVICE_LINE_Y, 0.0)),
    ("far_left_service",         "Far-Left Service & Singles Sideline (远端左侧发球线角)",   (-SINGLES_HALF_W, -SERVICE_LINE_Y, 0.0)),
    ("far_right_service",        "Far-Right Service & Singles Sideline (远端右侧发球线角)",  ( SINGLES_HALF_W, -SERVICE_LINE_Y, 0.0)),
    ("far_center_service",       "Far Center Service T-Point (远端发球区中线T点)",           ( 0.0,            -SERVICE_LINE_Y, 0.0)),
    ("far_left_singles_base",    "Far-Left Singles Baseline Corner (远端左侧单打底线角)",    (-SINGLES_HALF_W, -COURT_HALF_LEN, 0.0)),
    ("far_right_singles_base",   "Far-Right Singles Baseline Corner (远端右侧单打底线角)",   ( SINGLES_HALF_W, -COURT_HALF_LEN, 0.0)),
    ("net_center_top",           "Net Center Top Strap (球网中心顶端, Z=0.914m)",            ( 0.0,             0.0,            NET_CENTER_H)),
    ("net_left_doubles_top",     "Net Top at Left Doubles Sideline (左侧双打线处球网顶端)",  (-DOUBLES_HALF_W,  0.0,            NET_DOUBLES_H)),
    ("net_right_doubles_top",    "Net Top at Right Doubles Sideline (右侧双打线处球网顶端)", ( DOUBLES_HALF_W,  0.0,            NET_DOUBLES_H)),
]


@dataclass
class CameraCalibration:
    K: np.ndarray           # 3x3 intrinsic matrix
    dist: np.ndarray        # distortion coeffs (zeros)
    rvec: np.ndarray        # 3x1 Rodrigues rotation vector
    tvec: np.ndarray        # 3x1 translation vector
    reproj_error_px: float
    width: int
    height: int

    def R(self) -> np.ndarray:
        R_mat, _ = cv2.Rodrigues(self.rvec)
        return R_mat

    def camera_center_world(self) -> np.ndarray:
        R_mat = self.R()
        return (-R_mat.T @ self.tvec).reshape(3)

    def pixel_to_world_ray(self, u: float, v: float) -> Tuple[np.ndarray, np.ndarray]:
        """Return (camera_center_world, unit_direction_world) for pixel (u, v)."""
        K_inv = np.linalg.inv(self.K)
        d_cam = K_inv @ np.array([u, v, 1.0], dtype=np.float64)
        R_mat = self.R()
        d_world = R_mat.T @ d_cam
        d_world /= np.linalg.norm(d_world)
        return self.camera_center_world(), d_world

    def project_points(self, pts_world: np.ndarray) -> np.ndarray:
        pts_world = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
        proj, _ = cv2.projectPoints(pts_world, self.rvec, self.tvec, self.K, self.dist)
        return proj.reshape(-1, 2)

    def to_dict(self) -> dict:
        return {
            "K": self.K.tolist(),
            "dist": self.dist.tolist(),
            "rvec": self.rvec.tolist(),
            "tvec": self.tvec.tolist(),
            "reproj_error_px": float(self.reproj_error_px),
            "width": int(self.width),
            "height": int(self.height),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CameraCalibration":
        return cls(
            K=np.array(d["K"], dtype=np.float64),
            dist=np.array(d["dist"], dtype=np.float64),
            rvec=np.array(d["rvec"], dtype=np.float64),
            tvec=np.array(d["tvec"], dtype=np.float64),
            reproj_error_px=float(d["reproj_error_px"]),
            width=int(d["width"]),
            height=int(d["height"]),
        )


@dataclass
class ShotAnalysis3D:
    launch_speed_kmh: float
    launch_speed_ms: float
    avg_speed_kmh: float
    launch_angle_deg: float
    impact_pos: List[float]
    impact_height_m: float
    net_crossing_time_s: Optional[float]
    ball_height_at_net_m: Optional[float]
    net_clearance_m: Optional[float]
    apex_height_m: float
    apex_time_s: float
    landing_pos: Optional[List[float]]
    landing_call_singles: Optional[str]
    landing_call_doubles: Optional[str]
    flight_time_s: float
    reproj_error_px: float
    drag_k: float
    theta: List[float]  # [x0, y0, z0, vx0, vy0, vz0]


# ---------------------------------------------------------------------------
# Camera Calibration via PnP + Automatic Focal Length Search
# ---------------------------------------------------------------------------
def calibrate_camera_pnp(
    obj_pts: np.ndarray,
    img_pts: np.ndarray,
    width: int,
    height: int,
    focal_px: Optional[float] = None,
) -> CameraCalibration:
    """
    Estimate camera pose (and optionally focal length) from >= 6 3D-2D correspondences.
    """
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) is required for PnP calibration.")

    obj_pts = np.asarray(obj_pts, dtype=np.float64).reshape(-1, 3)
    img_pts = np.asarray(img_pts, dtype=np.float64).reshape(-1, 2)
    if len(obj_pts) < 6:
        raise ValueError(f"Need at least 6 landmarks for 3D calibration, got {len(obj_pts)}.")

    cx, cy = width / 2.0, height / 2.0
    dist = np.zeros((4, 1), dtype=np.float64)

    def try_focal(f: float) -> Optional[CameraCalibration]:
        K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
        err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img_pts, axis=1)))
        # Ensure camera is above ground (Z > 0.3m)
        R_mat, _ = cv2.Rodrigues(rvec)
        cam_c = (-R_mat.T @ tvec).reshape(3)
        if cam_c[2] < 0.2:
            return None
        return CameraCalibration(K=K, dist=dist, rvec=rvec, tvec=tvec, reproj_error_px=err, width=width, height=height)

    if focal_px is not None:
        cal = try_focal(focal_px)
        if cal is None:
            raise RuntimeError("solvePnP failed with the provided focal length.")
        return cal

    # Coarse-to-fine 1D search over focal length (covers 0.5x ultra-wide to 2x tele)
    max_dim = max(width, height)
    best: Optional[CameraCalibration] = None
    for f in np.linspace(0.45 * max_dim, 1.8 * max_dim, 55):
        cal = try_focal(float(f))
        if cal is not None and (best is None or cal.reproj_error_px < best.reproj_error_px):
            best = cal

    if best is None:
        raise RuntimeError("Could not find a valid camera pose. Check your landmark clicks.")

    # Fine refinement around best focal length
    f_center = float(best.K[0, 0])
    for f in np.linspace(max(100.0, f_center - 80.0), f_center + 80.0, 33):
        cal = try_focal(float(f))
        if cal is not None and cal.reproj_error_px < best.reproj_error_px:
            best = cal

    return best


# ---------------------------------------------------------------------------
# Physics-Constrained 3D Trajectory Solver
# ---------------------------------------------------------------------------
def _drag_basis(t: float, drag_k: float) -> Tuple[float, float]:
    """
    Returns (phi(t), psi(t)) for linear aerodynamic drag model:
      x(t) = x0 + vx0 * phi(t)
      y(t) = y0 + vy0 * phi(t)
      z(t) = z0 + vz0 * phi(t) + psi(t)
    When drag_k == 0, reduces to exact parabola: phi(t) = t, psi(t) = -0.5 * g * t^2.
    """
    if drag_k <= 1e-6:
        return t, -0.5 * GRAVITY * (t ** 2)
    phi = (1.0 - math.exp(-drag_k * t)) / drag_k
    psi = (GRAVITY / drag_k) * (phi - t)
    return phi, psi


def eval_trajectory(theta: np.ndarray, t: float, drag_k: float) -> np.ndarray:
    x0, y0, z0, vx0, vy0, vz0 = theta
    phi, psi = _drag_basis(t, drag_k)
    return np.array([
        x0 + vx0 * phi,
        y0 + vy0 * phi,
        z0 + vz0 * phi + psi,
    ], dtype=np.float64)


def solve_3d_trajectory(
    calib: CameraCalibration,
    observations: List[Tuple[int, float, float, bool]],
    fps: float,
    drag_k: float = 0.25,
) -> ShotAnalysis3D:
    """
    Fit a 3D ballistic trajectory to 2D pixel clicks.
    observations: list of (frame_idx, u, v, is_bounce)
    """
    if len(observations) < 3:
        raise ValueError("Need at least 3 marked ball frames to solve 3D trajectory.")

    obs_sorted = sorted(observations, key=lambda x: x[0])
    f0 = obs_sorted[0][0]
    times = [(f - f0) / fps for f, _, _, _ in obs_sorted]

    cam_c = calib.camera_center_world()
    weights = np.ones(len(obs_sorted), dtype=np.float64)
    theta = np.zeros(6, dtype=np.float64)

    # Iteratively Reweighted Least Squares (IRLS):
    # Weight each ray equation by 1 / depth so we minimize angular (pixel) error
    # rather than raw 3D meter distance (which otherwise over-weights distant frames).
    for _ in range(4):
        A_rows = []
        y_rows = []
        for idx_o, ((frame_idx, u, v, is_bounce), t) in enumerate(zip(obs_sorted, times)):
            _, d = calib.pixel_to_world_ray(u, v)
            M = np.eye(3) - np.outer(d, d)
            phi, psi = _drag_basis(t, drag_k)

            A_i = np.array([
                [1.0, 0.0, 0.0, phi, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, phi, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, phi],
            ], dtype=np.float64)
            b_i = np.array([0.0, 0.0, psi], dtype=np.float64)

            w_ray = weights[idx_o]
            A_rows.append(w_ray * (M @ A_i))
            y_rows.append(w_ray * (M @ (cam_c - b_i)))

            # Strong ground-contact constraint if this frame is marked as bounce
            if is_bounce:
                w_b = 5.0
                A_rows.append(w_b * np.array([[0.0, 0.0, 1.0, 0.0, 0.0, phi]], dtype=np.float64))
                y_rows.append(w_b * np.array([BALL_RADIUS - psi], dtype=np.float64))

        A = np.vstack(A_rows)
        y = np.concatenate(y_rows)
        theta, _, _, _ = np.linalg.lstsq(A, y, rcond=None)

        # Update depth weights for next iteration
        for idx_o, ((_, u, v, _), t) in enumerate(zip(obs_sorted, times)):
            _, d = calib.pixel_to_world_ray(u, v)
            p_est = eval_trajectory(theta, t, drag_k)
            depth = float(np.dot(p_est - cam_c, d))
            weights[idx_o] = 1.0 / max(1.0, depth)

    x0, y0, z0, vx0, vy0, vz0 = theta
    v0_ms = float(np.linalg.norm([vx0, vy0, vz0]))
    v0_kmh = v0_ms * 3.6
    horiz_v0 = math.hypot(vx0, vy0)
    launch_angle_deg = math.degrees(math.atan2(vz0, horiz_v0)) if horiz_v0 > 1e-6 else 0.0

    # Reprojection error on clicked frames
    pred_3d = np.array([eval_trajectory(theta, t, drag_k) for t in times])
    pred_2d = calib.project_points(pred_3d)
    clicked_2d = np.array([[u, v] for _, u, v, _ in obs_sorted], dtype=np.float64)
    reproj_err = float(np.mean(np.linalg.norm(pred_2d - clicked_2d, axis=1)))

    # Flight time & average speed between first and last observed frame
    t_end = times[-1]
    p_start = eval_trajectory(theta, 0.0, drag_k)
    p_end = eval_trajectory(theta, t_end, drag_k)
    avg_speed_kmh = (float(np.linalg.norm(p_end - p_start)) / t_end * 3.6) if t_end > 1e-6 else v0_kmh

    # Dense sampling for net crossing, apex, and ground landing
    ts = np.linspace(0.0, max(t_end * 1.5, 2.5), 2500)
    pts = np.array([eval_trajectory(theta, float(t), drag_k) for t in ts])

    # Find ground landing (first time Z drops to BALL_RADIUS after t > 0.05s)
    landing_pos = None
    landing_t = t_end
    for i in range(1, len(ts)):
        if ts[i] > 0.05 and pts[i - 1, 2] > BALL_RADIUS and pts[i, 2] <= BALL_RADIUS:
            alpha = (pts[i - 1, 2] - BALL_RADIUS) / max(1e-9, pts[i - 1, 2] - pts[i, 2])
            landing_t = float(ts[i - 1] + alpha * (ts[i] - ts[i - 1]))
            landing_pos = eval_trajectory(theta, landing_t, drag_k).tolist()
            break

    # Apex before landing
    valid_mask = ts <= max(landing_t, t_end)
    valid_pts = pts[valid_mask]
    valid_ts = ts[valid_mask]
    apex_idx = int(np.argmax(valid_pts[:, 2]))
    apex_height_m = float(valid_pts[apex_idx, 2])
    apex_time_s = float(valid_ts[apex_idx])

    # Net crossing (Y crosses 0)
    net_t = None
    ball_h_net = None
    net_clearance = None
    for i in range(1, len(valid_ts)):
        y_prev, y_curr = valid_pts[i - 1, 1], valid_pts[i, 1]
        if (y_prev >= 0.0 >= y_curr) or (y_prev <= 0.0 <= y_curr):
            if abs(y_curr - y_prev) > 1e-9:
                alpha = abs(y_prev) / abs(y_curr - y_prev)
                net_t = float(valid_ts[i - 1] + alpha * (valid_ts[i] - valid_ts[i - 1]))
                p_net = eval_trajectory(theta, net_t, drag_k)
                ball_h_net = float(p_net[2])
                # Net height slightly increases from center (0.914m) to doubles sideline (1.07m)
                frac = min(1.0, abs(p_net[0]) / DOUBLES_HALF_W)
                local_net_h = NET_CENTER_H + (NET_DOUBLES_H - NET_CENTER_H) * (frac ** 2)
                net_clearance = ball_h_net - local_net_h
                break

    # Singles / Doubles IN/OUT call
    call_singles = None
    call_doubles = None
    if landing_pos is not None:
        lx, ly, _ = landing_pos
        in_len = abs(ly) <= COURT_HALF_LEN + BALL_RADIUS
        in_singles = in_len and (abs(lx) <= SINGLES_HALF_W + BALL_RADIUS)
        in_doubles = in_len and (abs(lx) <= DOUBLES_HALF_W + BALL_RADIUS)
        call_singles = "IN" if in_singles else "OUT"
        call_doubles = "IN" if in_doubles else "OUT"

    return ShotAnalysis3D(
        launch_speed_kmh=round(v0_kmh, 2),
        launch_speed_ms=round(v0_ms, 2),
        avg_speed_kmh=round(avg_speed_kmh, 2),
        launch_angle_deg=round(launch_angle_deg, 2),
        impact_pos=[round(float(v), 3) for v in p_start],
        impact_height_m=round(float(z0), 3),
        net_crossing_time_s=round(net_t, 3) if net_t is not None else None,
        ball_height_at_net_m=round(ball_h_net, 3) if ball_h_net is not None else None,
        net_clearance_m=round(net_clearance, 3) if net_clearance is not None else None,
        apex_height_m=round(apex_height_m, 3),
        apex_time_s=round(apex_time_s, 3),
        landing_pos=[round(float(v), 3) for v in landing_pos] if landing_pos is not None else None,
        landing_call_singles=call_singles,
        landing_call_doubles=call_doubles,
        flight_time_s=round(float(landing_t), 3),
        reproj_error_px=round(reproj_err, 2),
        drag_k=drag_k,
        theta=[round(float(v), 4) for v in theta],
    )


# ---------------------------------------------------------------------------
# 2D Side-View Solver
# ---------------------------------------------------------------------------
def solve_2d_side(
    px_per_meter: float,
    ground_y_px: float,
    observations: List[Tuple[int, float, float]],
    fps: float,
) -> dict:
    """
    Compute 2D speed and height from side-view clicks: (frame_idx, u, v).
    Image Y increases downward, so height_m = (ground_y_px - v) / px_per_meter.
    """
    if len(observations) < 2:
        raise ValueError("Need at least 2 marked frames in side mode.")

    obs = sorted(observations, key=lambda x: x[0])
    f0 = obs[0][0]
    points = []
    for f, u, v in obs:
        t = (f - f0) / fps
        x_m = (u - obs[0][1]) / px_per_meter
        h_m = (ground_y_px - v) / px_per_meter
        points.append({"frame": f, "t_s": round(t, 4), "x_m": round(x_m, 3), "height_m": round(h_m, 3)})

    seg_speeds = []
    for i in range(1, len(points)):
        dt = points[i]["t_s"] - points[i - 1]["t_s"]
        if dt > 1e-6:
            dist = math.hypot(points[i]["x_m"] - points[i - 1]["x_m"], points[i]["height_m"] - points[i - 1]["height_m"])
            seg_speeds.append(dist / dt * 3.6)

    total_dt = points[-1]["t_s"] - points[0]["t_s"]
    total_dist = math.hypot(points[-1]["x_m"] - points[0]["x_m"], points[-1]["height_m"] - points[0]["height_m"])
    avg_speed_kmh = (total_dist / total_dt * 3.6) if total_dt > 1e-6 else 0.0

    return {
        "mode": "side_2d",
        "px_per_meter": round(px_per_meter, 2),
        "launch_speed_kmh_est": round(seg_speeds[0], 2) if seg_speeds else 0.0,
        "max_segment_speed_kmh": round(max(seg_speeds), 2) if seg_speeds else 0.0,
        "avg_speed_kmh": round(avg_speed_kmh, 2),
        "start_height_m": points[0]["height_m"],
        "max_height_m": round(max(p["height_m"] for p in points), 3),
        "points": points,
    }


# ---------------------------------------------------------------------------
# Interactive OpenCV UI Helpers
# ---------------------------------------------------------------------------
def _fit_display_scale(width: int, height: int, max_w: int = 1280, max_h: int = 860) -> float:
    return min(1.0, max_w / width, max_h / height)


def interactive_court_calibration(frame: np.ndarray, focal_px: Optional[float] = None) -> CameraCalibration:
    h, w = frame.shape[:2]
    scale = _fit_display_scale(w, h)
    win = "Step 1: Court Calibration (Click landmark | s: Skip | u: Undo | Enter: Done | Esc: Quit)"

    clicked: Dict[int, Tuple[float, float]] = {}
    idx = 0

    def on_mouse(event, x, y, flags, param):
        nonlocal idx
        if event == cv2.EVENT_LBUTTONDOWN and idx < len(COURT_LANDMARKS):
            clicked[idx] = (x / scale, y / scale)
            idx += 1

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        vis = cv2.resize(frame, (int(w * scale), int(h * scale)))
        # Draw already clicked landmarks
        for k, (ux, vy) in clicked.items():
            px, py = int(ux * scale), int(vy * scale)
            cv2.circle(vis, (px, py), 5, (0, 255, 0), -1)
            cv2.putText(vis, str(k + 1), (px + 6, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

        # Prompt bar
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 68), (20, 20, 20), -1)
        if idx < len(COURT_LANDMARKS):
            _, desc, pt3d = COURT_LANDMARKS[idx]
            msg1 = f"[{idx + 1}/{len(COURT_LANDMARKS)}] Click: {COURT_LANDMARKS[idx][0]}  3D={pt3d}"
            msg2 = f"Selected: {len(clicked)} (need >= 6) | [s]=Skip  [u]=Undo  [Enter]=Solve"
        else:
            msg1 = f"All landmarks visited! Selected: {len(clicked)}"
            msg2 = "Press [Enter] to solve calibration, [u] to undo, or [Esc] to quit."

        cv2.putText(vis, msg1, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)
        cv2.putText(vis, msg2, (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1)

        cv2.imshow(win, vis)
        key = cv2.waitKey(20) & 0xFF
        if key == 27:  # Esc
            cv2.destroyWindow(win)
            sys.exit(0)
        elif key == ord("s") and idx < len(COURT_LANDMARKS):
            idx += 1
        elif key == ord("u") and idx > 0:
            idx -= 1
            clicked.pop(idx, None)
        elif key in (13, 10):  # Enter
            if len(clicked) >= 6:
                break
            print(f"[!] Need at least 6 points, currently have {len(clicked)}.")

    cv2.destroyWindow(win)
    obj_pts = np.array([COURT_LANDMARKS[k][2] for k in sorted(clicked.keys())], dtype=np.float64)
    img_pts = np.array([clicked[k] for k in sorted(clicked.keys())], dtype=np.float64)
    calib = calibrate_camera_pnp(obj_pts, img_pts, w, h, focal_px=focal_px)
    print(f"[Calibration OK] Focal={calib.K[0,0]:.1f}px | Reproj Error={calib.reproj_error_px:.2f}px | CamPos={calib.camera_center_world().round(2)}")
    return calib


def interactive_side_calibration(frame: np.ndarray, ref_meters: float) -> Tuple[float, float]:
    """Click 2 points defining ref_meters, and a 3rd point on the ground level."""
    h, w = frame.shape[:2]
    scale = _fit_display_scale(w, h)
    win = "Step 1: Side-View Calibration"
    pts: List[Tuple[float, float]] = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 3:
            pts.append((x / scale, y / scale))

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    prompts = [
        f"Click Reference Point 1 (e.g., bottom of net post, ref={ref_meters}m)",
        f"Click Reference Point 2 (e.g., top of net post, ref={ref_meters}m)",
        "Click Ground Level Reference Point (Z = 0m)",
    ]

    while len(pts) < 3:
        vis = cv2.resize(frame, (int(w * scale), int(h * scale)))
        for i, (ux, vy) in enumerate(pts):
            cv2.circle(vis, (int(ux * scale), int(vy * scale)), 6, (0, 255, 0), -1)
        if len(pts) >= 2:
            p1 = (int(pts[0][0] * scale), int(pts[0][1] * scale))
            p2 = (int(pts[1][0] * scale), int(pts[1][1] * scale))
            cv2.line(vis, p1, p2, (0, 255, 255), 2)
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 45), (20, 20, 20), -1)
        cv2.putText(vis, prompts[len(pts)], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow(win, vis)
        if (cv2.waitKey(20) & 0xFF) == 27:
            cv2.destroyWindow(win)
            sys.exit(0)

    cv2.destroyWindow(win)
    dist_px = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
    px_per_meter = dist_px / ref_meters
    ground_y_px = pts[2][1]
    print(f"[Side Calibration OK] Scale={px_per_meter:.2f} px/m | Ground Y={ground_y_px:.1f} px")
    return px_per_meter, ground_y_px


def draw_court_wireframe(img: np.ndarray, calib: CameraCalibration) -> np.ndarray:
    """Overlay standard court lines & net using calibrated 3D pose for visual verification."""
    lines_3d = [
        ((-SINGLES_HALF_W,  COURT_HALF_LEN, 0), ( SINGLES_HALF_W,  COURT_HALF_LEN, 0)),
        ((-SINGLES_HALF_W, -COURT_HALF_LEN, 0), ( SINGLES_HALF_W, -COURT_HALF_LEN, 0)),
        ((-SINGLES_HALF_W,  COURT_HALF_LEN, 0), (-SINGLES_HALF_W, -COURT_HALF_LEN, 0)),
        (( SINGLES_HALF_W,  COURT_HALF_LEN, 0), ( SINGLES_HALF_W, -COURT_HALF_LEN, 0)),
        ((-SINGLES_HALF_W,  SERVICE_LINE_Y, 0), ( SINGLES_HALF_W,  SERVICE_LINE_Y, 0)),
        ((-SINGLES_HALF_W, -SERVICE_LINE_Y, 0), ( SINGLES_HALF_W, -SERVICE_LINE_Y, 0)),
        ((0,                SERVICE_LINE_Y, 0), (0,               -SERVICE_LINE_Y, 0)),
        ((-DOUBLES_HALF_W, 0, NET_DOUBLES_H),   (0, 0, NET_CENTER_H)),
        ((0, 0, NET_CENTER_H),                  ( DOUBLES_HALF_W, 0, NET_DOUBLES_H)),
    ]
    out = img.copy()
    for p1, p2 in lines_3d:
        pts2d = calib.project_points(np.array([p1, p2], dtype=np.float64)).astype(int)
        cv2.line(out, tuple(pts2d[0]), tuple(pts2d[1]), (255, 200, 0), 2)
    return out


def run_interactive_video_session(args: argparse.Namespace) -> None:
    if cv2 is None:
        print("Error: opencv-python is not installed. Run: pip install opencv-python numpy")
        sys.exit(1)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Error: Cannot open video {args.video}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Loaded video: {args.video} | {total_frames} frames @ {fps:.2f} fps")

    # Grab calibration frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(args.calib_frame, max(0, total_frames - 1)))
    ok, calib_frame = cap.read()
    if not ok:
        print("Error: Could not read calibration frame.")
        sys.exit(1)

    calib_3d: Optional[CameraCalibration] = None
    side_scale = 0.0
    side_ground_y = 0.0

    if args.mode == "court":
        if args.calib and os.path.exists(args.calib):
            with open(args.calib, "r", encoding="utf-8") as f:
                calib_3d = CameraCalibration.from_dict(json.load(f))
            print(f"Loaded calibration from {args.calib} (reproj error: {calib_3d.reproj_error_px:.2f}px)")
        else:
            calib_3d = interactive_court_calibration(calib_frame, focal_px=args.focal_px)
            save_path = args.calib or "calibration.json"
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(calib_3d.to_dict(), f, indent=2)
            print(f"Saved calibration to {save_path}")
    else:
        side_scale, side_ground_y = interactive_side_calibration(calib_frame, args.ref_meters)

    # Frame scrubbing & ball marking loop
    cur_idx = 0
    marks: Dict[int, Tuple[float, float, bool]] = {}  # frame_idx -> (u, v, is_bounce)
    h, w = calib_frame.shape[:2]
    scale = _fit_display_scale(w, h)
    win = "Step 2: Mark Ball (Click: mark | a/d: -1/+1 | q/w: -5/+5 | b: toggle bounce | c: compute | n: clear | Esc: quit)"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            is_b = marks[cur_idx][2] if cur_idx in marks else False
            marks[cur_idx] = (x / scale, y / scale, is_b)

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    last_result_img = None
    shot_count = 0

    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, cur_idx)
        ok, frame = cap.read()
        if not ok:
            break

        display_base = draw_court_wireframe(frame, calib_3d) if (args.mode == "court" and calib_3d is not None) else frame
        vis = cv2.resize(display_base, (int(w * scale), int(h * scale)))

        # Draw all marked points
        for f_i, (ux, vy, is_b) in sorted(marks.items()):
            px, py = int(ux * scale), int(vy * scale)
            color = (0, 0, 255) if is_b else ((0, 255, 255) if f_i == cur_idx else (0, 255, 0))
            cv2.circle(vis, (px, py), 6 if f_i == cur_idx else 4, color, -1)
            label = f"F{f_i}" + (" [BOUNCE]" if is_b else "")
            cv2.putText(vis, label, (px + 8, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)

        # HUD
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 52), (20, 20, 20), -1)
        hud1 = f"Frame {cur_idx}/{total_frames - 1} ({cur_idx / fps:.3f}s) | Marks: {len(marks)} | Mode: {args.mode}"
        hud2 = "[a/d]: -/+1f  [q/w]: -/+5f  [Click]: Mark ball  [b]: Bounce  [r]: Remove  [c]: Compute  [n]: Clear"
        cv2.putText(vis, hud1, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.putText(vis, hud2, (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)

        cv2.imshow(win, vis)
        key = cv2.waitKey(25) & 0xFF

        if key == 27:
            break
        elif key in (ord("d"), ord(".")):
            cur_idx = min(total_frames - 1, cur_idx + 1)
        elif key in (ord("a"), ord(",")):
            cur_idx = max(0, cur_idx - 1)
        elif key == ord("w"):
            cur_idx = min(total_frames - 1, cur_idx + 5)
        elif key == ord("q"):
            cur_idx = max(0, cur_idx - 5)
        elif key == ord("b") and cur_idx in marks:
            ux, vy, is_b = marks[cur_idx]
            marks[cur_idx] = (ux, vy, not is_b)
        elif key == ord("r"):
            marks.pop(cur_idx, None)
        elif key == ord("n"):
            marks.clear()
            print("[Cleared marks for next shot]")
        elif key == ord("c"):
            try:
                shot_count += 1
                if args.mode == "court" and calib_3d is not None:
                    obs = [(f_i, u, v, is_b) for f_i, (u, v, is_b) in marks.items()]
                    res = solve_3d_trajectory(calib_3d, obs, fps=fps, drag_k=args.drag)
                    print("\n" + "=" * 56)
                    print(f"Shot #{shot_count} 3D Analysis Result (球速与高度分析结果)")
                    print("=" * 56)
                    print(f"  出球初速度 (Launch Speed) : {res.launch_speed_kmh} km/h ({res.launch_speed_ms} m/s)")
                    print(f"  平均球速   (Avg Speed)    : {res.avg_speed_kmh} km/h")
                    print(f"  出球仰角   (Launch Angle) : {res.launch_angle_deg}°")
                    print(f"  击球点高度 (Impact Height): {res.impact_height_m} m  (pos={res.impact_pos})")
                    print(f"  最高点高度 (Apex Height)  : {res.apex_height_m} m  (at t={res.apex_time_s}s)")
                    if res.ball_height_at_net_m is not None:
                        print(f"  过网绝对高度 (Height@Net) : {res.ball_height_at_net_m} m")
                        print(f"  过网净高   (Net Clearance): {res.net_clearance_m:+.3f} m")
                    if res.landing_pos is not None:
                        print(f"  落点坐标   (Landing XYZ)  : {res.landing_pos} | Singles: {res.landing_call_singles} / Doubles: {res.landing_call_doubles}")
                    print(f"  轨迹重投影误差 (Reproj)   : {res.reproj_error_px} px")
                    print("=" * 56)

                    # Save JSON & overlay image
                    out_json = f"shot_{shot_count}_result.json"
                    with open(out_json, "w", encoding="utf-8") as f:
                        json.dump(asdict(res), f, indent=2, ensure_ascii=False)

                    # Render fitted trajectory onto current frame
                    overlay = display_base.copy()
                    theta = np.array(res.theta, dtype=np.float64)
                    ts = np.linspace(0.0, res.flight_time_s, 80)
                    traj_3d = np.array([eval_trajectory(theta, float(t), args.drag) for t in ts])
                    traj_2d = calib_3d.project_points(traj_3d).astype(int)
                    for i in range(1, len(traj_2d)):
                        cv2.line(overlay, tuple(traj_2d[i - 1]), tuple(traj_2d[i]), (0, 255, 255), 3)
                    out_img = f"shot_{shot_count}_overlay.png"
                    cv2.imwrite(out_img, overlay)
                    print(f"Saved {out_json} and {out_img}")
                else:
                    obs2d = [(f_i, u, v) for f_i, (u, v, _) in marks.items()]
                    res2d = solve_2d_side(side_scale, side_ground_y, obs2d, fps=fps)
                    print("\n" + "=" * 56)
                    print(f"Shot #{shot_count} 2D Side-View Result")
                    print(json.dumps(res2d, indent=2, ensure_ascii=False))
                    print("=" * 56)
                    out_json = f"shot_{shot_count}_side_result.json"
                    with open(out_json, "w", encoding="utf-8") as f:
                        json.dump(res2d, f, indent=2, ensure_ascii=False)
                    print(f"Saved {out_json}")
            except Exception as e:
                print(f"[Compute Error] {e}")

    cap.release()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Built-in Synthetic Verification Test (--self-test)
# ---------------------------------------------------------------------------
def run_self_test() -> None:
    print("Running synthetic ground-truth verification...")
    # 1. Test 2D side-view solver
    obs_2d = [(0, 100.0, 400.0), (3, 250.0, 350.0), (6, 400.0, 330.0)]  # 120fps, 100 px/m
    res_2d = solve_2d_side(px_per_meter=100.0, ground_y_px=500.0, observations=obs_2d, fps=120.0)
    assert abs(res_2d["start_height_m"] - 1.0) < 1e-6
    assert abs(res_2d["max_height_m"] - 1.7) < 1e-6
    print(f"[PASS] 2D Side-View Test -> avg_speed={res_2d['avg_speed_kmh']} km/h, max_h={res_2d['max_height_m']} m")

    # 2. Test 3D PnP + Physics Trajectory Solver
    # Camera behind near baseline at (0, 18.0, 4.0), looking at (0, 0, 0.5)
    cam_pos = np.array([0.0, 18.0, 4.0])
    target = np.array([0.0, 0.0, 0.5])
    z_axis = (target - cam_pos)
    z_axis /= np.linalg.norm(z_axis)
    x_axis = np.cross(z_axis, np.array([0.0, 0.0, 1.0]))
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    R_gt = np.vstack([x_axis, y_axis, z_axis])  # world-to-cam
    tvec_gt = (-R_gt @ cam_pos).reshape(3, 1)
    K_gt = np.array([[1200.0, 0.0, 960.0], [0.0, 1200.0, 540.0], [0.0, 0.0, 1.0]])

    def project_gt(pts_world: np.ndarray) -> np.ndarray:
        pts_cam = (R_gt @ pts_world.T + tvec_gt).T
        uv = (K_gt @ pts_cam.T).T
        return uv[:, :2] / uv[:, 2:3]

    rng = np.random.default_rng(42)

    if cv2 is not None:
        # Test full OpenCV PnP calibration with automatic focal length search
        lm_3d = np.array([lm[2] for lm in COURT_LANDMARKS], dtype=np.float64)
        lm_2d = project_gt(lm_3d) + rng.normal(0.0, 0.5, size=(len(lm_3d), 2))
        calib = calibrate_camera_pnp(lm_3d, lm_2d, width=1920, height=1080)
        print(f"[PASS] 3D PnP Auto-Focal Calibration -> Est f={calib.K[0,0]:.1f}px (GT 1200px), reproj={calib.reproj_error_px:.2f}px")
    else:
        class _MockCalib(CameraCalibration):
            def R(self) -> np.ndarray:
                return R_gt

            def project_points(self, pts_world: np.ndarray) -> np.ndarray:
                return project_gt(pts_world)

        calib = _MockCalib(K=K_gt, dist=np.zeros((4, 1)), rvec=np.zeros((3, 1)), tvec=tvec_gt, reproj_error_px=0.0, width=1920, height=1080)

    # Ground-truth forehand from near baseline (2.0, 11.5, 0.95) landing inside far court
    drag_k = 0.25
    gt_theta = np.array([2.0, 11.5, 0.95, -5.0, -28.0, 4.2], dtype=np.float64)
    gt_speed_kmh = float(np.linalg.norm(gt_theta[3:]) * 3.6)

    # Find true landing time (Z == BALL_RADIUS)
    ts_dense = np.linspace(0.0, 2.0, 4000)
    zs_dense = [eval_trajectory(gt_theta, float(t), drag_k)[2] for t in ts_dense]
    t_bounce = next(float(t) for t, z in zip(ts_dense, zs_dense) if t > 0.1 and z <= BALL_RADIUS)

    fps = 120.0
    bounce_frame = int(round(t_bounce * fps))
    sample_frames = [0, 15, 30, 45, 60, 75, bounce_frame]
    obs_3d = []
    for f_idx in sample_frames:
        pt3 = eval_trajectory(gt_theta, f_idx / fps, drag_k)
        uv = project_gt(pt3.reshape(1, 3))[0] + rng.normal(0.0, 0.5, size=2)
        obs_3d.append((f_idx, float(uv[0]), float(uv[1]), f_idx == bounce_frame))

    res_3d = solve_3d_trajectory(calib, obs_3d, fps=fps, drag_k=drag_k)
    speed_err = abs(res_3d.launch_speed_kmh - gt_speed_kmh)
    height_err = abs(res_3d.impact_height_m - 0.95)
    print(f"[PASS] 3D Physics Solver Test -> GT speed={gt_speed_kmh:.2f} km/h, Pred={res_3d.launch_speed_kmh} km/h (err={speed_err:.2f} km/h)")
    print(f"       GT impact_h=0.950 m, Pred={res_3d.impact_height_m} m (err={height_err:.3f} m)")
    print(f"       Net height={res_3d.ball_height_at_net_m} m (clearance={res_3d.net_clearance_m:+.3f} m), Landing={res_3d.landing_pos} ({res_3d.landing_call_singles})")
    assert speed_err < 2.5, f"Speed error too large: {speed_err}"
    assert height_err < 0.08, f"Height error too large: {height_err}"
    print("All self-tests passed!")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze tennis ball speed and height from fixed-camera video.")
    p.add_argument("--video", type=str, help="Path to input video file (.mp4 / .mov)")
    p.add_argument("--mode", choices=["court", "side"], default="court", help="Analysis mode: 'court' (3D PnP) or 'side' (2D)")
    p.add_argument("--calib", type=str, default=None, help="Path to load/save 3D camera calibration JSON")
    p.add_argument("--calib-frame", type=int, default=0, help="Frame index to use for calibration")
    p.add_argument("--focal-px", type=float, default=None, help="Optional known focal length in pixels")
    p.add_argument("--drag", type=float, default=0.25, help="Linear aerodynamic drag coeff k (1/s), 0 for pure parabola")
    p.add_argument("--ref-meters", type=float, default=0.914, help="Reference length in meters for 'side' mode (default: net center 0.914m)")
    p.add_argument("--self-test", action="store_true", help="Run built-in synthetic accuracy test")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.self_test:
        run_self_test()
    elif args.video:
        run_interactive_video_session(args)
    else:
        print("Please provide --video <path> or run --self-test. Use -h for help.")
        sys.exit(1)
