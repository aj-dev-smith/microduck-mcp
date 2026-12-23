"""Fake mediad: what the duck can know from its own head camera.

The real robot's mediad service owns the camera and publishes derived
features rather than raw frames; these are the sim's stand-ins for them. Both
detectors are pure functions of pixels, pinhole geometry and (for the goal)
the camera's own pose from forward kinematics — nothing here reads the scene,
which is what keeps the machine digest honest: `ball_seen.*` and
`goal_seen.*` are only ever what a camera could have told the robot.

The sim server owns the head camera and its renders; it calls in here every
DET_EVERY control steps and publishes the result into the digest.
"""

import math

import numpy as np

# Head camera. The model ships a `head_camera` on the jaw_soft body, but as
# exported it sits inside the lens-housing mesh and looks backwards, so we
# re-pose it at load: nudged forward clear of the beak, aimed along the head's
# forward axis (-z of that body, +x is up), and pitched down so the floor in
# front of the feet is in frame — the real camera has to see the ball at its
# feet, and a level 70 deg lens 25 cm up does not reach it.
HEAD_CAM_FORWARD_M = 0.012
HEAD_CAM_PITCH_DEG = 20.0
HEAD_CAM_FOVY_DEG = 70.0

# "fake mediad": the ball detector that runs on head-camera pixels. Stands in
# for the real robot's mediad service, which owns the camera and publishes
# derived features rather than raw frames.
BALL_RADIUS_M = 0.035  # matches ball.xml's geom size
DET_W, DET_H = 320, 240
DET_EVERY = 10  # control steps between detections -> 5 Hz at 50 Hz control
DET_MIN_PX = 6
DET_SPEED_WINDOW_S = 0.6   # baseline for the ball-speed estimate
DET_SPEED_MIN_DT_S = 0.25  # publish null speed until the track spans this

# Goal detector (fake mediad, part 2): the goal frame is white — but so are
# the painted pitch lines and the clouds. What tells them apart is WORLD-RAY
# ELEVATION from the robot's own kinematics: sky can only exist above the
# true horizon (the floor plane is infinite), painted lines on the ground sit
# below -5.5 deg anywhere on the pitch, and the crossbar — hung at almost
# exactly camera height — lives in the narrow band between. The ceiling is
# -0.5 (not 0) because past MuJoCo's 50 m far clip the ground is not drawn
# and a 1-px sliver of sky leaks below the geometric horizon. Grazing-angle
# line pixels that do reach the band arrive 1 px per image column; posts
# stack several, hence the dense-column filter.
GOAL_DET_MIN_PX = 8
GOAL_ELEV_LO_DEG = -5.5
GOAL_ELEV_HI_DEG = -0.5
GOAL_MOUTH_OUTER_W = 0.432  # outer post faces, m -> range from angular width


NOT_SEEN = {"visible": False, "distance_m": None, "ground_distance_m": None,
            "bearing_deg": None, "elevation_deg": None,
            "est_forward_m": None, "est_left_m": None, "speed_mps": None}

GOAL_NOT_SEEN = {"visible": False, "bearing_deg": None, "width_deg": None,
                 "distance_m": None}


def detect_ball_pixels(px, fovy_deg: float = HEAD_CAM_FOVY_DEG,
                       radius_m: float = BALL_RADIUS_M) -> dict:
    """Find the orange ball in an RGB frame -> visible/distance/bearing/elevation.

    Pure pixels + pinhole geometry, no scene access: this is everything the
    real mediad could know from one camera frame. Bearing and elevation come
    from the blob centroid's ray (bearing positive to the robot's left, to
    match the yaw-rate sign convention). Range comes from the solid angle the
    blob covers — a sphere of angular radius a covers 2*pi*(1-cos a), and
    sin a = r/d. Solid angle rather than a pixel radius because the projection
    of an off-axis sphere is a stretched ellipse: a flat pixel-radius model
    reads ~30% short by 40 deg off-centre.
    """
    h, w = px.shape[:2]
    f = px.astype(np.int16)
    r, g, b = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    mask = (r > 100) & (r - b > 70) & (r - g > 40)
    if int(mask.sum()) < DET_MIN_PX:
        return dict(NOT_SEEN)
    ys, xs = np.nonzero(mask)
    fl = (h / 2) / math.tan(math.radians(fovy_deg) / 2)  # focal length, pixels
    u = (xs + 0.5 - w / 2) / fl  # +u right, +v up, in focal lengths
    v = (h / 2 - ys - 0.5) / fl
    omega = float(np.sum((1.0 + u * u + v * v) ** -1.5)) / (fl * fl)
    cos_a = min(1.0, max(-1.0, 1.0 - omega / (2 * math.pi)))
    sin_a = math.sqrt(max(1e-12, 1.0 - cos_a * cos_a))
    uc, vc = float(u.mean()), float(v.mean())
    return {
        "visible": True,
        "distance_m": round(radius_m / sin_a, 3),
        "bearing_deg": round(-math.degrees(math.atan(uc)), 3),
        "elevation_deg": round(math.degrees(math.atan(vc / math.sqrt(1 + uc * uc))), 3),
    }


def detect_goal_pixels(px, cam_rot, fovy_deg: float = HEAD_CAM_FOVY_DEG) -> dict:
    """Find the white goal frame in an RGB frame -> visible/bearing/width/range.

    Pixels + pinhole geometry + the camera's own pose (forward kinematics) —
    nothing reads the scene. White mask, then the elevation band that only the
    goal frame occupies (see GOAL_ELEV_* above), then the dense-column filter
    that rejects grazing-angle painted lines. Bearing is the horizontal WORLD
    azimuth of the blob centroid returned relative to the camera's yaw — i.e.
    robust to the head being pitched. Range comes from the angular width of
    the mouth when both edges are inside the frame; a partial view (goal
    half out of frame) publishes bearing but null distance.
    """
    h, w = px.shape[:2]
    f = px.astype(np.int16)
    r, g, b = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    white = (mn > 150) & (mx - mn < 35)
    ys, xs = np.nonzero(white)
    if len(xs) < GOAL_DET_MIN_PX:
        return dict(GOAL_NOT_SEEN)
    fl = (h / 2) / math.tan(math.radians(fovy_deg) / 2)
    u = (xs + 0.5 - w / 2) / fl
    v = (h / 2 - ys - 0.5) / fl
    d = np.stack([u, v, -np.ones_like(u)], axis=1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    wd = d @ np.asarray(cam_rot).reshape(3, 3).T  # rays in world frame
    elev = np.degrees(np.arcsin(np.clip(wd[:, 2], -1.0, 1.0)))
    band = (elev > GOAL_ELEV_LO_DEG) & (elev < GOAL_ELEV_HI_DEG)
    if int(band.sum()) < GOAL_DET_MIN_PX:
        return dict(GOAL_NOT_SEEN)
    xb = xs[band]
    cols = np.bincount(xb, minlength=w)
    dense = cols[xb] >= 2
    if int(dense.sum()) < GOAL_DET_MIN_PX:
        return dict(GOAL_NOT_SEEN)
    uk, xk, wk = u[band][dense], xb[dense], wd[band][dense]
    # centroid azimuth in the world's horizontal plane, then back to a
    # camera-yaw-relative bearing (positive left, like ball bearing)
    mean_dir = wk.mean(axis=0)
    az_w = math.atan2(mean_dir[1], mean_dir[0])
    fwd_w = np.asarray(cam_rot).reshape(3, 3) @ np.array([0.0, 0.0, -1.0])
    cam_az = math.atan2(fwd_w[1], fwd_w[0])
    bearing = math.degrees((az_w - cam_az + math.pi) % (2 * math.pi) - math.pi)
    span = math.degrees(math.atan(float(uk.max())) - math.atan(float(uk.min())))
    dist = None
    if xk.min() > 2 and xk.max() < w - 3 and span > 2.0:
        est = (GOAL_MOUTH_OUTER_W / 2) / math.tan(math.radians(span) / 2)
        if 0.2 < est < 4.5:  # the pitch is 3.2 m long; junk reads 15 m
            dist = round(est, 3)
    return {"visible": True, "bearing_deg": round(bearing, 3),
            "width_deg": round(span, 3), "distance_m": dist,
            "_azimuth_w_rad": az_w}
