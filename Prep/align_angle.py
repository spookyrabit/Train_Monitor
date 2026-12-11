"""Angle rules for Align_Video, without OpenCV (so they can be tested anywhere).

Angles are in degrees, image coordinates: positive = the train's right side is lower (tilted clockwise).
Align_Video rotates the video by +angle to level it.
"""
import statistics

RAIL_MAX_ANGLE = 15.0     # rail lines steeper than this are ignored; the body angle is clamped to it
MIN_ROTATE_ANGLE = 0.2    # a smaller tilt is not worth decoding and re-encoding the whole video
ANGLE_SAMPLE_FRAMES = 8   # frames looked at to estimate the angle


def normalize_angle(angle):
    """Maps any angle into (-45, 45] by adding or subtracting multiples of 90.

    cv2.minAreaRect's angle depends on the OpenCV version (it is in [-90, 0) in older and some newer
    builds, in (0, 90] since 4.5.1), but it is always the same tilt modulo 90 degrees.
    """
    return 45.0 - ((45.0 - angle) % 90.0)


def clamp_angle(angle, limit=RAIL_MAX_ANGLE):
    return max(-limit, min(limit, angle))


def sample_frame_indexes(total_frames, count=ANGLE_SAMPLE_FRAMES):
    """Up to count frame numbers spread evenly over the video (the same video gives the same frames)."""
    total_frames, count = int(total_frames), int(count)
    if total_frames <= 0 or count <= 0:
        return []
    if total_frames <= count:
        return list(range(total_frames))
    return [round(i * (total_frames - 1) / (count - 1)) for i in range(count)] if count > 1 else [0]


def choose_angle(rail_angles, body_angles):
    """The angle to rotate by: the rail angle if any rail was found, else the body angle (weight 1, clamped).

    Returns (angle, source) with source "rail", "body" or "none" (0.0 when nothing was found).
    """
    if rail_angles:
        return statistics.median(rail_angles), "rail"
    if body_angles:
        return clamp_angle(statistics.median(body_angles)), "body"
    return 0.0, "none"


def needs_rotation(angle):
    """False for a tilt too small to matter: the video file is then left untouched."""
    return abs(angle) >= MIN_ROTATE_ANGLE
