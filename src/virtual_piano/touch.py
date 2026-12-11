"""Per-finger state machine that turns plane motion and finger depth into key strikes."""

TOUCH_DWELL_SECONDS = 0.025
RELEASE_DWELL_SECONDS = 0.08
PRESS_SPEED_MM_PER_SECOND = 9.0
MIN_PRESS_TRAVEL_MM = 0.45
REQUIRED_STRIKE_FRAMES = 2
RETRIGGER_COOLDOWN = 0.12
DEPTH_DELTA_THRESHOLD = 0.009
FLEXION_DELTA_THRESHOLD = 0.035
STRONG_DEPTH_DELTA = 0.025
STRONG_FLEXION_DELTA = 0.10


def update_touch_state(state, note, now, toward_speed, depth_delta, flexion_delta, elapsed,
                       in_contact_zone=True):
    """Detect a virtual strike from plane motion plus calibrated finger depth."""
    if state["pressed"] and note != state["note"]:
        old_note = state["note"]
        state.update(pressed=False, note=None, outside_since=None, last_release=now)
        state["candidate"] = note
        state["candidate_since"] = now
        state["strike_seen"] = False
        state["strike_frames"] = 0
        state["approach_travel"] = 0.0
        state["depth_active"] = False
        return "release", old_note

    if note != state["candidate"]:
        state["candidate"] = note
        state["candidate_since"] = now
        state["strike_seen"] = False
        state["strike_frames"] = 0
        state["approach_travel"] = 0.0
        state["depth_active"] = False
        state["outside_since"] = None

    if note is None:
        if state["pressed"] and state["outside_since"] is None:
            state["outside_since"] = now
        if state["pressed"] and now - state["outside_since"] >= RELEASE_DWELL_SECONDS:
            old_note = state["note"]
            state.update(pressed=False, note=None, outside_since=None, last_release=now)
            return "release", old_note
        return None, None

    state["outside_since"] = None
    depth_press = (
        (depth_delta >= DEPTH_DELTA_THRESHOLD
         and flexion_delta >= FLEXION_DELTA_THRESHOLD)
        or depth_delta >= STRONG_DEPTH_DELTA
        or flexion_delta >= STRONG_FLEXION_DELTA
    )
    if toward_speed >= PRESS_SPEED_MM_PER_SECOND and (depth_press or in_contact_zone):
        state["strike_seen"] = True
        state["strike_time"] = now
        state["strike_frames"] += 1
        state["approach_travel"] += toward_speed * elapsed
        state["depth_active"] = True
    elif toward_speed < -PRESS_SPEED_MM_PER_SECOND or depth_delta < -DEPTH_DELTA_THRESHOLD:
        state["strike_frames"] = 0
        state["approach_travel"] = 0.0
        state["depth_active"] = False
    recent_strike = state["strike_seen"] and now - state["strike_time"] <= 0.25
    if (not state["pressed"] and now - state["last_release"] >= RETRIGGER_COOLDOWN
            and recent_strike
            and state["strike_frames"] >= REQUIRED_STRIKE_FRAMES
            and state["approach_travel"] >= MIN_PRESS_TRAVEL_MM
            and now - state["candidate_since"] >= TOUCH_DWELL_SECONDS):
        state.update(pressed=True, note=note)
        return "press", note
    return None, None


def new_touch_state(now):
    return {
        "position": None,
        "local_position": None,
        "depth_position": None,
        "previous_time": now,
        "note": None,
        "pressed": False,
        "candidate": None,
        "candidate_since": now,
        "outside_since": None,
        "strike_seen": False,
        "strike_time": now,
        "strike_frames": 0,
        "approach_travel": 0.0,
        "depth_baseline": None,
        "flexion_baseline": None,
        "depth_active": False,
        "last_release": -RETRIGGER_COOLDOWN,
    }
