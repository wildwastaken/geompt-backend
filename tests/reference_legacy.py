"""The hackathon measurement logic, copied from upstream ``main.py``.

Source: GeomPT/backend@55a48e9 (its capture logic is unchanged from the
HackMIT version, commit 275b3d0 of Sep 15 2024), ``handle_send_frame`` lines 285-372 and
``save_measurement`` lines 462-471, plus the 0.3 visibility gate from
``opencv_logic.process_frame``. The only edits are mechanical: the socket
emits / uploads are replaced by a returned tuple, ``time.time()`` by the
sample time, and ``processed_frame`` by the sample time.

It exists so ``test_legacy_port.py`` can prove that ``rom.legacy`` behaves
identically to what actually ran at HackMIT. Do not "fix" anything here.
"""

USE_COUNTDOWN = True
USE_ANGLE_SMOOTHING = True
USE_MEASUREMENT_DELAY = True
USE_CONFIDENCE_THRESHOLD = True


def new_state():
    return {
        "measurement_started": (False if USE_COUNTDOWN else True),
        "max_angle": None,
        "max_angle_frame": None,
        "max_angle_confidence": None,
        "below_threshold_counter": 0,
        "required_below_threshold_frames": 10 if USE_MEASUREMENT_DELAY else 1,
        "countdown_started": USE_COUNTDOWN,
        "countdown_time": 3,  # Seconds
        "countdown_start_time": None,
        "angle_history": [] if USE_ANGLE_SMOOTHING else None,
        "angle_history_size": 5,  # Number of frames to average over
        "missing_landmarks_counter": 0,
        "max_missing_landmarks_frames": 30,  # Adjust as needed
    }


def step(measurement_state, now, angle, confidence):
    """One frame. Returns None, ("captured", max_angle, frame_time) or ("failed", reason)."""
    # opencv_logic.process_frame only computes an angle when every landmark
    # is at least 0.3 visible.
    if confidence is not None and confidence < 0.3:
        angle = None

    if USE_COUNTDOWN and measurement_state.get("countdown_started", False):
        if measurement_state["countdown_start_time"] is None:
            measurement_state["countdown_start_time"] = now
        elapsed_time = now - measurement_state["countdown_start_time"]
        remaining_time = measurement_state["countdown_time"] - elapsed_time
        if remaining_time <= 0:
            measurement_state["countdown_started"] = False
            measurement_state["measurement_started"] = True
    elif not USE_COUNTDOWN or measurement_state.get("measurement_started", False):
        if angle is not None:
            if USE_ANGLE_SMOOTHING:
                angle_history = measurement_state["angle_history"]
                angle_history.append(angle)
                if len(angle_history) > measurement_state["angle_history_size"]:
                    angle_history.pop(0)
                smoothed_angle = sum(angle_history) / len(angle_history)
            else:
                smoothed_angle = angle

            current_max_angle = measurement_state["max_angle"]
            if current_max_angle is None or smoothed_angle > current_max_angle:
                measurement_state["max_angle"] = smoothed_angle
                measurement_state["max_angle_frame"] = now
                measurement_state["below_threshold_counter"] = 0
                measurement_state["max_angle_confidence"] = confidence
            elif current_max_angle - smoothed_angle >= 20:
                if USE_MEASUREMENT_DELAY:
                    measurement_state["below_threshold_counter"] += 1
                    if (
                        measurement_state["below_threshold_counter"]
                        >= measurement_state["required_below_threshold_frames"]
                    ):
                        measurement_state["measurement_started"] = False
                        return _save_measurement(measurement_state)
                else:
                    measurement_state["measurement_started"] = False
                    return _save_measurement(measurement_state)
            else:
                measurement_state["below_threshold_counter"] = 0
        else:
            measurement_state["missing_landmarks_counter"] += 1
            if (
                measurement_state["missing_landmarks_counter"]
                >= measurement_state["max_missing_landmarks_frames"]
            ):
                measurement_state["measurement_started"] = False
                return ("failed", "missing_landmarks")
    return None


def _save_measurement(measurement_state):
    max_angle_confidence = measurement_state.get("max_angle_confidence", 0)
    if USE_CONFIDENCE_THRESHOLD and (
        max_angle_confidence is None or max_angle_confidence < 0.5
    ):
        return ("failed", "low_confidence")
    return ("captured", measurement_state["max_angle"], measurement_state["max_angle_frame"])
