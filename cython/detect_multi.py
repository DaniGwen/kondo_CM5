import sys
import asyncio
import time
import faulthandler
import argparse

# Hardware Libraries
from pykondo import Kondo
import vision
from vision import VisionBridge
import models

# Custom Modules
from modules import rcb4_sensor_reader
from modules import head_tracking
from modules import distance_sensor
from modules import manual_servo_controller
from modules.config import *
from modules.motion_controller import MotionController
from modules import behaviors
from modules import system_utils

# --- Global State ---
rotate_head_event = asyncio.Event()

# A missed detection is not necessarily a lost person. Count only valid
# camera frames and wait before allowing any automatic search movement.
TARGET_LOSS_GRACE_SECONDS = 5.0
TARGET_LOSS_MIN_FRAMES = 3
TURN_SETTLE_SECONDS = 3.0
VISION_STATUS_INTERVAL = 2.0
VISION_STALL_DIAGNOSTIC_SECONDS = 15.0
TRACKING_CAMERA_RESOLUTION = (640, 480)
PERSON_ACQUIRE_SCORE = 0.35
PERSON_KEEP_SCORE = 0.25
FACE_ACQUIRE_SCORE = 0.50
FACE_KEEP_SCORE = 0.35


class PreviewQuit(Exception):
    pass

# Shared State
state = {
    "last_face_seen_time": time.time(),
    "last_motion_time": 0,
    "is_sitting": False,
    "wave_played": False,
    "motion_cycle_index": 0,
    "distance_cm": 999.0,
    "current_pan": head_tracking.PAN_CENTER,
    "current_tilt": head_tracking.TILT_CENTER,
    "return_steps_pending": 0,
    "tracking_active": False,
    "tracking_interval": 0.12,
    "tracking_gain_pan": 20.0,
    "tracking_max_pan_step": 4.0,
    # Smaller horizontal deadzone and regular scan speed.
    "tracking_pan_deadzone": 0.04,
    "tracking_pan_speed": head_tracking.PAN_SPEED_NORMAL,
    "tracking_vertical_anchor": 0.35,
    "tracking_tilt_deadzone": 0.05,
    "tracking_gain_tilt": 90.0,
    "tracking_max_tilt_step": 10.0,
    "tracking_tilt_direction": 1.0,
    "tracking_hold_tilt": True,
    "pan_feedback_enabled": True,
    "tracking_direction": head_tracking.TRACKING_DIRECTION,
    "distance_sensor_enabled": True,
    # STRICT FILTER: The robot will only track humans.
    "target_priorities": ["person"],
}


class TargetLoss:
    """Debounce missing detections without using the program startup time."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.since = None
        self.missed_frames = 0

    def observe_miss(self, now):
        if self.since is None:
            self.since = now
        self.missed_frames += 1
        elapsed = now - self.since
        confirmed = (
            elapsed >= TARGET_LOSS_GRACE_SECONDS
            and self.missed_frames >= TARGET_LOSS_MIN_FRAMES
        )
        return elapsed, confirmed


class CandidateLock:
    """Require consecutive plausible detections before commanding the head."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.center = None
        self.matches = 0
        self.locked_center = None
        self.unmatched_since = None

    @staticmethod
    def normalized_center(candidate, width, height):
        x, y, w, h = candidate.bbox
        return ((x + w / 2) / width, (y + h / 2) / height)

    @staticmethod
    def separation(a, b):
        return max(abs(x - y) for x, y in zip(a, b))

    def choose(self, candidates, width, height, tracking, keep_score, acquire_score=None):
        if not candidates:
            if tracking and self.unmatched_since is None:
                self.unmatched_since = time.monotonic()
            return None
        if not tracking or self.locked_center is None:
            self.unmatched_since = None
            return max(candidates, key=lambda obj: obj.score)

        # Keep the existing person instead of jumping to a stronger detection
        # on the opposite side of the image.
        nearby = [obj for obj in candidates if obj.score >= keep_score and
                  self.separation(self.normalized_center(obj, width, height), self.locked_center) <= 0.20]
        if nearby:
            self.unmatched_since = None
            return min(nearby, key=lambda obj: (self.separation(self.normalized_center(obj, width, height), self.locked_center), -obj.score))

        # If a person reappears farther from the old box, don't reject them
        # for the entire 5-second loss timeout. Re-lock only a single strong
        # candidate after a short gap; accept() still requires consistency.
        now = time.monotonic()
        if self.unmatched_since is None:
            self.unmatched_since = now
        strong = [obj for obj in candidates if obj.score >= (keep_score if acquire_score is None else acquire_score)]
        if now - self.unmatched_since >= 0.5 and len(strong) == 1:
            return strong[0]
        return None

    def accept(self, candidate, width, height, tracking, acquire_score, keep_score):
        minimum = keep_score if tracking else acquire_score
        if candidate is None or candidate.score < minimum:
            self.center = None
            self.matches = 0
            return False
        center = self.normalized_center(candidate, width, height)
        if self.center is None or self.separation(center, self.center) > 0.20:
            self.matches = 1
        else:
            self.matches += 1
        self.center = center
        accepted = self.matches >= (2 if tracking else 3)
        if accepted:
            self.locked_center = center
            self.unmatched_since = None
        return accepted


def reset_search():
    state["search_stage"] = 0
    state["search_stage_start"] = None
    state["search_done"] = False
    state["lost_turn_done"] = False


def load_labels(file_path):
    """Reads a labels.txt file and returns a dictionary mapping IDs to strings."""
    labels = {}
    try:
        with open(file_path, "r") as f:
            for i, line in enumerate(f.readlines()):
                line = line.strip()
                if not line:
                    continue

                parts = line.split(" ", 1)
                if parts[0].isdigit():
                    labels[int(parts[0])] = parts[1].lower()
                else:
                    labels[i] = line.lower()

        print(f"Loaded {len(labels)} classes from {file_path}")
    except Exception as e:
        print(f"[WARNING] Could not load {file_path}: {e}")

    return labels


async def idle_manager_task(mc, ms):
    print("Starting Idle Manager...")
    head = head_tracking.HeadBehavior(mc.kondo, ms, rotate_head_event, state)

    while True:
        await rotate_head_event.wait()
        if state["tracking_active"]:
            rotate_head_event.clear()
            continue
        if mc.locked():
            await asyncio.sleep(0.1)
            continue
        idle_time = time.time() - state["last_face_seen_time"]

        if state["distance_sensor_enabled"] and idle_time > SIT_DOWN_THRESHOLD and not state["is_sitting"]:
            print(f"Idle for {idle_time:.1f}s. Sitting Down...")

            if state.get("needs_home_reset", False):
                print("Resetting legs before sitting...")
                await mc.run(
                    MOTION_HOME_STAND_ID, state=state, sleep_time=1.5, continuous=True
                )
                state["needs_home_reset"] = False

            if not rotate_head_event.is_set() or state["tracking_active"]:
                continue

            state["is_sitting"] = True
            state["is_walking_fwd"] = False
            state["is_walking_back"] = False
            state["return_steps_pending"] = 0

            ms.center()
            head.move_pan(0)
            await asyncio.sleep(0.5)

            if not rotate_head_event.is_set() or state["tracking_active"]:
                state["is_sitting"] = False
                continue

            print("Executing Sit Down motion...")
            await mc.run(
                MOTION_SIT_DOWN_ID, state=state, sleep_time=4.0, continuous=True
            )
            if not rotate_head_event.is_set() or state["tracking_active"]:
                continue
            print(f"Disabling Torque (Motion {MOTION_TORQUE_OFF_ID})...")
            await mc.run(MOTION_TORQUE_OFF_ID, state=state, sleep_time=3.0)

        if not await head.check_environment():
            continue
        await asyncio.sleep(5.0 if state["is_sitting"] else 1.0)


async def detect_logic(mc, ms, face_mode=False, preview=None):
    model_path = models.FACE_DETECTION_MODEL if face_mode else models.OBJECT_DETECTION_MODEL
    print(f"{COLOR_MAGENTA}Loading {'Face' if face_mode else 'Multi-Object'} Vision Model...{COLOR_RESET}")
    detector = VisionBridge(model_path)
    frames = detector.get_frames(size=TRACKING_CAMERA_RESOLUTION)

    label_map = {0: "face"} if face_mode else load_labels(models.OBJECT_DETECTION_LABELS)
    acquire_score = FACE_ACQUIRE_SCORE if face_mode else PERSON_ACQUIRE_SCORE
    keep_score = FACE_KEEP_SCORE if face_mode else PERSON_KEEP_SCORE
    state["tracking_vertical_anchor"] = 0.5 if face_mode else 0.35
    print(
        f"{COLOR_MAGENTA}Multi-Object Vision System Ready. (Tracking Debug: ON){COLOR_RESET}"
    )

    target_loss = TargetLoss()
    candidate_lock = CandidateLock()
    last_target_pan = None
    search_not_before = 0.0
    first_frame = True
    blink_task = None
    last_status_time = None
    frame_count = 0
    try:
        print(
            f"{COLOR_YELLOW}[INIT] Centering head and resetting state...{COLOR_RESET}"
        )
        state["current_pan"] = 0
        state["current_tilt"] = head_tracking.TILT_CENTER
        mc.kondo.set_angle(
            head_tracking.SERVO_ID_HEAD_PAN, 0, head_tracking.PAN_SPEED_NORMAL
        )
        try:
            ms.center()
        except Exception:
            pass

        await asyncio.sleep(1.0)
        rotate_head_event.clear()
        reset_search()
        # If a native camera, inference or FTDI call blocks, print its Python
        # stack on stderr rather than leaving the console completely silent.
        faulthandler.dump_traceback_later(VISION_STALL_DIAGNOSTIC_SECONDS)

        while True:
            # ---------- CAMERA READ ----------
           try:
                frame = next(frames)
                if frame is None:
                    raise ValueError("Camera returned empty frame")
                frame_height, frame_width = frame.shape[:2] if hasattr(frame, "shape") else frame.size[::-1]
           except StopIteration:
                print(f"{COLOR_RED}[WARNING] Camera stream ended! Reconnecting...{COLOR_RESET}")
                rotate_head_event.clear()
                target_loss.reset()
                candidate_lock.reset()
                head_tracking.reset_pan_feedback(state)
                if state.get("tilt_pwm_active", False):
                    ms.stop()
                reset_search()
                state["tracking_active"] = False
                last_target_pan = None
                search_not_before = 0.0
                first_frame = True
                last_status_time = None
                await asyncio.sleep(1.0)
                faulthandler.dump_traceback_later(VISION_STALL_DIAGNOSTIC_SECONDS)
                # Reinitialize the generator to force OpenCV to reconnect to the hardware
                frames = detector.get_frames(size=TRACKING_CAMERA_RESOLUTION)
                continue
           except Exception as e:
                print(f"{COLOR_RED}[ERROR] Camera feed dropped! Reconnecting...{COLOR_RESET}")
                rotate_head_event.clear()
                target_loss.reset()
                candidate_lock.reset()
                head_tracking.reset_pan_feedback(state)
                if state.get("tilt_pwm_active", False):
                    ms.stop()
                reset_search()
                state["tracking_active"] = False
                last_target_pan = None
                search_not_before = 0.0
                first_frame = True
                last_status_time = None
                await asyncio.sleep(1.0)
                faulthandler.dump_traceback_later(VISION_STALL_DIAGNOSTIC_SECONDS)
                frames = detector.get_frames(size=TRACKING_CAMERA_RESOLUTION)
                continue

            # ---------- EVERYTHING ELSE ----------
           try:
                if first_frame:
                    print(f"[VISION] Frame received ({frame_width}x{frame_height}); running first inference...", flush=True)
                all_objects = detector.get_objects(frame, threshold=0.15)
                if first_frame:
                    print(f"[VISION] First inference completed: {len(all_objects)} object(s).", flush=True)
                    if state["distance_sensor_enabled"]:
                        print("[VISION] Reading RCB-4 foot sensors...", flush=True)
                    # Do not count torque/home/model/camera startup as target loss.
                    state["last_face_seen_time"] = time.time()
                    state["last_target_seen_time"] = state["last_face_seen_time"]
                dist = state["distance_cm"]
                if state["distance_sensor_enabled"]:
                    rcb4_sensor_reader.update_foot_sensors(mc, state)
                if first_frame:
                    print("[VISION] First RCB-4 sensor read completed." if state["distance_sensor_enabled"] else "[VISION] Distance sensor disabled; head tracking only.", flush=True)
                    first_frame = False
                frame_count += 1

                candidates = []
                tracking_target_name = ""

                if face_mode:
                    if all_objects:
                        candidates = list(all_objects)
                        tracking_target_name = "face"
                else:
                    for priority_label in state["target_priorities"]:
                        candidates = []
                        for obj in all_objects:
                            obj_id = getattr(obj, 'id', None)
                            detected_name = str(label_map.get(obj_id, getattr(obj, 'label', ''))).lower()
                            if detected_name == priority_label.lower():
                                candidates.append(obj)
                        if candidates:
                            tracking_target_name = priority_label.lower()
                            break

                best_candidate = max(candidates, key=lambda obj: obj.score) if candidates else None
                tracking_target = candidate_lock.choose(
                    candidates, frame_width, frame_height,
                    state["tracking_active"], keep_score, acquire_score
                )
                if not candidate_lock.accept(
                    tracking_target, frame_width, frame_height,
                    state["tracking_active"], acquire_score, keep_score
                ):
                    tracking_target = None

                now = time.monotonic()
                if last_status_time is None or now - last_status_time >= VISION_STATUS_INTERVAL:
                    target_status = f"{tracking_target_name} ({tracking_target.score:.2f})" if tracking_target else "none"
                    candidate_status = f"{best_candidate.score:.2f}" if best_candidate else "none"
                    distance_status = f"{dist:.1f} cm" if state["distance_sensor_enabled"] else "disabled"
                    print(
                        f"[VISION] Frame {frame_count} | Objects: {len(all_objects)} | "
                        f"Candidate: {candidate_status} | Target: {target_status} | Distance: {distance_status} | "
                        f"Search stage: {state.get('search_stage', 0)} | Motion busy: {mc.locked()}",
                        flush=True,
                    )
                    last_status_time = now
                    faulthandler.dump_traceback_later(VISION_STALL_DIAGNOSTIC_SECONDS)

                if tracking_target:
                    if not state["tracking_active"]:
                        head_tracking.reset_pan_feedback(state)
                        print(f"{COLOR_MAGENTA}!!! TARGET ACQUIRED [{tracking_target_name}] - TRACKING (score: {getattr(tracking_target, 'score', 0.0):.2f}) !!!{COLOR_RESET}")
                    # Cancel every search immediately, before any other behavior awaits.
                    rotate_head_event.clear()
                    target_loss.reset()
                    reset_search()
                    search_not_before = 0.0
                    state["tracking_active"] = True
                    state["last_target_seen_time"] = time.time()
                    state["last_face_seen_time"] = state["last_target_seen_time"]

                obstacle_active = False
                if state["distance_sensor_enabled"]:
                    obstacle_active = await behaviors.check_obstacle_safety(
                        dist, state, mc, ms, rotate_head_event
                    )

                if tracking_target:
                    if state["distance_sensor_enabled"] and not obstacle_active:
                        if await behaviors.handle_wake_up(state, mc, ms, rotate_head_event):
                            continue

                    is_investigating = (getattr(mc, 'current_motion', None) == MOTION_CROUCH_ID)
                    if not mc.locked() or is_investigating:
                        head_tracking.track_face(
                            mc.kondo, ms, tracking_target, frame_width, frame_height, state
                        )
                        if state.get("pan_readback_enabled", False) and not mc.locked():
                            head_tracking.update_pan_readback(mc.kondo, state)
                    last_target_pan = state["current_pan"]

                else:
                    idle_time, lost = target_loss.observe_miss(time.monotonic())
                    if not lost:
                        # Hold the last tracked pose during short detection gaps.
                        rotate_head_event.clear()
                    else:
                        if state["tracking_active"]:
                            print(f"{COLOR_YELLOW}[VISION] Target lost for {idle_time:.1f}s ({target_loss.missed_frames} frames).{COLOR_RESET}")
                            candidate_lock.reset()
                            head_tracking.reset_pan_feedback(state)
                            if state.get("tilt_pwm_active", False):
                                ms.stop()
                        state["tracking_active"] = False

                        if obstacle_active or 2.0 < dist < DISTANCE_THRESHOLD:
                            rotate_head_event.clear()
                            if (
                                2.0 < dist < DISTANCE_THRESHOLD
                                and not state["is_sitting"]
                                and (blink_task is None or blink_task.done())
                            ):
                                blink_task = asyncio.create_task(system_utils.blink_led(0.5))
                        elif state["is_sitting"] or state["search_done"]:
                            if not mc.locked() and not rotate_head_event.is_set():
                                print(f"{COLOR_MAGENTA}Area clear. Resuming environment check.{COLOR_RESET}")
                                rotate_head_event.set()
                        else:
                            # The persistent search owns the head until it finishes.
                            # Never quick-turn based on a pan angle from an idle scan.
                            rotate_head_event.clear()
                            if not mc.locked() and time.monotonic() >= search_not_before:
                                turned = False
                                if (state["distance_sensor_enabled"] and 2.0 < dist < 999.0
                                    and last_target_pan is not None and state["search_stage"] == 0):
                                    turned = await behaviors.handle_lost_face_turn(
                                        idle_time, state, mc, pan=last_target_pan
                                    )
                                if turned:
                                    search_not_before = time.monotonic() + TURN_SETTLE_SECONDS
                                else:
                                    await behaviors.handle_persistent_search(idle_time, state, mc, ms)

                if state["distance_sensor_enabled"]:
                    await manual_servo_controller.handle_dynamic_lean(state, mc)

                if preview is not None and not preview.show(
                    frame, candidates, tracking_target,
                    tracking_target_name or ("face" if face_mode else "person"),
                    state, motion_busy=mc.locked(), deadzone=state["tracking_pan_deadzone"]
                ):
                    raise PreviewQuit()

           except PreviewQuit:
                raise
           except Exception as e:
                import traceback
                print(f"{COLOR_RED}[LOOP ERROR] {type(e).__name__}: {e}{COLOR_RESET}")
                traceback.print_exc()
                await asyncio.sleep(0.05)

           await asyncio.sleep(0.001)
    finally:
        faulthandler.cancel_dump_traceback_later()
        print(f"{COLOR_RED}[SHUTDOWN] Releasing Camera Hardware...{COLOR_RESET}")
        if hasattr(frames, "close"):
            frames.close()


async def main(face_mode=False, distance_sensor_enabled=True, reverse_pan=False, preview=None, pan_readback=False, reverse_tilt=False):
    print(
        f"{COLOR_MAGENTA}--- Robot Control System Init (Multi-Target Mode) ---{COLOR_RESET}"
    )

    state["distance_sensor_enabled"] = distance_sensor_enabled
    state["pan_readback_enabled"] = pan_readback
    state["tracking_direction"] = -head_tracking.TRACKING_DIRECTION if reverse_pan else head_tracking.TRACKING_DIRECTION
    print(f"[TRACK] Pan direction: {state['tracking_direction']:+.1f}", flush=True)
    state["tracking_tilt_direction"] = -1.0 if reverse_tilt else 1.0
    print(f"[TRACK] Tilt direction: {state['tracking_tilt_direction']:+.1f}", flush=True)
    system_utils.setup_gpio(enable_distance_sensor=distance_sensor_enabled)

    ms = head_tracking.MicroServo(TILT_SERVO_PIN, state)
    kondo = Kondo()
    if kondo.init() < 0:
        raise RuntimeError("Kondo initialization failed; refusing to execute motions.")

    mc = MotionController(kondo, MOTION_DEFAULT_TIMEOUT)

    print(
        f"{COLOR_MAGENTA}Enabling Torque (Motion {MOTION_TORQUE_ON_ID})...{COLOR_RESET}"
    )
    await mc.run(MOTION_TORQUE_ON_ID, state=state, sleep_time=2.0)

    print(
        f"{COLOR_MAGENTA}Executing HOME POS (ID 2)... Robot will stand/reset.{COLOR_RESET}"
    )
    await mc.run(MOTION_HOME_STAND_ID, state=state)

    state["current_pan"] = 0
    state["current_tilt"] = head_tracking.TILT_CENTER
    state["is_sitting"] = False
    state["last_face_seen_time"] = time.time()
    state["tracking_active"] = False
    rotate_head_event.clear()

    tasks = [
        asyncio.create_task(idle_manager_task(mc, ms)),
        asyncio.create_task(detect_logic(mc, ms, face_mode=face_mode, preview=preview)),
    ]
    if distance_sensor_enabled:
        tasks.append(asyncio.create_task(distance_sensor.distance_task(state, TRIG_PIN, ECHO_PIN)))
    try:
        await asyncio.gather(*tasks)
    except PreviewQuit:
        print("[PREVIEW] Stop requested.")
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        ms.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kondo person/face tracking")
    parser.add_argument("--face", action="store_true", help="Use the dedicated face detection model for close-up tracking")
    parser.add_argument("--no-distance-sensor", action="store_true", help="Disable ultrasonic sensing and autonomous body search movements")
    parser.add_argument("--reverse-pan", action="store_true", help="Invert horizontal tracking correction for reversed camera/servo orientation")
    parser.add_argument("--reverse-tilt", action="store_true", help="Invert vertical tracking correction if the tilt servo is mounted in reverse")
    parser.add_argument("--preview", action="store_true", help="Show a live camera window with target boxes and tracking feedback")
    parser.add_argument("--pan-readback", action="store_true", help="Read the RCB-4 head position every two seconds while tracking for diagnostics")
    args = parser.parse_args()
    preview = None
    try:
        if args.preview:
            try:
                preview = vision.TrackingPreview()
            except RuntimeError as exc:
                parser.exit(1, f"[PREVIEW] {exc}\n")
        asyncio.run(main(face_mode=args.face, distance_sensor_enabled=not args.no_distance_sensor, reverse_pan=args.reverse_pan, preview=preview, pan_readback=args.pan_readback, reverse_tilt=args.reverse_tilt))
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        if preview is not None:
            preview.close()
        system_utils.cleanup_gpio()
