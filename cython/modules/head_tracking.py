import time
import asyncio
from gpiozero import Servo

# --- Constants ---

# Kondo Servo (Pan)
SERVO_ID_HEAD_PAN = 0

# STANDARD LIMITS
PAN_LIMIT_RIGHT = -41
PAN_LIMIT_LEFT = 45

PAN_CENTER = 0
PAN_SPEED_NORMAL = 0.3
PAN_SPEED_FAST = 0.1

# Micro Servo (Tilt) Settings
# NOTE: Lower value = Physically Higher/Up
TILT_CENTER = 740  # Standing Center
TILT_UP = 580
TILT_DOWN = 880

# --- SITTING TILT SETTINGS ---
TILT_CENTER_SITTING = 600  
TILT_UP_SITTING = 500  

# Servo Sweep Settings
SWEEP_STEP = 40
SWEEP_DELAY = 0.01

# Scan Settings
LOOK_PAUSE = 1.0

# Tracking Tuning
DEBUG_TRACKING = True

# === TUNING UPDATES FOR STABILITY ===
TRACKING_GAIN_PAN = 35.0      # Increased to react faster
TRACKING_GAIN_TILT = 50.0      
TRACKING_DEADZONE = 0.08
MAX_PAN_STEP = 12.0           # Quadrupled to eliminate the slow-motion tracking
MAX_TILT_STEP = 8.0      
TRACKING_DIRECTION = 1.0
# ====================================


# --- Classes ---

class MicroServo:
    """Controls the Tilt Servo using modern gpiozero for CM5 compatibility."""

    def __init__(self, gpio, state_ref):
        self.gpio = gpio
        self.state = state_ref
        # Do not let gpiozero briefly drive its default 1500 us midpoint:
        # the calibrated head tilt range is much narrower.
        self.servo = Servo(gpio, initial_value=None, min_pulse_width=0.0005, max_pulse_width=0.0025)
        self._last_commanded_us = None
        self.set_us(TILT_CENTER)
        
        # Give it a moment to reach center on boot, then instantly detach to prevent jitter
        time.sleep(0.2)
        self.stop()

    def set_us(self, us):
        us = max(500, min(2500, round(us)))
        # Skip re-driving the servo for tiny changes — eliminates jitter
        # Compare with the last actual command so small steps accumulate.
        if self._last_commanded_us is not None and abs(us - self._last_commanded_us) < 5:
            self.state["current_tilt"] = us
            return False
        mapped_value = (us - 1500) / 1000.0
        self.servo.value = mapped_value
        self._last_commanded_us = us
        self.state["current_tilt"] = us
        self.state["tilt_command_us"] = us
        self.state["tilt_pwm_active"] = True
        return True

    def sweep_to(self, target_us, step=SWEEP_STEP, delay=SWEEP_DELAY):
        current = self.state.get("current_tilt", TILT_CENTER)

        if current < target_us:
            rng = range(int(current), int(target_us) + 1, abs(int(step)))
        else:
            rng = range(int(current), int(target_us) - 1, -abs(int(step)))

        for us in rng:
            self.set_us(us)
            time.sleep(delay)
            
        self.set_us(target_us)
        time.sleep(0.1)  # Allow physical motor to catch up
        # Only detach if we're not mid-tracking — detach causes a visible twitch
        if not self.state.get("tracking_active", False):
            self.stop()

    def center(self):
        if self.state.get("is_sitting", False):
            self.sweep_to(TILT_CENTER_SITTING)
        else:
            self.sweep_to(TILT_CENTER)

    def stop(self):
        self.servo.detach()
        # A detached servo must receive PWM again even at the same angle.
        self._last_commanded_us = None
        self.state["tilt_pwm_active"] = False
        self.state["tilt_active"] = False


class HeadBehavior:
    """Manages head scanning motions (looking around)."""

    def __init__(self, kondo, ms, rotate_event, state_ref):
        self.kondo = kondo
        self.ms = ms
        self.event = rotate_event
        self.state = state_ref
        self.speed = PAN_SPEED_NORMAL
        self.pause = LOOK_PAUSE

    def move_pan(self, angle, speed=None):
        if speed is None:
            speed = self.speed
        self.state["current_pan"] = angle
        self.kondo.set_angle(SERVO_ID_HEAD_PAN, angle, speed)

    async def _wait(self, duration):
        end = time.time() + duration
        while time.time() < end:
            if not self.event.is_set():
                return False
            await asyncio.sleep(0.1)
        return True

    def get_tilt_up(self):
        return TILT_UP_SITTING if self.state["is_sitting"] else TILT_UP

    def get_tilt_center(self):
        return TILT_CENTER_SITTING if self.state["is_sitting"] else TILT_CENTER

    async def look_left_up(self):
        if not self.event.is_set():
            return False
        self.move_pan(PAN_LIMIT_LEFT)
        self.ms.sweep_to(self.get_tilt_up())
        return await self._wait(self.pause)

    async def look_left_down(self):
        if not self.event.is_set():
            return False
        self.move_pan(PAN_LIMIT_LEFT)
        self.ms.sweep_to(TILT_DOWN)
        return await self._wait(self.pause)

    async def look_right_up(self):
        if not self.event.is_set():
            return False
        self.move_pan(PAN_LIMIT_RIGHT)
        self.ms.sweep_to(self.get_tilt_up())
        return await self._wait(self.pause)

    async def look_right_down(self):
        if not self.event.is_set():
            return False
        self.move_pan(PAN_LIMIT_RIGHT)
        self.ms.sweep_to(TILT_DOWN)
        return await self._wait(self.pause)

    async def center(self):
        if not self.event.is_set():
            return False
        self.ms.sweep_to(self.get_tilt_center())
        self.move_pan(0)
        return await self._wait(0.5)

    async def check_environment(self):
        if self.state["is_sitting"]:
            if not await self.look_left_up(): return False
            if not await self.center(): return False
            if not await self.look_right_up(): return False
            if not await self.center(): return False
            return True
        else:
            if not await self.look_left_up(): return False
            if not await self.look_left_down(): return False
            if not await self.center(): return False
            if not await self.look_right_up(): return False
            if not await self.look_right_down(): return False
            if not await self.center(): return False
            return True


# --- Tracking Logic ---
def reset_pan_feedback(state):
    state.pop("pan_pending", None)
    state.pop("pan_blocked_x", None)
    state.pop("pan_limit", None)
    state.pop("pan_check_warn_time", None)


def pan_limit_for_target(state, cx):
    """Return the commanded travel limit only if the target requires more travel."""
    error = 0.5 - cx
    if abs(error) <= state.get("tracking_pan_deadzone", TRACKING_DEADZONE):
        return None
    correction = error * state.get("tracking_direction", TRACKING_DIRECTION)
    pan = state.get("current_pan", PAN_CENTER)
    if correction < 0 and pan <= PAN_LIMIT_RIGHT + 0.1:
        return PAN_LIMIT_RIGHT
    if correction > 0 and pan >= PAN_LIMIT_LEFT - 0.1:
        return PAN_LIMIT_LEFT
    return None


def update_pan_readback(kondo, state):
    """Optional, rate-limited RCB-4 position diagnostic; never drives the servo."""
    now = time.monotonic()
    if now - state.get("last_pan_readback", -float("inf")) < 2.0:
        return
    state["last_pan_readback"] = now
    try:
        raw = kondo.get_servo_pos(SERVO_ID_HEAD_PAN)
    except Exception as exc:
        state["pan_readback"] = None
        print(f"[PAN READBACK] Unavailable: {exc}", flush=True)
        return
    # Match the conversion in src/kondo.cpp and include/kondo.h. The RCB-4
    # RAM position is diagnostic, not independently verified shaft feedback.
    if isinstance(raw, (int, float)) and 3585 <= raw <= 11415:
        state["pan_readback"] = (raw - 7500) / 29.0
        print(f"[PAN READBACK] Command: {state['current_pan']:+.1f} deg | RCB-4 position: {state['pan_readback']:+.1f} deg (raw {raw})", flush=True)
    else:
        state["pan_readback"] = None
        print(f"[PAN READBACK] Invalid or unavailable position: {raw}", flush=True)


def pan_feedback_ready(state, cx, now):
    """Pace servo commands without mistaking a moving person for a servo failure."""
    if not state.get("pan_feedback_enabled", False):
        return True

    # A moving target may temporarily increase the error even when the head
    # moves correctly. Never latch a permanent hold on visual error alone.
    state.pop("pan_blocked_x", None)

    pending = state.get("pan_pending")
    if pending is None:
        return True

    previous_x, sent_at = pending
    elapsed = now - sent_at
    if elapsed < 0.12:
        return False

    improvement = abs(0.5 - previous_x) - abs(0.5 - cx)
    if improvement >= 0.012:
        state.pop("pan_pending", None)
        return True

    # Briefly wait for the physical head and camera, then use the latest
    # target position. Corrections remain bounded by step size and travel.
    if elapsed < 0.24:
        return False

    state.pop("pan_pending", None)
    if improvement < -0.012 and now - state.get("pan_check_warn_time", -float("inf")) >= 3.0:
        state["pan_check_warn_time"] = now
        print(f"[PAN CHECK] Target moved away from center ({previous_x:.2f} -> {cx:.2f}); continuing bounded corrections. Check direction if the target is stationary.")
    return True


def track_face(kondo, ms, face, frame_width, frame_height, state):
    if state.get("skip_frames", 0) > 0:
        state["skip_frames"] -= 1
        return False

    state["last_face_seen"] = time.time()
    
    now = time.monotonic()
    if now - state.get("last_track_time", 0) < state.get("tracking_interval", 0.03):
        return False  
    state["last_track_time"] = now

    if hasattr(face, "bbox") and face.bbox:
        vertical_anchor = state.get("tracking_vertical_anchor", 0.5)
        # Check if bbox is the new OpenCV tuple (x, y, w, h) or legacy object
        if isinstance(face.bbox, tuple):
            x, y, w, h = face.bbox
            abs_cx = x + (w / 2.0)
            abs_cy = y + h * vertical_anchor
        else:
            box = face.bbox
            abs_cx = box.xmin + (box.xmax - box.xmin) / 2
            abs_cy = box.ymin + (box.ymax - box.ymin) * vertical_anchor
    else:
        return False

    cx = abs_cx / frame_width
    cy = abs_cy / frame_height

    error_x = 0.5 - cx
    error_y = 0.5 - cy

    # RESTORED: The direction multiplier is critical to stop reverse-drifting
    pan_change = (error_x * state.get("tracking_gain_pan", TRACKING_GAIN_PAN)) * state.get("tracking_direction", TRACKING_DIRECTION)
    tilt_change = -error_y * state.get("tracking_gain_tilt", TRACKING_GAIN_TILT / 2) * state.get("tracking_tilt_direction", 1.0)
    max_tilt_step = state.get("tracking_max_tilt_step", MAX_TILT_STEP)
    tilt_change = max(-max_tilt_step, min(max_tilt_step, tilt_change))

    # Smooth clamping
    max_pan_step = state.get("tracking_max_pan_step", MAX_PAN_STEP)
    pan_change = max(-max_pan_step, min(max_pan_step, pan_change))

    moved = False

    # Pan Update
    pan_deadzone = state.get("tracking_pan_deadzone", TRACKING_DEADZONE)
    if abs(error_x) <= pan_deadzone:
        if state.get("pan_pending") is not None:
            print(f"[PAN CHECK] Target centered (NormX: {cx:.2f}). Holding position.")
        reset_pan_feedback(state)
    elif pan_feedback_ready(state, cx, now):
        current_pan = state["current_pan"]
        new_pan = current_pan + pan_change
        new_pan = max(PAN_LIMIT_RIGHT, min(PAN_LIMIT_LEFT, new_pan))

        # A saturated pan angle does not need another identical USB command.
        if abs(new_pan - current_pan) >= 0.1:
            if DEBUG_TRACKING:
                print(f"[TRACK] NormX: {cx:.2f} | NormY: {cy:.2f} | Err: {error_x:.2f} | Pan: {current_pan:.1f} -> {new_pan:.1f}")

            result = kondo.set_angle(
                SERVO_ID_HEAD_PAN, new_pan,
                state.get("tracking_pan_speed", PAN_SPEED_FAST),
            )
            if result is not None and result < 0:
                print(f"[TRACK] Pan command failed: {result}")
            else:
                state["current_pan"] = new_pan
                if state.get("pan_feedback_enabled", False):
                    state["pan_pending"] = (cx, now)
                moved = True

    limit = pan_limit_for_target(state, cx)
    if limit is not None:
        if state.get("pan_limit") != limit:
            print(f"[PAN LIMIT] Command {limit:+.1f} deg, target X={cx:.2f}. Check head direction or remaining travel.", flush=True)
        state["pan_limit"] = limit
    else:
        state.pop("pan_limit", None)

    # Tilt Update & Anti-Jitter. The calibrated pulse limits stay unchanged.
    tilt_deadzone = state.get("tracking_tilt_deadzone", TRACKING_DEADZONE)
    current_tilt = state["current_tilt"]
    if abs(error_y) > tilt_deadzone:
        tilt_up = TILT_UP_SITTING if state.get("is_sitting", False) else TILT_UP
        new_tilt = max(tilt_up, min(TILT_DOWN, current_tilt + tilt_change))
        if abs(new_tilt - current_tilt) >= 0.5 or not state.get("tilt_pwm_active", False):
            applied = ms.set_us(new_tilt)
            state["tilt_active"] = True
            if applied is not False:
                if DEBUG_TRACKING:
                    print(f"[TILT] NormY: {cy:.2f} | Err: {error_y:+.2f} | Pulse: {current_tilt:.0f} -> {new_tilt:.0f} us")
                moved = True
        limit = tilt_up if tilt_change < 0 and new_tilt <= tilt_up else TILT_DOWN if tilt_change > 0 and new_tilt >= TILT_DOWN else None
        if limit is not None:
            if state.get("tilt_limit") != limit:
                print(f"[TILT LIMIT] Pulse {limit} us, target Y={cy:.2f}", flush=True)
            state["tilt_limit"] = limit
        else:
            state.pop("tilt_limit", None)
    else:
        state.pop("tilt_limit", None)
        # Keep a constant PWM pulse while locked rather than releasing the
        # head under gravity. No repeated position writes inside the deadzone.
        if state.get("tracking_hold_tilt", False):
            if not state.get("tilt_pwm_active", False):
                ms.set_us(current_tilt)
            state["tilt_active"] = True
        elif state.get("tilt_active", False):
            ms.stop()
            state["tilt_active"] = False

    return moved
