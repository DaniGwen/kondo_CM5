# vision.py
import os
import sys
import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter, load_delegate


class ObjectDetection:
    """Mimics the AIY Maker Kit 'Object' structure."""
    def __init__(self, bbox, label_id, score):
        # Expose both .bbox and .bounding_box for compatibility
        self.bbox = bbox  # (x, y, w, h)
        self.bounding_box = bbox
        self.id = label_id
        self.label = label_id
        self.score = score


def draw_objects(frame, objects, labels=None):
    """Draws bounding boxes and class labels directly onto the OpenCV frame."""
    if frame is None:
        return

    # Only try to draw boxes if objects actually exist
    if objects:
        for obj in objects:
            bbox = getattr(obj, "bbox", getattr(obj, "bounding_box", None))
            if not bbox:
                continue

            x, y, w, h = bbox
            label_id = getattr(obj, "id", None)
            score = getattr(obj, "score", 0.0)

            label_name = labels.get(label_id, str(label_id)) if labels else str(label_id)
            display_text = f"{label_name}: {score:.2f}"

            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Draw label background and text
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            thickness = 1
            (tw, th), baseline = cv2.getTextSize(display_text, font, font_scale, thickness)
            
            cv2.rectangle(
                frame, 
                (x, max(0, y - th - baseline - 4)), 
                (x + tw, max(0, y)), 
                (0, 255, 0), 
                -1
            )
            cv2.putText(
                frame, 
                display_text, 
                (x, max(0, y - 4)), 
                font, 
                font_scale, 
                (0, 0, 0), 
                thickness, 
                cv2.LINE_AA
            )


def render_tracking_preview(frame, candidates, target, target_name, state, motion_busy=False, deadzone=0.08):
    """Draw tracking diagnostics on a copy, never on a frame used for inference."""
    view = frame.copy()
    height, width = view.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    green = (70, 235, 90)
    amber = (0, 190, 255)
    white = (245, 245, 245)
    gray = (170, 170, 170)
    tilt_deadzone = state.get("tracking_tilt_deadzone", 0.08)

    # Image center and both tracking deadzones.
    cv2.line(view, (width // 2, 0), (width // 2, height - 1), white, 1, cv2.LINE_AA)
    for boundary in (0.5 - deadzone, 0.5 + deadzone):
        x = int(width * boundary)
        cv2.line(view, (x, 0), (x, height - 1), gray, 1, cv2.LINE_AA)
    cv2.line(view, (0, height // 2), (width - 1, height // 2), white, 1, cv2.LINE_AA)
    for boundary in (0.5 - tilt_deadzone, 0.5 + tilt_deadzone):
        y = int(height * boundary)
        cv2.line(view, (0, y), (width - 1, y), gray, 1, cv2.LINE_AA)

    def box(obj, color, locked=False):
        x, y, w, h = map(int, obj.bbox)
        cv2.rectangle(view, (x, y), (x + w, y + h), color, 3 if locked else 1)
        text = f"{'LOCK ' if locked else ''}{target_name} {obj.score:.0%}"
        (tw, th), _ = cv2.getTextSize(text, font, 0.5, 1)
        y_text = min(height - 4, max(65 + th, y - 5))
        x_text = max(0, min(x, width - tw - 6))
        cv2.rectangle(view, (x_text, y_text - th - 4), (x_text + tw + 6, y_text + 4), (18, 18, 18), -1)
        cv2.putText(view, text, (x_text + 3, y_text), font, 0.5, color, 1, cv2.LINE_AA)

    for candidate in candidates:
        if candidate is not target:
            box(candidate, amber)

    cx = cy = None
    if target is not None:
        box(target, green, locked=True)
        x, y, w, h = target.bbox
        cx = (x + w / 2) / width
        aim_y = y + h * state.get("tracking_vertical_anchor", 0.5)
        cy = aim_y / height
        aim = (int(x + w / 2), int(aim_y))
        cv2.drawMarker(view, aim, green, cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)
        status, status_color = "TRACKING", green
    elif state.get("tracking_active", False):
        status, status_color = "TARGET TEMPORARILY LOST", amber
    elif candidates:
        status, status_color = "ACQUIRING", amber
    else:
        status, status_color = "SEARCHING" if state.get("search_stage", 0) else "NO TARGET", gray

    if motion_busy:
        pan_status, pan_color = "BODY MOTION BUSY", amber
    elif cx is not None and abs(cx - 0.5) <= deadzone:
        pan_status, pan_color = "PAN CENTERED", green
    elif cx is not None and state.get("pan_limit") is not None:
        limit = state["pan_limit"]
        pan_status, pan_color = f"PAN LIMIT ({limit:+.0f} deg command)", amber
    elif state.get("pan_pending") is not None:
        pan_status, pan_color = "PAN FOLLOWING", green
    else:
        pan_status, pan_color = "PAN READY", gray

    if motion_busy or cy is None:
        tilt_status, tilt_color = "TILT WAIT", gray
    elif abs(cy - 0.5) <= tilt_deadzone:
        tilt_status, tilt_color = "TILT CENTERED", green
    elif state.get("tilt_limit") is not None:
        tilt_status, tilt_color = f"TILT LIMIT ({state['tilt_limit']} us)", amber
    else:
        tilt_status, tilt_color = "TILT FOLLOWING", green

    # Compact readable status strip above the live image.
    cv2.rectangle(view, (0, 0), (width, 60), (18, 18, 18), -1)
    cv2.putText(view, status, (8, 20), font, 0.55, status_color, 1, cv2.LINE_AA)
    cv2.putText(view, pan_status, (8, 41), font, 0.48, pan_color, 1, cv2.LINE_AA)
    cv2.putText(view, tilt_status, (width // 2, 41), font, 0.48, tilt_color, 1, cv2.LINE_AA)
    x_text = f"X: {cx:.2f}" if cx is not None else "X: --"
    y_text = f"Y: {cy:.2f}" if cy is not None else "Y: --"
    readout = f"{x_text}  {y_text}  |  Pan: {state.get('current_pan', 0):+.1f} deg  |  Dir: {state.get('tracking_direction', 1):+.0f}"
    if state.get("pan_readback_enabled", False):
        reported = state.get("pan_readback")
        readout += f"  |  RCB: {reported:+.1f}" if reported is not None else "  |  RCB: --"
    tilt_pulse = state.get("tilt_command_us", state.get("current_tilt", 0))
    pwm = "ON" if state.get("tilt_pwm_active", False) else "OFF"
    tilt_readout = f"Tilt: {tilt_pulse:.0f} us  |  PWM: {pwm}  |  Dir: {state.get('tracking_tilt_direction', 1):+.0f}"
    cv2.rectangle(view, (0, height - 42), (width, height), (18, 18, 18), -1)
    cv2.putText(view, readout, (8, height - 24), font, 0.44, white, 1, cv2.LINE_AA)
    cv2.putText(view, tilt_readout, (8, height - 8), font, 0.44, white, 1, cv2.LINE_AA)
    cv2.putText(view, "Q / Esc: stop", (max(8, width - 125), height - 8), font, 0.42, gray, 1, cv2.LINE_AA)
    return view


class TrackingPreview:
    """Optional desktop preview. All GUI calls remain on the main thread."""

    TITLE = "Kondo - Live Tracking"

    def __init__(self):
        if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            raise RuntimeError("Preview requires a desktop display. Run from a terminal in your CM5 desktop/VNC session.")
        try:
            cv2.namedWindow(self.TITLE, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.TITLE, 480, 360)
        except cv2.error as exc:
            self.close()
            raise RuntimeError(f"OpenCV could not open the preview window: {exc}") from exc

    def show(self, frame, candidates, target, target_name, state, motion_busy=False, deadzone=0.08):
        try:
            view = render_tracking_preview(frame, candidates, target, target_name, state, motion_busy, deadzone)
            cv2.imshow(self.TITLE, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                return False
            try:
                # Some Wayland backends do not support window visibility.
                visibility = cv2.getWindowProperty(self.TITLE, cv2.WND_PROP_VISIBLE)
                if 0 <= visibility < 1:
                    return False
            except cv2.error:
                pass
            return True
        except cv2.error as exc:
            print(f"[PREVIEW] Display failed: {exc}", flush=True)
            return False

    def close(self):
        try:
            cv2.destroyWindow(self.TITLE)
        except cv2.error:
            pass


class VisionBridge:
    def __init__(self, model_path):
        # Load LiteRT engine with Edge TPU delegate
        self.interpreter = Interpreter(
            model_path=model_path,
            experimental_delegates=[load_delegate("libedgetpu.so.1")]
        )
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()[0]
        self.output_details = self.interpreter.get_output_details()
        
        # Determine expected model input dimensions
        self.input_height = self.input_details["shape"][1]
        self.input_width = self.input_details["shape"][2]

    def get_frames(self, size=(640, 480), camera_index=0):
        """Capture one frame at a time through the libcamera V4L2 wrapper."""
        # Force V4L2 backend to prevent GStreamer memory crashes
        print(f"[CAMERA] Opening V4L2 camera {camera_index}...", flush=True)
        cap = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)
        try:
            if not cap.isOpened():
                print("[CAMERA] Failed to open camera.", flush=True)
                return

            if isinstance(size, (tuple, list)) and len(size) == 2:
                width, height = size
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))

            # Let libcamera negotiate its own buffer count and frame rate.
            # Forcing a single buffer and issuing repeated grabs can stall
            # capture with some V4L2 compatibility-layer configurations.
            print("[CAMERA] Waiting for first frame (single read, default buffers)...", flush=True)
            first = True
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret or frame is None:
                    print("[CAMERA] Frame read failed.", flush=True)
                    break
                # OpenCV delivers BGR. Keep that format here; the model input
                # conversion below is the only BGR -> RGB conversion.
                if first:
                    print(f"[CAMERA] First frame: {frame.shape}", flush=True)
                    first = False
                yield frame
        finally:
            cap.release()

    def get_objects(self, frame, threshold=0.2):
        """Runs TPU inference and translates output tensors to object list."""
        if frame is None:
            return []

        frame_h, frame_w = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Match the Coral detector's aspect-preserving input preparation.
        # Pad the unused area rather than stretching a 4:3 image to a square.
        scale = min(self.input_width / frame_w, self.input_height / frame_h)
        resized_w = max(1, min(self.input_width, int(frame_w * scale)))
        resized_h = max(1, min(self.input_height, int(frame_h * scale)))
        resized_frame = cv2.resize(rgb_frame, (resized_w, resized_h))
        padded = np.zeros((self.input_height, self.input_width, 3), dtype=np.uint8)
        padded[:resized_h, :resized_w] = resized_frame
        input_data = np.expand_dims(padded, axis=0)

        # Accommodate models expecting INT8/UINT8 vs FLOAT32
        if self.input_details["dtype"] == np.uint8:
            input_tensor = input_data.astype(np.uint8)
        else:
            input_tensor = input_data.astype(np.float32)

        self.interpreter.set_tensor(self.input_details["index"], input_tensor)
        self.interpreter.invoke()

        boxes = self.interpreter.get_tensor(self.output_details[0]["index"])[0]
        classes = self.interpreter.get_tensor(self.output_details[1]["index"])[0]
        scores = self.interpreter.get_tensor(self.output_details[2]["index"])[0]
        count = int(self.interpreter.get_tensor(self.output_details[3]["index"])[0])

        objects = []
        scale_x = resized_w / frame_w
        scale_y = resized_h / frame_h

        for i in range(min(count, len(boxes), len(classes), len(scores))):
            score = float(scores[i])
            if score >= threshold:
                ymin, xmin, ymax, xmax = boxes[i]

                # Map the model's normalized coordinates back through the
                # resize, excluding any boxes entirely in the padded area.
                x1 = int(np.clip(xmin * self.input_width / scale_x, 0, frame_w))
                y1 = int(np.clip(ymin * self.input_height / scale_y, 0, frame_h))
                x2 = int(np.clip(xmax * self.input_width / scale_x, 0, frame_w))
                y2 = int(np.clip(ymax * self.input_height / scale_y, 0, frame_h))
                if x2 <= x1 or y2 <= y1:
                    continue

                objects.append(ObjectDetection(
                    bbox=(x1, y1, x2 - x1, y2 - y1),
                    label_id=int(classes[i]),
                    score=score
                ))

        return objects
