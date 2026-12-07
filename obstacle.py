from flask import Flask, Response
import cv2
import numpy as np
import serial
import time
import os
from threading import Thread, Lock, Event
from ultralytics import YOLO

app = Flask(__name__)

PORT = "/dev/ttyUSB0"
BAUD = 115200
ser = None

try:
    ser = serial.Serial(PORT, BAUD, timeout=1)
    time.sleep(2)
    print(f"[+] Serial connection established on {PORT}")
except Exception as e:
    print(f"[-] Serial connection failed: {e}")
    ser = None

last_sent_decision = ""
last_sent_time = 0.0
RESEND_INTERVAL = 0.0

FORWARD_SPEED = 50
TURN_SPEED = 50
LINE_MAX_SAT = 90
LINE_MAX_VAL = 80
MIN_LINE_PIXELS = 300

STEER_DEADBAND = 0.12
STEER_PERIOD = 0.30
STEER_GAIN = 1.6
STEER_MIN_DUTY = 0.15
CX_SMOOTH = 0.6
smooth_cx = None

SEARCH_SPEED = 50
SEARCH_FORWARD_SPEED = 50
SEARCH_STEP_TIME = 0.4
SEARCH_WIDEN_BY = 0.4
SEARCH_MAX_STEP_TIME = 1.0
SEARCH_FORWARD_TIME = 0.5
SEARCH_DELAY = 0.3

search_cycle = 0
search_phase = 0
search_start_time = None
lost_since = None
search_first = "RIGHT"

FINISH_ENABLED = False
FINISH_COVERAGE = 0.65
FINISH_FRAMES = 8
finish_count = 0

running = Event()
shutting_down = Event()
latest_jpeg = None
confirm_color = None
confirm_count = 0
confirm_stamp = 0.0
infer_ms = 0

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best.onnx")
IMG_SIZE = 320
CONF = 0.5
CLASS_COLORS = {}

PILLAR_TRIGGER_AREA = 25000
PILLAR_X_MIN = 0.10
PILLAR_X_MAX = 0.90
DETECTION_MAX_AGE = 0.6

AVOID_TURN_SPEED = 50
AVOID_FORWARD_SPEED = 50
AVOID_TURN_MIN = 0.5
AVOID_TURN_MAX = 1.5
AVOID_CLEAR_EDGE = 0.15
PILLAR_LOST_CONFIRM = 0.3
AVOID_SIDE_TIME = 1.0
AVOID_PASS_TIME = 1.5
RETURN_TURN_TIME = 0.3
RETURN_FWD_TIME = 0.4
AVOID_RETURN_MAX = 6.0
AVOID_COOLDOWN = 0.5
CONFIRM_DETECTIONS = 2
RETURN_MAX_TURNS = 3
LINE_NEAR = 0.35
ALIGN_MIN = 0.2
ALIGN_MAX = 1.5

avoid_state = None
avoid_color = None
avoid_phase_start = 0.0
avoid_turn_time = 0.0
avoid_lost_since = None
avoid_cooldown_until = 0.0

def reset_search():
    global search_cycle, search_phase, search_start_time, lost_since
    search_cycle = 0
    search_phase = 0
    search_start_time = None
    lost_since = None


def get_search_decision():
    """Sweep first side, other side, back to center, creep forward, repeat wider."""
    global search_cycle, search_phase, search_start_time, lost_since

    now = time.time()

    if lost_since is None:
        lost_since = now
    if now - lost_since < SEARCH_DELAY:
        return "NO LINE"

    if search_start_time is None:
        search_start_time = now

    T = min(SEARCH_STEP_TIME + search_cycle * SEARCH_WIDEN_BY,
            SEARCH_MAX_STEP_TIME)
    durations = [T, 2 * T, T, SEARCH_FORWARD_TIME]

    if now - search_start_time >= durations[search_phase]:
        search_phase += 1
        search_start_time = now
        if search_phase > 3:
            search_phase = 0
            search_cycle += 1

    second = "LEFT" if search_first == "RIGHT" else "RIGHT"
    return [f"SEARCH {search_first}", f"SEARCH {second}",
            f"SEARCH {search_first}", "SEARCH FORWARD"][search_phase]


def turn_away():
    """RED -> turn right (pass on its right). GREEN -> turn left (pass on its left)."""
    return "AVOID RIGHT" if avoid_color == "RED" else "AVOID LEFT"


def turn_back():
    """Turn back toward the line (opposite of turn_away)."""
    return "AVOID LEFT" if avoid_color == "RED" else "AVOID RIGHT"


def set_avoid_phase(state):
    global avoid_state, avoid_phase_start
    avoid_state = state
    avoid_phase_start = time.time()


def start_avoidance(pillar):
    global avoid_color, avoid_turn_time, avoid_lost_since
    avoid_color = pillar["color"]
    avoid_turn_time = 0.0
    avoid_lost_since = None
    reset_search()
    set_avoid_phase("TURN")
    print(f"[AVOID] {avoid_color} pillar (area {int(pillar['area'])}) -> start")


def finish_avoidance():
    global avoid_state, avoid_cooldown_until, search_first
    search_first = "LEFT" if avoid_color == "RED" else "RIGHT"
    avoid_state = None
    avoid_cooldown_until = time.time() + AVOID_COOLDOWN
    reset_search()
    print("[AVOID] done -> back to line following")


def should_avoid(pillar, w):
    if time.time() < avoid_cooldown_until:
        return False
    if pillar["area"] < PILLAR_TRIGGER_AREA:
        return False
    return PILLAR_X_MIN * w <= pillar["cx"] <= PILLAR_X_MAX * w


def confirmed_pillar(pillars, stamp, w):
    """Closest pillar in the way, seen CONFIRM_DETECTIONS times in a row, else None."""
    global confirm_color, confirm_count, confirm_stamp
    near = [p for p in pillars if should_avoid(p, w)]
    if not near:
        confirm_color, confirm_count = None, 0
        return None
    best = max(near, key=lambda d: d["area"])
    if stamp != confirm_stamp:            # count each YOLO result only once
        confirm_count = confirm_count + 1 if best["color"] == confirm_color else 1
        confirm_color, confirm_stamp = best["color"], stamp
    if confirm_count < CONFIRM_DETECTIONS or best["color"] != confirm_color:
        return None
    confirm_color, confirm_count = None, 0
    return best


def target_pillar(pillars):
    """Biggest pillar of the color we are currently avoiding."""
    same = [p for p in pillars if p["color"] == avoid_color]
    return max(same, key=lambda d: d["area"]) if same else None


def avoidance_step(pillars, line, w, roi_h):
    """
    TURN   : turn away until the pillar's inner edge is out of the way
    SIDE   : drive forward at that angle to gain sideways distance
    UNTURN : turn back by the same time to face the original direction
    PASS   : drive straight alongside the pillar
    RETURN : pulse toward the line and drive forward until the line is close
    ALIGN  : turn to face along the track again
    Returns a decision, or None when finished.
    """
    global avoid_turn_time, avoid_lost_since

    now = time.time()
    elapsed = now - avoid_phase_start

    if avoid_state == "TURN":
        p = target_pillar(pillars)
        beside = False
        if p is not None:
            avoid_lost_since = None
            x, y, bw, bh = p["box"]
            if avoid_color == "RED" and (x + bw) < AVOID_CLEAR_EDGE * w:
                beside = True
            if avoid_color == "GREEN" and x > (1 - AVOID_CLEAR_EDGE) * w:
                beside = True
        else:
            if avoid_lost_since is None:
                avoid_lost_since = now
            elif now - avoid_lost_since >= PILLAR_LOST_CONFIRM:
                beside = True
        if (beside and elapsed >= AVOID_TURN_MIN) or elapsed >= AVOID_TURN_MAX:
            avoid_turn_time = elapsed
            set_avoid_phase("SIDE")
            return "AVOID FORWARD"
        return turn_away()

    if avoid_state == "SIDE":
        if elapsed >= AVOID_SIDE_TIME:
            set_avoid_phase("UNTURN")
            return turn_back()
        return "AVOID FORWARD"

    if avoid_state == "UNTURN":
        if elapsed >= avoid_turn_time:
            set_avoid_phase("PASS")
            return "AVOID FORWARD"
        return turn_back()

    if avoid_state == "PASS":
        if elapsed >= AVOID_PASS_TIME:
            set_avoid_phase("RETURN")
            return turn_back()
        return "AVOID FORWARD"

    if avoid_state == "RETURN":
        if line is not None and line[1] >= LINE_NEAR * roi_h:
            set_avoid_phase("ALIGN")
            return turn_away()
        if elapsed >= AVOID_RETURN_MAX:
            finish_avoidance()
            return None
        period = RETURN_TURN_TIME + RETURN_FWD_TIME
        pulsing = elapsed // period < RETURN_MAX_TURNS and elapsed % period < RETURN_TURN_TIME
        return turn_back() if pulsing else "AVOID FORWARD"

    if avoid_state == "ALIGN":
        centred = line is not None and w // 3 <= line[0] <= (2 * w) // 3
        if (elapsed >= ALIGN_MIN and centred) or elapsed >= ALIGN_MAX:
            finish_avoidance()
            return None
        return turn_away()

    return None


def send_command(decision):
    global last_sent_decision, last_sent_time
    if decision == "FORWARD":
        cmd = f"FORWARD,{FORWARD_SPEED}\n".encode()
    elif decision == "LEFT":
        cmd = f"LEFT,{TURN_SPEED}\n".encode()
    elif decision == "RIGHT":
        cmd = f"RIGHT,{TURN_SPEED}\n".encode()
    elif decision == "SEARCH RIGHT":
        cmd = f"RIGHT,{SEARCH_SPEED}\n".encode()
    elif decision == "SEARCH LEFT":
        cmd = f"LEFT,{SEARCH_SPEED}\n".encode()
    elif decision == "SEARCH FORWARD":
        cmd = f"FORWARD,{SEARCH_FORWARD_SPEED}\n".encode()
    elif decision == "AVOID RIGHT":
        cmd = f"RIGHT,{AVOID_TURN_SPEED}\n".encode()
    elif decision == "AVOID LEFT":
        cmd = f"LEFT,{AVOID_TURN_SPEED}\n".encode()
    elif decision == "AVOID FORWARD":
        cmd = f"FORWARD,{AVOID_FORWARD_SPEED}\n".encode()
    else:
        cmd = b"STOP,0\n"

    now = time.time()
    changed = decision != last_sent_decision
    refresh = RESEND_INTERVAL > 0 and now - last_sent_time >= RESEND_INTERVAL
    if changed or refresh:
        try:
            if ser and ser.is_open:
                ser.write(cmd)
                ser.flush()
                if changed:
                    print(f"[SERIAL] Sent: {cmd.decode().strip()}")
        except Exception as e:
            print(f"[-] Serial write failed: {e}")
        last_sent_decision = decision
        last_sent_time = now


class Camera:
    """Reads the camera in its own thread so we always get the NEWEST frame."""
    def __init__(self, index=0, width=640, height=480):
        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.ok, self.frame = self.cap.read()
        self.stamp = time.time()
        self.lock = Lock()
        self.running = True
        self.t = Thread(target=self.update, daemon=True)
        self.t.start()

    def update(self):
        while self.running:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.ok, self.frame = ok, f
                    self.stamp = time.time()
            else:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            return self.ok, None if self.frame is None else self.frame.copy()

    def age(self):
        return time.time() - self.stamp

    def release(self):
        self.running = False
        time.sleep(0.05)
        self.cap.release()


cam = Camera(0)

model = YOLO(MODEL_PATH, task="detect")
print(f"[+] YOLO classes: {model.names}")


def class_to_color(cls_id):
    """Return "RED", "GREEN" or None for a YOLO class id."""
    if CLASS_COLORS:
        return CLASS_COLORS.get(cls_id)
    name = str(model.names[cls_id]).lower()
    if "red" in name:
        return "RED"
    if "green" in name:
        return "GREEN"
    return None


if not CLASS_COLORS and not any(class_to_color(i) for i in model.names):
    print("[-] WARNING: no class name contains 'red' or 'green'. "
          "Fill in CLASS_COLORS at the top of the file.")

det_lock = Lock()
latest_dets = []
latest_det_time = 0.0
detector_running = True


def detector_loop():
    global latest_dets, latest_det_time, infer_ms
    while detector_running:
        ok, frame = cam.read()
        if not ok or frame is None:
            time.sleep(0.02)
            continue
        started = time.time()
        r = model.predict(frame, imgsz=IMG_SIZE, conf=CONF, verbose=False)[0]
        infer_ms = int((time.time() - started) * 1000)
        dets = []
        for b in r.boxes:
            color = class_to_color(int(b.cls[0]))
            if color is None:
                continue
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
            bw, bh = x2 - x1, y2 - y1
            dets.append({"color": color,
                         "cx": int((x1 + x2) / 2), "cy": int((y1 + y2) / 2),
                         "area": bw * bh,
                         "box": (int(x1), int(y1), int(bw), int(bh)),
                         "conf": float(b.conf[0])})
        with det_lock:
            latest_dets = dets
            latest_det_time = time.time()


def get_pillars():
    """Return (list of pillars, detection time). Old results are dropped."""
    with det_lock:
        dets, t = list(latest_dets), latest_det_time
    if time.time() - t > DETECTION_MAX_AGE:
        return [], t
    return dets, t

def get_mask(roi):
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (0, 0, 0), (180, LINE_MAX_SAT, LINE_MAX_VAL))


def find_line(roi, pillars, top):
    """(cx, cy) of the LARGEST dark area in the ROI, or None."""
    mask = get_mask(roi)
    for p in pillars:
        x, y, bw, bh = p["box"]
        mask[max(y - top, 0):max(y + bh - top, 0), max(x, 0):max(x + bw, 0)] = 0
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    if not contours:
        return None
    M = cv2.moments(max(contours, key=cv2.contourArea))
    if M["m00"] <= MIN_LINE_PIXELS:
        return None
    return int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])


def finish_detected(roi):
    """True when a wide black bar covers the bottom of the ROI for several frames."""
    global finish_count
    mask = get_mask(roi)
    band = mask[mask.shape[0] // 2:, :]
    if band.size and np.mean(band > 0) > FINISH_COVERAGE:
        finish_count += 1
    else:
        finish_count = 0
    return finish_count >= FINISH_FRAMES


def steer_decision(cx, w):
    """Pulsed proportional steering using only FORWARD / LEFT / RIGHT commands.
    Small error -> mostly forward with short turn pulses; big error -> continuous turn."""
    global smooth_cx, search_first
    smooth_cx = cx if smooth_cx is None else CX_SMOOTH * smooth_cx + (1 - CX_SMOOTH) * cx
    error = (smooth_cx - w / 2) / (w / 2)
    side = "LEFT" if error < 0 else "RIGHT"
    search_first = side
    if abs(error) < STEER_DEADBAND:
        return "FORWARD"
    duty = min(1.0, abs(error) * STEER_GAIN)
    if duty < STEER_MIN_DUTY:
        return "FORWARD"
    if duty >= 0.95:
        return side
    phase = (time.time() % STEER_PERIOD) / STEER_PERIOD
    return side if phase < duty else "FORWARD"

def process_frame(frame):
    """One control step: look, decide, drive, draw."""
    global search_first
    h, w = frame.shape[:2]
    all_pillars, stamp = get_pillars()

    top = int(0.6 * h)
    roi = frame[top:h, :]
    line = find_line(roi, all_pillars, top)
    if line is None:
        global smooth_cx
        smooth_cx = None

    decision = None
    if not running.is_set():
        decision = "NO LINE"
    else:
        if avoid_state in (None, "RETURN", "ALIGN"):
            pillar = confirmed_pillar(all_pillars, stamp, w)
            if pillar is not None:
                start_avoidance(pillar)

        if avoid_state is not None:
            decision = avoidance_step(all_pillars, line, w, h - top)

        if decision is None:
            if FINISH_ENABLED and avoid_state is None and finish_detected(roi):
                print("[+] Finish line reached -> stopping")
                running.clear()
                decision = "NO LINE"
            elif line is not None:
                reset_search()
                decision = steer_decision(line[0], w)
            elif any(w // 3 <= p["cx"] <= (2 * w) // 3 for p in all_pillars):
                reset_search()
                decision = "FORWARD"
            else:
                decision = get_search_decision()
    send_command(decision)

    if line is not None:
        cv2.circle(roi, line, 8, (0, 0, 255), -1)
    cv2.rectangle(frame, (0, top), (w, h), (0, 255, 0), 2)
    cv2.line(frame, (w // 3, top), (w // 3, h), (0, 0, 255), 2)
    cv2.line(frame, (2 * w // 3, top), (2 * w // 3, h), (255, 0, 0), 2)
    label = decision if running.is_set() else "STOPPED"
    cv2.putText(frame, f"{label}  yolo={infer_ms}ms", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    for p in all_pillars:
        x, y, bw, bh = p["box"]
        col = (0, 0, 255) if p["color"] == "RED" else (0, 200, 0)
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), col, 2)
        cv2.putText(frame, f"{p['color']} {p['conf']:.2f} area={int(p['area'])}",
                    (x, max(15, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    if avoid_state is not None:
        cv2.putText(frame, f"AVOID {avoid_color}: {avoid_state}", (10, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
    return decision


def reset_run():
    global avoid_state, avoid_cooldown_until, confirm_color, confirm_count
    global search_first, finish_count, smooth_cx
    smooth_cx = None
    avoid_state, avoid_cooldown_until = None, 0.0
    confirm_color, confirm_count, search_first = None, 0, "RIGHT"
    finish_count = 0
    reset_search()


def control_loop():
    """Drives the robot on its own thread, with or without a browser open."""
    global latest_jpeg
    last_ok = time.time()
    try:
        while not shutting_down.is_set():
            ok, frame = cam.read()
            if not ok or frame is None or cam.age() > 1.0:
                if time.time() - last_ok > 0.5:
                    send_command("NO LINE")
                time.sleep(0.02)
                continue
            last_ok = time.time()
            try:
                process_frame(frame)
            except Exception as e:
                print(f"[-] Control error: {e}")
                running.clear()
                send_command("NO LINE")
            ok, buffer = cv2.imencode('.jpg', frame)
            if ok:
                latest_jpeg = buffer.tobytes()
            time.sleep(0.03)
    finally:
        running.clear()
        send_command("NO LINE")


PAGE = """<!doctype html><meta name="viewport" content="width=device-width">
<img src="/stream" style="width:100%;max-width:640px"><br>
<button style="font-size:2em" onclick="fetch('/start',{method:'POST'})">START</button>
<button style="font-size:2em" onclick="fetch('/stop',{method:'POST'})">STOP</button>"""


@app.route('/')
def index():
    return PAGE


@app.route('/start', methods=['POST'])
def start():
    if not running.is_set():
        reset_run()
        running.set()
    return "started"


@app.route('/stop', methods=['POST'])
def stop():
    running.clear()
    return "stopped"


def generate_frames():
    while True:
        if latest_jpeg is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + latest_jpeg + b'\r\n')
        time.sleep(0.08)


@app.route('/stream')
def stream():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == "__main__":
    print("[+] Open your browser at http://<YOUR_PI_IP>:5000 and press START")
    Thread(target=detector_loop, daemon=True).start()
    driver = Thread(target=control_loop)
    driver.start()
    try:
        app.run(host='0.0.0.0', port=5000, threaded=True)
    finally:
        shutting_down.set()
        driver.join(timeout=2)
        try:
            if ser and ser.is_open:
                ser.write(b"STOP,0\n")
                ser.close()
        except Exception:
            pass
        detector_running = False
        cam.release()