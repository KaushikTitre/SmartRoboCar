
"""
Smart RoboCar v12

Search -> Detect -> Align -> Drive -> Recheck -> Stop

Automatic target recovery.
Compatible with Arduino Nano v5.
Ultrasonic sensing is not used.
"""

import argparse
import os
import socket
import threading
import time
import urllib.request

import cv2
import numpy as np


# ===================== SETTINGS =====================

ESP32_IP = "10.76.79.79"
UDP_PORT = 4210

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "models", "yolo26s.onnx"
)

INPUT_SIZE = 640

CONF_THRES = 0.40
LOW_CONF = 0.30

# Navigation settings
ALIGN_TOL = 0.12
STOP_FRAC = 0.90
FILL_FRAC = 0.95

# Motor settings
DRIVE_PWM = 220
PIVOT_PWM = 220
SEARCH_PWM = 220

# Target recovery settings
RECOVERY_PWM = 220
RECOVERY_S = 0.50

# Movement timing
SEARCH_S = 0.60
SETTLE_S = 0.50

SEG_SCALE = 1.0
TURN_SCALE = 1.0

# Communication protection
FRAME_STALE_S = 1.5
HEARTBEAT_STALE_S = 1.5
DETECTION_MAX_AGE = 2.5
SEND_PERIOD_S = 0.10

# Movement limits
SEARCH_LIMIT_S = 180.0
MISSION_LIMIT_S = 600.0
DRIVE_LIMIT_S = 60.0

STOP = (0, 0, 0.0)


# ===================== COCO CLASSES =====================

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass",
    "cup", "fork", "knife", "spoon", "bowl", "banana",
    "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table",
    "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock",
    "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush"
]

ALIASES = {
    "phone": "cell phone",
    "mobile": "cell phone",
    "plant": "potted plant",
    "table": "dining table",
    "teddy": "teddy bear",
    "glass": "wine glass",
    "television": "tv",
    "sofa": "couch",
    "ball": "sports ball"
}


# ===================== HELPERS =====================

def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def letterbox_params(w, h, size=INPUT_SIZE):
    scale = min(size / w, size / h)

    nw = int(round(w * scale))
    nh = int(round(h * scale))

    return (
        scale, nw, nh,
        (size - nw) // 2,
        (size - nh) // 2
    )


def unmap_box(x1, y1, x2, y2,
              scale, pad_x, pad_y, w, h):

    def f(v, pad, lim):
        return min(
            max((v - pad) / scale, 0.0),
            lim - 1.0
        )

    return (
        f(x1, pad_x, w),
        f(y1, pad_y, h),
        f(x2, pad_x, w),
        f(y2, pad_y, h)
    )


def parse_output(out):
    arr = np.asarray(out)

    if arr.ndim == 3:
        arr = arr[0]

    if arr.ndim != 2:
        raise ValueError(
            "Unexpected model output shape %s"
            % (arr.shape,)
        )

    if arr.shape[1] != 6 and arr.shape[0] == 6:
        arr = arr.T

    if arr.shape[1] != 6:
        raise ValueError(
            "Unexpected model output shape %s "
            "(expected N x 6)" % (arr.shape,)
        )

    return arr


# ===================== CAMERA STREAM =====================

class FrameReader(threading.Thread):

    def __init__(self, url):
        super().__init__(daemon=True)

        self.url = url
        self.lock = threading.Lock()

        self.frame = None
        self.stamp = 0.0
        self.running = True

    def run(self):

        while self.running:

            try:

                with urllib.request.urlopen(
                    self.url, timeout=4
                ) as stream:

                    buf = bytearray()

                    while self.running:

                        chunk = stream.read1(4096)

                        if not chunk:
                            break

                        buf += chunk

                        while True:

                            a = buf.find(b"\xff\xd8")

                            if a < 0:
                                del buf[:-1]
                                break

                            b = buf.find(
                                b"\xff\xd9", a + 2
                            )

                            if b < 0:
                                del buf[:a]
                                break

                            jpg = bytes(buf[a:b + 2])

                            del buf[:b + 2]

                            img = cv2.imdecode(
                                np.frombuffer(
                                    jpg, np.uint8
                                ),
                                cv2.IMREAD_COLOR
                            )

                            if img is not None:

                                with self.lock:
                                    self.frame = img
                                    self.stamp = time.monotonic()

                        if len(buf) > 2_000_000:
                            buf.clear()

            except Exception as e:

                print(
                    "[camera] stream error: %s "
                    "-- reconnecting" % e
                )

                time.sleep(0.5)

    def latest(self):
        with self.lock:
            return self.frame, self.stamp


# ===================== YOLO DETECTOR =====================

class Detector:

    def __init__(self, path):
        self.net = cv2.dnn.readNetFromONNX(path)

    def detect(self, frame):

        h, w = frame.shape[:2]

        scale, nw, nh, pad_x, pad_y = (
            letterbox_params(w, h)
        )

        canvas = np.full(
            (INPUT_SIZE, INPUT_SIZE, 3),
            114,
            np.uint8
        )

        canvas[
            pad_y:pad_y + nh,
            pad_x:pad_x + nw
        ] = cv2.resize(
            frame,
            (nw, nh),
            interpolation=cv2.INTER_LINEAR
        )

        blob = cv2.dnn.blobFromImage(
            canvas,
            1 / 255.0,
            (INPUT_SIZE, INPUT_SIZE),
            swapRB=True,
            crop=False
        )

        self.net.setInput(blob)

        det = parse_output(self.net.forward())

        det = det[
            np.isfinite(det).all(axis=1)
            & (det[:, 4] >= LOW_CONF)
        ]

        results = []

        if len(det) == 0:
            return results

        boxes = det[:, :4].astype(np.float64)

        if boxes.max() <= 1.5:
            boxes = boxes * INPUT_SIZE

        for (x1, y1, x2, y2), row in zip(
            boxes, det
        ):

            ox1, oy1, ox2, oy2 = unmap_box(
                x1, y1, x2, y2,
                scale, pad_x, pad_y,
                w, h
            )

            cls = int(round(row[5]))

            if (
                ox2 - ox1 >= 3
                and oy2 - oy1 >= 3
                and 0 <= cls < len(COCO_NAMES)
            ):

                results.append(
                    (
                        ox1, oy1,
                        ox2, oy2,
                        float(row[4]),
                        cls
                    )
                )

        return results


# ===================== MOTOR COMMUNICATION =====================

class Link:

    def __init__(self, ip, reader, dry):

        self.addr = (ip, UDP_PORT)

        self.reader = reader
        self.dry = dry

        self.sock = (
            None if dry else socket.socket(
                socket.AF_INET,
                socket.SOCK_DGRAM
            )
        )

        if self.sock:
            self.sock.settimeout(0.2)

        self.lock = threading.RLock()
        self.wake = threading.Event()

        self.running = True
        self.wheels = (0, 0)

        self.until = 0.0
        self.hb = 0.0

        self.fault = None
        self.threads = []

    def start(self):

        self.threads = [
            threading.Thread(
                target=self.send_loop,
                daemon=True
            )
        ]

        if self.sock:

            self.threads.append(
                threading.Thread(
                    target=self.recv_loop,
                    daemon=True
                )
            )

        for t in self.threads:
            t.start()

    def problem(self):

        with self.lock:

            _, stamp = self.reader.latest()

            now = time.monotonic()

            if (
                not stamp
                or now - stamp > FRAME_STALE_S
            ):
                return "CAMERA_LOST"

            if not self.dry and (
                not self.hb
                or now - self.hb > HEARTBEAT_STALE_S
            ):
                return "NO_HEARTBEAT"

            return None

    def reset(self):

        with self.lock:

            self.wheels = (0, 0)
            self.until = 0.0
            self.fault = None

            self.wake.set()

    def command(self, l, r, duration):

        with self.lock:

            l = int(clamp(l, -255, 255))
            r = int(clamp(r, -255, 255))

            if l or r:

                reason = self.fault or self.problem()

                if reason or (l < 0 and r < 0):

                    self.fault = (
                        reason or "INVALID_MOVEMENT"
                    )

                    l = r = 0

            self.wheels = (l, r)

            self.until = (
                time.monotonic() + duration
                if l or r else 0.0
            )

            self.wake.set()

            return bool(l or r)

    def current(self):

        with self.lock:

            if (
                time.monotonic() < self.until
                and not self.fault
            ):
                return self.wheels

            return 0, 0

    @staticmethod
    def packet(l, r):

        if l or r:
            return f"CMD,M,{l},{r}\n".encode()

        return b"CMD,S\n"

    def send_loop(self):

        last = None

        while self.running:

            self.wake.clear()

            with self.lock:

                l, r = self.current()

                if l or r:

                    reason = self.problem()

                    if reason:

                        self.fault = reason

                        self.wheels = (0, 0)
                        self.until = 0.0

                        l = r = 0

                if self.sock:

                    try:

                        self.sock.sendto(
                            self.packet(l, r),
                            self.addr
                        )

                    except OSError:

                        self.fault = "UDP_ERROR"

                        self.wheels = (0, 0)
                        self.until = 0.0

                        l = r = 0

                if (l, r) != last:

                    label = (
                        "DRY-RUN" if self.dry
                        else "CMD"
                    )

                    print(f"[{label}] L={l} R={r}")

                    last = (l, r)

            # Refresh Nano watchdog every 100 ms.

            self.wake.wait(SEND_PERIOD_S)

    def recv_loop(self):

        while self.running:

            try:

                data, peer = self.sock.recvfrom(128)

                p = data.decode().strip().split(",")

                if (
                    peer[0] != self.addr[0]
                    or len(p) != 4
                    or p[0] != "S"
                ):
                    continue

                a, b, blocked = map(int, p[1:])

                if blocked not in (0, 1):
                    continue

                with self.lock:

                    # Heartbeat only.
                    # Ultrasonic distances are ignored.

                    self.hb = time.monotonic()

            except (
                socket.timeout,
                ValueError,
                UnicodeError
            ):
                continue

            except OSError:

                if self.running:
                    time.sleep(0.05)

    def close(self):

        self.command(*STOP)

        self.running = False

        self.wake.set()

        for t in self.threads:
            t.join(timeout=0.5)

        if self.sock:

            for _ in range(5):

                try:

                    self.sock.sendto(
                        b"CMD,S\n",
                        self.addr
                    )

                except OSError:
                    pass

                time.sleep(0.05)

            self.sock.close()


# ===================== NAVIGATION =====================

class Navigator:

    def __init__(self):

        self.lock = threading.RLock()

        self.generation = 0

        self.clear()

    def clear(self):

        self.generation += 1

        self.target = None
        self.state = "WAITING"
        self.halted = False

        self.start = 0.0
        self.until = 0.0
        self.ready = 0.0

        self.search_start = None
        self.miss_start = None

        self.misses = 0
        self.stop_hits = 0

        self.direction = -1
        self.search_count = 0

        self.drive_used = 0.0

        self.last_frac = 0.0
        self.last_err = 0.0

        self.before_drive = None
        self.no_progress = 0

        self.last_turn = None
        self.turn_gain = 1.0

        self.det = None
        self.snapshot = None

    def set_target(self, name, now):

        self.clear()

        self.target = name
        self.start = now

        self.ready = now + SETTLE_S

        self.state = "STARTING"

    def halt(self, reason):

        self.halted = True
        self.state = reason

        self.until = 0.0

        print("[STOP]", reason)

        return STOP

    def move(self, now, state, l, r, duration):

        # Never exceed the overall mission limit.

        duration = min(
            duration,
            max(
                0.0,
                MISSION_LIMIT_S - (now - self.start)
            )
        )

        if duration <= 0:

            return self.halt("MISSION_TIMEOUT")

        self.state = state

        self.until = now + duration

        self.ready = self.until + SETTLE_S

        print(f"[MOVE] {state}: {duration:.2f}s")

        return l, r, duration

    def tick(self, now):

        if not self.target or self.halted:
            return None

        if now - self.start >= MISSION_LIMIT_S:

            return self.halt("MISSION_TIMEOUT")

        if (
            self.search_start is not None
            and now - self.search_start >= SEARCH_LIMIT_S
        ):

            return self.halt("SEARCH_TIMEOUT")

        if self.until and now >= self.until:

            self.until = 0.0

            self.state = "SETTLING"

            return STOP

        return None

    def select(self, dets):

        cls = COCO_NAMES.index(self.target)

        threshold = (
            LOW_CONF if self.last_frac
            else CONF_THRES
        )

        candidates = (
            d for d in dets
            if d[5] == cls
            and d[4] >= threshold
        )

        return max(
            candidates,
            key=lambda d: d[4],
            default=None
        )

    def look(self, now, stamp, det, W, H):

        if (
            self.halted
            or not self.target
            or self.until
            or stamp < self.ready
        ):
            return None

        if now - stamp > DETECTION_MAX_AGE:

            self.state = "STALE_DETECTION"

            return STOP

        if now - self.start >= MISSION_LIMIT_S:

            return self.halt("MISSION_TIMEOUT")

        # ==========================================
        # TARGET NOT FOUND
        # ==========================================

        if det is None:

            self.state = "LOOKING"

            self.stop_hits = 0
            self.misses += 1

            if self.miss_start is None:

                self.miss_start = now

            # Faster retries during an existing search.

            retry_time = (
                0.35
                if self.search_start is not None
                else 0.8
            )

            if (
                self.misses < 2
                or now - self.miss_start < retry_time
            ):
                return STOP

            # ======================================
            # AUTOMATIC TARGET RECOVERY
            # ======================================

            if self.search_start is None:

                self.search_start = now
                self.search_count = 0

                # Start towards the last known position.

                if (
                    self.last_frac
                    and abs(self.last_err) > 0.03
                ):

                    self.direction = (
                        1 if self.last_err > 0 else -1
                    )

            if now - self.search_start >= SEARCH_LIMIT_S:

                return self.halt("SEARCH_TIMEOUT")

            self.miss_start = None
            self.misses = 0

            self.before_drive = None
            self.last_turn = None

            n = self.search_count

            self.search_count += 1

            # ======================================
            # PREVIOUSLY DETECTED TARGET
            # ======================================

            if self.last_frac:

                # First 3 rotations in the last known
                # direction.
                #
                # Next 6 rotations in the opposite
                # direction.
                #
                # Next 9 rotations in the original
                # direction.
                #
                # Then continue in the opposite direction.

                d = self.direction * (
                    1 if n < 3
                    else -1 if n < 9
                    else 1 if n < 18
                    else -1
                )

                # Use shorter rotations when the object
                # was last seen occupying a large part
                # of the image.

                duration = (
                    0.30
                    if self.last_frac >= 0.70
                    else RECOVERY_S
                )

                return self.move(
                    now,
                    "RECOVERING",
                    d * RECOVERY_PWM,
                    -d * RECOVERY_PWM,
                    duration
                )

            # ======================================
            # INITIAL SEARCH
            # ======================================

            return self.move(
                now,
                "SEARCHING",
                self.direction * SEARCH_PWM,
                -self.direction * SEARCH_PWM,
                SEARCH_S * TURN_SCALE
            )

        # ==========================================
        # TARGET DETECTED
        # ==========================================

        x1, y1, x2, y2, score, cls = det

        frac = (y2 - y1) / H

        err = (x1 + x2) / (2 * W) - 0.5

        self.last_frac = frac
        self.last_err = err

        self.search_count = 0

        self.det = det

        self.miss_start = None
        self.search_start = None
        self.misses = 0

        print(
            f"[LOOK] {self.target} "
            f"conf={score:.2f} "
            f"height={frac:.1%} "
            f"offset={err:+.1%}"
        )

        # ==========================================
        # MAXIMUM VISUAL LIMIT
        # ==========================================

        if frac >= FILL_FRAC:

            return self.halt("VISUAL_LIMIT_STOP")

        # ==========================================
        # ALIGN TOWARDS THE OBJECT
        # ==========================================

        if abs(err) > ALIGN_TOL:

            self.stop_hits = 0
            self.before_drive = None

            d = 1 if err > 0 else -1

            self.direction = d

            # Adapt turning based on previous response.

            if self.last_turn:

                old_d, old_err = self.last_turn

                if old_d != d:

                    self.turn_gain = max(
                        0.5,
                        self.turn_gain * 0.7
                    )

                elif abs(err) >= 0.8 * old_err:

                    self.turn_gain = min(
                        2.0,
                        self.turn_gain * 1.3
                    )

            self.last_turn = (d, abs(err))

            duration = clamp(
                (0.20 + abs(err)) * self.turn_gain,
                0.25,
                0.65
            )

            return self.move(
                now,
                "ALIGN_RIGHT" if d > 0 else "ALIGN_LEFT",
                d * PIVOT_PWM,
                -d * PIVOT_PWM,
                duration * TURN_SCALE
            )

        self.last_turn = None

        # ==========================================
        # NORMAL VISUAL STOP
        # ==========================================

        # Two consecutive detections must confirm
        # the visual stopping threshold.

        if frac >= STOP_FRAC:

            self.stop_hits += 1

            if self.stop_hits >= 2:

                if self.drive_used:

                    return self.halt(
                        "VISUAL_TARGET_NEAR"
                    )

                return self.halt(
                    "ALREADY_NEAR_ESTIMATE"
                )

            self.state = "CONFIRMING"

            return STOP

        self.stop_hits = 0

        # ==========================================
        # CHECK MOVEMENT PROGRESS
        # ==========================================

        if self.before_drive is not None:

            if frac < self.before_drive * 1.02:

                self.no_progress += 1

            else:

                self.no_progress = 0

            self.before_drive = None

            if self.no_progress >= 3:

                return self.halt(
                    "NO_VISUAL_PROGRESS"
                )

        # ==========================================
        # DRIVE TOWARDS THE TARGET
        # ==========================================

        # Longer movements when the object is small.
        # Shorter movements when the image fills.

        if frac < 0.20:

            duration = 2.0

        elif frac < 0.35:

            duration = 1.5

        elif frac < 0.50:

            duration = 1.2

        elif frac < 0.70:

            duration = 0.8

        elif frac < 0.80:

            duration = 0.4

        else:

            duration = 0.25

        duration *= SEG_SCALE

        # Limit the initial movement.

        if self.drive_used == 0:

            duration = min(duration, 1.0)

        # Prevent unlimited forward movement.

        if self.drive_used + duration > DRIVE_LIMIT_S:

            return self.halt(
                "DRIVE_LIMIT_STOP"
            )

        self.drive_used += duration

        self.before_drive = frac

        # Adjust motor speeds according to target offset.

        delta = 0.5 * err * DRIVE_PWM

        l = int(
            clamp(DRIVE_PWM + delta, 90, 255)
        )

        r = int(
            clamp(DRIVE_PWM - delta, 90, 255)
        )

        return self.move(
            now,
            "DRIVING",
            l,
            r,
            duration
        )


# ===================== TERMINAL =====================

def terminal(nav, link, quit_event):

    print(
        "Commands: bottle / apple / cup ... "
        "| stop | classes | quit"
    )

    while not quit_event.is_set():

        try:

            name = (
                input("target> ")
                .strip()
                .lower()
                .replace("_", " ")
            )

        except EOFError:

            name = "quit"

        name = ALIASES.get(name, name)

        with nav.lock:

            if name in (
                "stop", "clear", "quit", "exit"
            ):

                nav.clear()

                link.command(*STOP)

                if name in ("quit", "exit"):

                    quit_event.set()

                    return

                print("Robot stopped")

            elif name == "classes":

                print(", ".join(COCO_NAMES))

            elif name in COCO_NAMES:

                link.reset()

                nav.set_target(
                    name,
                    time.monotonic()
                )

                print("Target set to:", name)

            elif name:

                print("Unknown target. Type classes.")


# ===================== DISPLAY =====================

def draw(frame, nav, link):

    img = frame.copy()

    h, w = img.shape[:2]

    for x in (
        0.5 - ALIGN_TOL,
        0.5 + ALIGN_TOL
    ):

        cv2.line(
            img,
            (int(x * w), 0),
            (int(x * w), h - 1),
            (100, 100, 100),
            1
        )

    img = cv2.resize(
        img,
        None,
        fx=2,
        fy=2
    )

    lines = [

        f"{nav.state} | {nav.target}",

        f"Wheels {link.current()} "
        f"| last height {nav.last_frac:.1%}",

        f"Visual stop {STOP_FRAC:.0%} "
        f"| drive {nav.drive_used:.1f}s"

    ]

    for i, text in enumerate(lines):

        cv2.putText(
            img,
            text,
            (8, 20 + 20 * i),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1
        )

    return img


# ===================== MAIN =====================

def main():

    global STOP_FRAC
    global DRIVE_PWM
    global SEG_SCALE
    global TURN_SCALE

    ap = argparse.ArgumentParser(
        description=__doc__
    )

    ap.add_argument(
        "--ip",
        default=ESP32_IP
    )

    ap.add_argument(
        "--model",
        default=MODEL_PATH
    )

    ap.add_argument(
        "--dry-run",
        action="store_true"
    )

    ap.add_argument(
        "--stop-frac",
        type=float,
        default=STOP_FRAC
    )

    ap.add_argument(
        "--drive-pwm",
        type=int,
        default=DRIVE_PWM
    )

    ap.add_argument(
        "--seg-scale",
        type=float,
        default=1.0
    )

    ap.add_argument(
        "--turn-scale",
        type=float,
        default=1.0
    )

    args = ap.parse_args()

    if not (
        0.35 <= args.stop_frac <= 0.90
        and 120 <= args.drive_pwm <= 255
        and 0.5 <= args.seg_scale <= 1.0
        and 0.5 <= args.turn_scale <= 1.5
    ):

        ap.error("Invalid tuning settings")

    STOP_FRAC = args.stop_frac

    DRIVE_PWM = args.drive_pwm

    SEG_SCALE = args.seg_scale

    TURN_SCALE = args.turn_scale

    print(
        f"v12 | dry-run: {args.dry_run} "
        f"| visual stop {STOP_FRAC:.0%}"
    )

    detector = Detector(args.model)

    reader = FrameReader(
        f"http://{args.ip}/"
    )

    link = Link(
        args.ip,
        reader,
        args.dry_run
    )

    nav = Navigator()

    quit_event = threading.Event()

    reader.start()

    link.start()

    threading.Thread(
        target=terminal,
        args=(nav, link, quit_event),
        daemon=True
    ).start()

    last_stamp = 0.0
    last_display = 0.0

    last_state = None
    snapshot_gen = None

    try:

        while not quit_event.is_set():

            frame, stamp = reader.latest()

            now = time.monotonic()

            gen = None

            with nav.lock:

                if nav.target and not nav.halted:

                    fault = link.fault

                    problem = link.problem()

                    if fault or (problem and nav.until):

                        link.command(
                            *nav.halt(fault or problem)
                        )

                    else:

                        action = nav.tick(now)

                        if action is not None:

                            link.command(*action)

                        if problem and not nav.halted:

                            nav.state = problem

                        elif (

                            not nav.halted

                            and not nav.until

                            and now >= nav.ready

                            and frame is not None

                            and stamp >= nav.ready

                            and stamp != last_stamp

                        ):

                            gen = nav.generation

            # ======================================
            # YOLO ONLY WHILE CAR IS STATIONARY
            # ======================================

            if gen is not None:

                last_stamp = stamp

                dets = detector.detect(frame)

                with nav.lock:

                    if (

                        gen == nav.generation

                        and not nav.halted

                        and not quit_event.is_set()

                    ):

                        problem = (
                            link.fault or link.problem()
                        )

                        if problem:

                            link.command(
                                *nav.halt(problem)
                            )

                        else:

                            det = nav.select(dets)

                            action = nav.look(
                                time.monotonic(),
                                stamp,
                                det,
                                frame.shape[1],
                                frame.shape[0]
                            )

                            if action is not None:

                                ok = link.command(*action)

                                if (
                                    (action[0] or action[1])
                                    and not ok
                                ):

                                    nav.halt(
                                        link.fault
                                        or "MOTION_REFUSED"
                                    )

                            # Save the exact detection frame.

                            if det is not None:

                                snap = frame.copy()

                                x1, y1, x2, y2, score, cls = det

                                cv2.rectangle(
                                    snap,
                                    (int(x1), int(y1)),
                                    (int(x2), int(y2)),
                                    (0, 255, 0),
                                    2
                                )

                                cv2.putText(
                                    snap,
                                    f"{COCO_NAMES[cls]} {score:.2f}",
                                    (
                                        int(x1),
                                        max(15, int(y1) - 5)
                                    ),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5,
                                    (0, 255, 0),
                                    1
                                )

                                nav.snapshot = snap

            # ======================================
            # DISPLAY VIDEO AND STATE
            # ======================================

            with nav.lock:

                if nav.state != last_state:

                    print("[state]", nav.state)

                    last_state = nav.state

                if snapshot_gen != nav.generation:

                    if snapshot_gen is not None:

                        try:

                            cv2.destroyWindow(
                                "Last detection"
                            )

                        except cv2.error:
                            pass

                    snapshot_gen = nav.generation

                if nav.snapshot is not None:

                    cv2.imshow(
                        "Last detection",
                        cv2.resize(
                            nav.snapshot,
                            None,
                            fx=2,
                            fy=2
                        )
                    )

                if (
                    frame is not None
                    and stamp != last_display
                ):

                    last_display = stamp

                    cv2.imshow(
                        "RoboCar",
                        draw(frame, nav, link)
                    )

            key = cv2.waitKey(5) & 0xff

            if key == ord("q"):

                break

            # Manual emergency stop.

            if key == ord(" "):

                with nav.lock:

                    nav.clear()

                    link.command(*STOP)

            time.sleep(0.005)

    except KeyboardInterrupt:

        pass

    finally:

        quit_event.set()

        link.close()

        reader.running = False

        cv2.destroyAllWindows()

        print("Stopping robot...")


if __name__ == "__main__":

    main()
