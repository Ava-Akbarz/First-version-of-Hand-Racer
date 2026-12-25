"""
Hand Racer - a driving game you steer with your hands.

Hold both hands up as if you were gripping a steering wheel:
    turn the "wheel"              steer
    both hands closed (fists)     accelerate
    both hands open               brake
    one index finger pointing up  boost (keep the other hand closed)

Keyboard backup: arrow keys, SPACE = boost, C = recentre wheel, ESC = quit
Run without a camera:  python hand_racer.py --keyboard
"""

import argparse
import math
import random
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import pygame

# ---------------------------------------------------------------- settings ---
# These are the values worth playing with.
FULL_LOCK_DEG = 40      # wheel angle that gives full steering (lower = sharper)
DEAD_ZONE_DEG = 4       # small angles that are ignored, so the car sits still
SMOOTHING = 0.5         # 0..1, higher = faster but shakier steering
CAMERA_SIZE = (640, 480)

WIDTH, HEIGHT, FPS = 800, 500, 60
MODEL_FILE = Path(__file__).with_name("hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")


# ---------------------------------------------------------------- gestures ---
@dataclass
class Controls:
    """What the driver wants. The game does not care where it comes from."""
    steer: float = 0.0       # -1 = full left, +1 = full right
    gas: bool = False
    brake: bool = False
    boost: bool = False
    hands: int = 0
    points: list = field(default_factory=list)   # landmarks, for the preview


# Landmark numbers: 0 = wrist, 9 = base of the middle finger.
# (fingertip, middle joint) for index, middle, ring and little finger:
FINGERS = [(8, 6), (12, 10), (16, 14), (20, 18)]


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def hand_shape(hand):
    """Return 'fist', 'open', 'point' or 'other' for 21 (x, y) points."""
    wrist = hand[0]
    # A finger is straight if its tip is further from the wrist than its joint.
    straight = [distance(hand[tip], wrist) > 1.1 * distance(hand[joint], wrist)
                for tip, joint in FINGERS]
    if straight == [True, False, False, False]:
        return "point"
    if sum(straight) == 0:
        return "fist"
    if sum(straight) >= 3:
        return "open"
    return "other"


def wheel_angle(left, right):
    """Angle in degrees of the line between the hands. Positive = right turn."""
    def centre(hand):
        return ((hand[0][0] + hand[9][0]) / 2, (hand[0][1] + hand[9][1]) / 2)
    (lx, ly), (rx, ry) = centre(left), centre(right)
    return math.degrees(math.atan2(ry - ly, rx - lx))


def angle_to_steer(angle):
    size = max(0.0, abs(angle) - DEAD_ZONE_DEG) / (FULL_LOCK_DEG - DEAD_ZONE_DEG)
    return math.copysign(min(1.0, size), angle)


def read_gestures(hands):
    """Turn the detected hands (lists of 21 points) into Controls + angle."""
    controls = Controls(hands=len(hands), points=hands)
    if len(hands) < 2:
        return controls, None
    left, right = sorted(hands, key=lambda h: h[0][0])
    shapes = [hand_shape(left), hand_shape(right)]
    controls.brake = shapes == ["open", "open"]
    controls.boost = sorted(shapes) == ["fist", "point"]
    controls.gas = controls.boost or shapes == ["fist", "fist"]
    return controls, wheel_angle(left, right)


class HandTracker(threading.Thread):
    """Reads the webcam in the background so the game itself stays smooth."""

    def __init__(self, camera):
        super().__init__(daemon=True)
        import cv2
        import mediapipe as mp
        self.cv2, self.mp = cv2, mp
        self.capture = cv2.VideoCapture(camera)
        if not self.capture.isOpened():
            raise RuntimeError(f"Could not open camera {camera}")
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        vision = mp.tasks.vision
        self.landmarker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_FILE)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2))
        self.controls = Controls()
        self.preview = None
        self.fps = 0.0
        self.angle = 0.0
        self.centre = 0.0
        self.error = None
        self.running = True

    def recentre(self):
        self.centre += self.angle

    def run(self):
        try:
            self.loop()
        except Exception as error:          # show it instead of freezing
            self.error = str(error)
            self.controls = Controls()
        finally:
            self.capture.release()

    def loop(self):
        cv2, mp = self.cv2, self.mp
        start = previous = time.monotonic()
        last_ms = -1
        while self.running:
            ok, frame = self.capture.read()
            if not ok:
                raise RuntimeError("The camera stopped sending pictures")
            frame = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
            height, width = frame.shape[:2]
            now = time.monotonic()
            last_ms = max(last_ms + 1, int((now - start) * 1000))
            result = self.landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=frame), last_ms)
            hands = [[(p.x * width, p.y * height) for p in hand]
                     for hand in result.hand_landmarks]

            controls, angle = read_gestures(hands)
            if angle is None:
                self.angle *= 0.8           # hands lost: straighten the wheel
            else:
                self.angle += SMOOTHING * (angle - self.centre - self.angle)
            controls.steer = angle_to_steer(self.angle)

            small = cv2.resize(frame, (200, 150))
            controls.points = [[(int(x * 200 / width), int(y * 150 / height))
                                for x, y in hand] for hand in hands]
            self.preview = small.tobytes()
            self.controls = controls
            self.fps = 0.9 * self.fps + 0.1 / max(1e-3, now - previous)
            previous = now


def keyboard_controls():
    keys = pygame.key.get_pressed()
    return Controls(steer=float(keys[pygame.K_RIGHT]) - float(keys[pygame.K_LEFT]),
                    gas=keys[pygame.K_UP] or keys[pygame.K_SPACE],
                    brake=keys[pygame.K_DOWN], boost=keys[pygame.K_SPACE])


# ------------------------------------------------------------------- world ---
SEGMENT = 200               # length of one piece of road
ROAD = 2000                 # half the road width
VIEW = 110                  # how many pieces of road are drawn
CAMERA_HEIGHT = 1000
CAMERA_DEPTH = 0.84
PLAYER_Z = CAMERA_HEIGHT * CAMERA_DEPTH     # car position ahead of the camera
MAX_SPEED = 9000
BOOST_SPEED = 13000
CHECKPOINT = 90_000         # distance between checkpoints
CAR_COLOURS = [(66, 135, 245), (245, 197, 66), (155, 89, 182), (240, 240, 240)]


def build_road():
    """A loop of road pieces: (curve, height)."""
    rng = random.Random(7)
    road, height = [], 0.0
    for part in range(16):
        length = rng.randint(70, 130)
        curve = 0 if part == 0 else rng.choice([-4, -2.5, 0, 2.5, 4])
        target = 0.0 if part in (0, 15) else rng.uniform(-1500, 1500)
        first = height
        for i in range(length):
            t = i / length
            ease = (1 - math.cos(math.pi * t)) / 2
            height = first + (target - first) * ease
            road.append((curve * math.sin(math.pi * t), height))
        height = target
    return road


class Game:
    def __init__(self):
        self.road = build_road()
        self.length = len(self.road) * SEGMENT
        self.best = 0
        self.state = "ready"
        self.reset()

    def reset(self):
        self.distance = 0.0
        self.x = 0.0                # -1..1 is on the road
        self.speed = 0.0
        self.time_left = 30.0
        self.bonus = 13             # seconds won at the next checkpoint
        self.fuel = 1.0             # boost tank
        self.next_checkpoint = CHECKPOINT
        self.message, self.message_time = "", 0.0
        self.state_time = 0.0
        self.boosting = False
        self.traffic = [{"z": 12_000.0 + i * 9_000, "x": random.choice([-.6, 0, .6]),
                         "speed": random.uniform(2500, 4500),
                         "colour": random.choice(CAR_COLOURS)} for i in range(18)]

    def say(self, text):
        self.message, self.message_time = text, 1.5

    def update(self, c, dt):
        self.state_time += dt
        self.message_time = max(0.0, self.message_time - dt)
        if self.state != "driving":
            if self.state_time > 2 and c.gas:
                self.reset()
                self.state = "driving"
            return

        self.boosting = c.boost and self.fuel > 0
        self.fuel = min(1.0, max(0.0, self.fuel + (-0.4 if self.boosting else 0.08) * dt))
        top = BOOST_SPEED if self.boosting else MAX_SPEED
        if c.brake:
            self.speed -= 9000 * dt
        elif c.gas and self.speed < top:
            self.speed += (6000 if self.boosting else 3500) * dt
        else:
            self.speed -= 1800 * dt
        if abs(self.x) > 1 and self.speed > 2500:       # on the grass
            self.speed -= 9000 * dt
        self.speed = max(0.0, self.speed)

        # Steering, and the pull to the outside of a bend.
        ratio = self.speed / MAX_SPEED
        curve = self.road[int((self.distance + PLAYER_Z) / SEGMENT) % len(self.road)][0]
        self.x += (c.steer * 2.2 * min(1, ratio * 1.5) - curve * 0.28 * ratio ** 2) * dt
        self.x = max(-2.0, min(2.0, self.x))
        self.distance += self.speed * dt

        for car in self.traffic:
            car["z"] += car["speed"] * dt
            gap = car["z"] - self.distance - PLAYER_Z
            if abs(gap) < 260 and abs(car["x"] - self.x) < 0.36 and self.speed > car["speed"]:
                self.speed = car["speed"] * 0.4
                car["z"] += 500
                self.say("CRASH!")
            elif gap < -3000:                           # passed: reuse it ahead
                car["z"] = max(o["z"] for o in self.traffic) + random.uniform(5000, 10000)
                car["x"] = random.choice([-.6, 0, .6])

        if self.distance >= self.next_checkpoint:
            self.next_checkpoint += CHECKPOINT
            self.time_left += self.bonus
            self.say(f"CHECKPOINT  +{self.bonus} s")
            self.bonus = max(8, self.bonus - 1)         # it gets harder
        self.time_left -= dt
        if self.time_left <= 0:
            self.time_left = 0
            self.best = max(self.best, self.score)
            self.state, self.state_time = "over", 0.0

    @property
    def score(self):
        return int(self.distance / 100)


# ----------------------------------------------------------------- drawing ---
class Painter:
    def __init__(self, screen):
        self.screen = screen
        self.small = pygame.font.Font(None, 24)
        self.medium = pygame.font.Font(None, 38)
        self.large = pygame.font.Font(None, 76)
        self.sky = pygame.Surface((WIDTH, HEIGHT))
        for y in range(HEIGHT):
            t = min(1, y / (HEIGHT * 0.6))
            pygame.draw.line(self.sky, (int(70 + 175 * t), int(120 + 70 * t),
                                        int(200 - 50 * t)), (0, y), (WIDTH, y))

    def text(self, words, font, position, colour=(255, 255, 255), centre=False):
        for offset, tint in ((2, (20, 20, 30)), (0, colour)):
            image = font.render(words, True, tint)
            box = image.get_rect()
            setattr(box, "center" if centre else "topleft",
                    (position[0] + offset, position[1] + offset))
            self.screen.blit(image, box)

    def car(self, x, y, width, colour, lean=0):
        height = width * 0.55
        rect = lambda a, b, w, h: pygame.Rect(x + a * width, y - b * height,
                                              max(1, w * width), max(1, h * height))
        draw = pygame.draw.rect
        for side in (-0.48, 0.28):
            draw(self.screen, (25, 25, 28), rect(side, .32, .2, .32))
        dark = tuple(int(v * .65) for v in colour)
        draw(self.screen, dark, rect(-.32 + lean * .04, 1, .64, .5), border_radius=int(width * .06))
        draw(self.screen, (150, 200, 225), rect(-.26 + lean * .04, .92, .52, .32))
        draw(self.screen, colour, rect(-.5, .62, 1, .46), border_radius=int(width * .05))
        for side in (-0.45, 0.29):
            draw(self.screen, (230, 40, 40), rect(side, .52, .16, .14))

    def world(self, game, steer):
        self.screen.blit(self.sky, (0, 0))
        road, count = game.road, len(game.road)

        def ground(z):
            i, part = divmod(z / SEGMENT, 1)
            a, b = road[int(i) % count][1], road[int(i + 1) % count][1]
            return a + (b - a) * part

        camera_y = ground(game.distance + PLAYER_Z) + CAMERA_HEIGHT
        base = int(game.distance // SEGMENT)
        part = game.distance / SEGMENT - base

        points, bend, shift = [], -road[base % count][0] * part, 0.0
        for n in range(VIEW + 1):
            curve, height = road[(base + n) % count]
            z = max(1.0, (base + n) * SEGMENT - game.distance)
            scale = CAMERA_DEPTH / z
            points.append((WIDTH / 2 + scale * (shift - game.x * ROAD) * WIDTH / 2,
                           HEIGHT / 2 - scale * (height - camera_y) * HEIGHT / 2,
                           scale * ROAD * WIDTH / 2))
            shift += bend
            bend += curve

        # Near to far, skipping road that is hidden behind a hill.
        horizon, visible = HEIGHT, []
        for n in range(1, VIEW):
            near, far = points[n], points[n + 1]
            visible.append(horizon)
            if far[1] >= min(near[1], horizon):
                continue
            y1, y2 = min(horizon, near[1] + 1), far[1]
            band = ((base + n) // 3) % 2
            pygame.draw.rect(self.screen, (62, 142, 65) if band else (72, 156, 74),
                             (0, int(y2), WIDTH, int(y1) - int(y2) + 1))

            def strip(left, right, colour):
                pygame.draw.polygon(self.screen, colour, [
                    (near[0] + left * near[2], near[1]), (near[0] + right * near[2], near[1]),
                    (far[0] + right * far[2], far[1]), (far[0] + left * far[2], far[1])])

            line = (base + n) * SEGMENT // CHECKPOINT != (base + n + 1) * SEGMENT // CHECKPOINT
            strip(-1.12, 1.12, (225, 225, 225) if band else (205, 50, 45))
            strip(-1, 1, (245, 245, 245) if line else (92, 92, 98) if band else (98, 98, 104))
            if band:
                for lane in (-0.33, 0.33):
                    strip(lane - .015, lane + .015, (235, 235, 235))
            horizon = y2

        # Other cars, furthest first.
        for car in sorted(game.traffic, key=lambda c: -c["z"]):
            place = car["z"] / SEGMENT - base
            n = int(place)
            if PLAYER_Z < car["z"] - game.distance and 1 <= n < VIEW - 1:
                f = place - n
                x, y, w = (a + (b - a) * f for a, b in zip(points[n], points[n + 1]))
                if y <= visible[n - 1] + 4 and w > 4:
                    self.car(x + car["x"] * w, y, w * 0.36, car["colour"])

        bump = math.sin(game.distance / 60) * (3 if abs(game.x) > 1 and game.speed else .7)
        car_x, car_y = WIDTH / 2 + steer * 14, HEIGHT - 18 + bump
        if game.boosting:
            for side in (-38, 38):
                pygame.draw.circle(self.screen, (255, 170, 40), (car_x + side, car_y - 14),
                                   random.randint(8, 15))
        self.car(car_x, car_y, 160, (220, 45, 50), steer)

    def wheel(self, steer):
        x, y, r = 70, HEIGHT - 70, 44
        turn = math.radians(steer * FULL_LOCK_DEG)
        pygame.draw.circle(self.screen, (30, 30, 36), (x, y), r, 9)
        for spoke in (0, math.pi, math.pi / 2):
            pygame.draw.line(self.screen, (30, 30, 36), (x, y),
                             (x + r * .9 * math.cos(turn + spoke),
                              y + r * .9 * math.sin(turn + spoke)), 8)
        pygame.draw.circle(self.screen, (255, 200, 60),
                           (x + r * math.sin(turn), y - r * math.cos(turn)), 6)

    def dashboard(self, game, controls, tracker):
        self.text(f"{int(game.speed / 45)} km/h", self.medium, (20, 16))
        self.text(f"Score {game.score}    Best {game.best}", self.small, (20, 48))
        self.text(f"{game.time_left:.0f}", self.large, (WIDTH / 2, 40), centre=True,
                  colour=(255, 90, 80) if game.time_left < 10 else (255, 255, 255))
        pygame.draw.rect(self.screen, (30, 30, 36), (20, 76, 124, 14), border_radius=4)
        pygame.draw.rect(self.screen, (255, 170, 40), (22, 78, int(120 * game.fuel), 10),
                         border_radius=3)
        self.text("Boost", self.small, (152, 74))
        self.wheel(controls.steer)

        if tracker:
            left, top = WIDTH - 212, 12
            if tracker.preview:
                self.screen.blit(pygame.image.frombuffer(tracker.preview, (200, 150), "RGB"),
                                 (left, top))
                for hand in controls.points:
                    for x, y in hand:
                        pygame.draw.circle(self.screen, (90, 255, 140), (left + x, top + y), 2)
            action = ("Camera error" if tracker.error else
                      "Show both hands" if controls.hands < 2 else
                      "BOOST" if controls.boost else "GAS" if controls.gas else
                      "BRAKE" if controls.brake else "Rolling")
            self.text(f"{action}   {tracker.fps:.0f} fps", self.small, (left, top + 156))
            if tracker.error:
                self.text(tracker.error + " - use the arrow keys", self.small,
                          (WIDTH / 2, HEIGHT - 12), (255, 120, 110), centre=True)

        middle = WIDTH / 2
        if game.state == "driving":
            if game.message_time:
                self.text(game.message, self.medium, (middle, 130), (255, 220, 90), centre=True)
            return
        title = "HAND RACER" if game.state == "ready" else "TIME IS UP"
        self.text(title, self.large, (middle, 215), centre=True)
        if game.state == "over":
            self.text(f"Score {game.score}", self.medium, (middle, 265), centre=True)
        hint = "Close both hands to start" if tracker and not tracker.error else "Press UP to start"
        self.text(hint, self.medium, (middle, 305), (255, 220, 90), centre=True)


# -------------------------------------------------------------------- main ---
def get_model():
    if MODEL_FILE.exists():
        return
    print("Downloading the hand model (about 8 MB, only once)...")
    part = MODEL_FILE.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URL, part)
    part.rename(MODEL_FILE)


def main():
    parser = argparse.ArgumentParser(description="Drive with your hands.")
    parser.add_argument("--keyboard", action="store_true", help="play without a camera")
    parser.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    options = parser.parse_args()

    tracker = None
    if not options.keyboard:
        get_model()
        try:
            tracker = HandTracker(options.camera)
        except RuntimeError as error:
            raise SystemExit(f"{error}. Try --camera 1, or --keyboard to play without one.")
        tracker.start()

    pygame.init()
    pygame.display.set_caption("Hand Racer")
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    clock, game, painter = pygame.time.Clock(), Game(), Painter(screen)
    running = True
    while running:
        dt = min(0.05, clock.tick(FPS) / 1000)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_c and tracker:
                    tracker.recentre()
        controls = keyboard_controls()
        if tracker and not (controls.steer or controls.gas or controls.brake):
            controls = tracker.controls
        game.update(controls, dt)
        painter.world(game, controls.steer)
        painter.dashboard(game, controls, tracker)
        pygame.display.flip()

    if tracker:
        tracker.running = False
        tracker.join(timeout=2)
    pygame.quit()


if __name__ == "__main__":
    main()
