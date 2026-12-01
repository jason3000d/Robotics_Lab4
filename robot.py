# robot.py -- shared hardware, sampling and feature code for Lab 4.
# collect.py, classify.py and calibrate.py all import this file, so the
# features used for training and for live classification are IDENTICAL.

from pybricks.hubs import PrimeHub
from pybricks.pupdevices import Motor
from pybricks.parameters import Port, Direction, Color, Button
from pybricks.tools import wait, StopWatch
from umath import sqrt

# ----------------------------------------------------------------------------
# 1. HARDWARE SETUP (same drive motors as Lab 3)
# ----------------------------------------------------------------------------
hub = PrimeHub()

# Free the CENTER button for our menus. Stop the program with the BLUETOOTH
# button instead (top-right button on the SPIKE Prime hub).
try:
    hub.system.set_stop_button(Button.BLUETOOTH)
except AttributeError:
    pass

left_motor = Motor(Port.A, Direction.COUNTERCLOCKWISE)
right_motor = Motor(Port.B)

# We drive the motors directly with run() instead of DriveBase:
#  - no gyro heading correction fighting us when the robot is lifted
#  - DriveBase may give up / stop when stalled; run() keeps pushing,
#    which is exactly the "blocked" signal we want to measure.

# ----------------------------------------------------------------------------
# 2. CONSTANTS -- keep these the SAME for training, testing and the demo
# ----------------------------------------------------------------------------
LABELS = ["LEVEL", "UPHILL", "DOWNHILL", "SLIP", "BLOCKED"]
CHARS = "LUDSB"
COLORS = [Color.GREEN, Color.ORANGE, Color.CYAN, Color.MAGENTA, Color.RED]

CMD_SPEED = 270      # wheel speed, deg/s  (~140 mm/s with 60 mm wheels)
SAMPLE_MS = 20       # sampling period (same as Lab 3 LOOP_MS)
WINDOW = 50          # samples per feature window -> 1.0 s
SETTLE_MS = 1000      # ignore the start-up transient after the motors start
COUNTDOWN_MS = 1500  # time to let go of the robot after pressing CENTER

# If calibrate.py shows the forward direction is a different IMU axis,
# change FWD_AXIS (0 = x, 1 = y, 2 = z) and/or FWD_SIGN.
FWD_AXIS = 0
FWD_SIGN = 1

FEATURE_NAMES = [
    "pitch_mean",    # deg       -> uphill / downhill / level
    "ax_mean",       # mm/s^2    -> gravity component along travel direction
    "amag_std",      # mm/s^2    -> vibration: driving on floor vs still body
    "gyro_std",      # deg/s     -> vibration / bumps
    "speed_ratio",   # actual / commanded wheel speed -> blocked ~0, slip ~1
    "load_mean",     # mNm       -> slip low, uphill high, blocked very high
    "load_std",      # mNm       -> extra slip vs level signal
]

# ----------------------------------------------------------------------------
# 3. SENSOR SNAPSHOT -- read every sensor ONCE per sample (Lab 3 pattern)
# ----------------------------------------------------------------------------
def sample():
    pitch, roll = hub.imu.tilt() # pitch and roll angles in degrees
    a = hub.imu.acceleration() # acceleration vector (x, y, z) in mm/s^2
    g = hub.imu.angular_velocity() # angular velocity vector (x, y, z) in deg/s
    amag = sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]) # magnitude of acceleration vector
    gmag = sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]) # magnitude of angular velocity vector
    spd = (left_motor.speed() + right_motor.speed()) / 2 # average wheel speed in deg/s
    load = (left_motor.load() + right_motor.load()) / 2
    return (pitch, FWD_SIGN * a[FWD_AXIS], amag, gmag, spd, load)


def record_window(n=WINDOW):
    """Record n samples at a steady SAMPLE_MS period."""
    win = []
    timer = StopWatch()
    for i in range(n):
        win.append(sample())
        wait(SAMPLE_MS)
    return win


# ----------------------------------------------------------------------------
# 4. FEATURE EXTRACTION -- window (list of samples) -> feature vector
# ----------------------------------------------------------------------------
def mean(v):
    return sum(v) / len(v)


def std(v):
    m = mean(v)
    return sqrt(sum((x - m) * (x - m) for x in v) / len(v))


def extract(win):
    pitch = [s[0] for s in win]
    ax = [s[1] for s in win]
    amag = [s[2] for s in win]
    gmag = [s[3] for s in win]
    spd = [s[4] for s in win]
    load = [s[5] for s in win]
    return [
        mean(pitch),
        mean(ax),
        std(amag),
        std(gmag),
        mean(spd) / CMD_SPEED,
        mean(load),
        std(load),
    ]


def fmt(values):
    return ",".join("{:.4f}".format(v) for v in values)


# ----------------------------------------------------------------------------
# 5. DRIVE + UI HELPERS
# ----------------------------------------------------------------------------
def drive_start():
    left_motor.run(CMD_SPEED)
    right_motor.run(CMD_SPEED)


def drive_stop():
    left_motor.brake()
    right_motor.brake()


def wait_imu_ready():
    """Keep the robot still at start-up so the IMU can calibrate."""
    hub.light.on(Color.YELLOW)
    try:
        while not hub.imu.ready():
            wait(10)
    except AttributeError:
        wait(1000)


def wait_button():
    """Block until one button is pressed AND released; return it."""
    while True:
        pressed = hub.buttons.pressed()
        if pressed:
            for b in pressed:
                button = b
                break
            while hub.buttons.pressed():
                wait(10)
            return button
        wait(10)


def show_label(idx):
    hub.display.char(CHARS[idx])
    hub.light.on(COLORS[idx])


def choose_label(idx):
    """LEFT/RIGHT cycles through labels, CENTER confirms. Returns label index."""
    while True:
        show_label(idx)
        b = wait_button()
        if b == Button.LEFT:
            idx = (idx - 1) % len(LABELS)
        elif b == Button.RIGHT:
            idx = (idx + 1) % len(LABELS)
        elif b == Button.CENTER:
            return idx


def countdown():
    hub.speaker.beep(800, 100)
    wait(COUNTDOWN_MS)
