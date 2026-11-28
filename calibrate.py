# calibrate.py -- run this FIRST. Prints raw IMU + motor values live.
#
#   CENTER : toggle the drive motors on/off (at CMD_SPEED)
#   BLUETOOTH button : stop the program
#
# Try every condition and write down what changes:
#   level floor, uphill, downhill, lifted on a block (slip), held / against wall (blocked)
# Things to check:
#   * Which sign of pitch means nose-UP?  (doesn't matter for KNN, but good for the report)
#   * Which accel axis points forward? Tip the hub's nose down: that axis changes most.
#     If it isn't x, change FWD_AXIS / FWD_SIGN in robot.py.
#   * Does load() go very high when blocked and near 0 when lifted?

from robot import *

wait_imu_ready()
hub.light.on(Color.WHITE)
running = False

while True:
    if Button.CENTER in hub.buttons.pressed():
        while hub.buttons.pressed():
            wait(10)
        running = not running
        if running:
            drive_start()
            hub.light.on(Color.GREEN)
        else:
            drive_stop()
            hub.light.on(Color.WHITE)

    pitch, roll = hub.imu.tilt()
    a = hub.imu.acceleration()
    g = hub.imu.angular_velocity()
    print(
        "pitch {:6.1f} roll {:6.1f} | acc {:6.0f} {:6.0f} {:6.0f} | gyro {:6.1f} {:6.1f} {:6.1f}"
        " | spd L {:5.0f} R {:5.0f} | load L {:5.0f} R {:5.0f} | stall {} {}".format(
            pitch, roll, a[0], a[1], a[2], g[0], g[1], g[2],
            left_motor.speed(), right_motor.speed(),
            left_motor.load(), right_motor.load(),
            left_motor.stalled(), right_motor.stalled(),
        )
    )
    wait(100)
