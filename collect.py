# collect.py -- record labeled feature vectors for training / testing.
#
#   LEFT / RIGHT : choose the label (L U D S B shown on the display)
#   CENTER       : start a trial (beep, 1.5 s to let go, then it drives)
#   BLUETOOTH    : stop the program
#
# Each trial prints N_WINDOWS lines:   DATA,<trial>,<LABEL>,f1,...,f7
# Capture them on your Mac, e.g.
#   pybricksdev run ble collect.py | tee data/train_session1.txt
# (or copy/paste from the Pybricks Code console into a .txt file).
#
# Setup per label:
#   LEVEL    : flat floor, clear path ahead
#   UPHILL   : bottom of the ramp, facing up
#   DOWNHILL : top of the ramp, facing down
#   SLIP     : robot on a block, wheels in the air
#   BLOCKED  : front against a wall / box, or hold it in place
#
# Trial length = SETTLE_MS + N_WINDOWS * 1 s. At ~140 mm/s, 3 windows is
# ~50 cm of travel -- lower N_WINDOWS if your ramp is shorter.

from robot import *

N_WINDOWS = 3


def main():
    wait_imu_ready()
    print("HEADER,trial,label," + ",".join(FEATURE_NAMES))
    trial = 0
    idx = 0
    while True:
        idx = choose_label(idx)
        trial += 1
        countdown()
        drive_start()
        wait(SETTLE_MS)
        for _ in range(N_WINDOWS):
            f = extract(record_window())
            print("DATA,{},{},{}".format(trial, LABELS[idx], fmt(f)))
        drive_stop()
        hub.speaker.beep(1200, 150)
        print("# trial", trial, LABELS[idx], "done")


main()
