#!/usr/bin/env bash
# Apply the calibrated stereo settings to both EMEET S600s (they reset on replug/reboot).
# focus 410 (autofocus off), manual exposure 7.5 ms (UVC units of 100 us -> 75), WB 5500 K.
# Zoom is NOT changed here: it must stay at the value used for calibration.
set -e
for dev in /sys/class/video4linux/video*; do
  grep -q EMEET "$dev/name" && [[ $(cat "$dev/index") == 0 ]] || continue
  d=/dev/$(basename "$dev")
  v4l2-ctl -d "$d" -c focus_automatic_continuous=0 && v4l2-ctl -d "$d" -c focus_absolute=410
  v4l2-ctl -d "$d" -c auto_exposure=1 && v4l2-ctl -d "$d" -c exposure_time_absolute=75
  v4l2-ctl -d "$d" -c white_balance_automatic=0 && v4l2-ctl -d "$d" -c white_balance_temperature=5500
  echo "$d: $(v4l2-ctl -d "$d" -C focus_absolute,exposure_time_absolute,white_balance_temperature,zoom_absolute | tr '\n' ' ')"
done
