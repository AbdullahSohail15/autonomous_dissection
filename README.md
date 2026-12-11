# Autonomous foam dissection (stereo-guided, Nova 2 + da Vinci knife)

Goal: given two points on the foam, cut along the line between them, autonomously, in both the
SOFA simulation (`../sofa_twin_cluster`, scenes 05/06 rig) and on the real rig (`../nova2-dual-arm-teleop`).

Pipeline (planned):
1. Stereo capture (EMEET pair) -> rectify -> disparity/depth -> point cloud in the camera frame.
2. Foam segmentation + pose (top-plane fit + box fit) -> foam frame in world/robot base.
3. Two cut points (pixels or foam coords) -> 3D line on the foam surface -> knife trajectory
   (approach, plunge to depth, drag along the line, retract), with the knife orientation from the wrist IK.
4. Control: Cartesian waypoints -> `/nova2_right/move_pose_rpy` (ServoP) + da Vinci wrist angles;
   the same trajectory drives the SOFA knife in simulation.

## Layout

    scripts/   capture, calibration, perception tools
    captures/  raw images (captures/stereo/ = synchronised pairs, *_A = video6, *_B = video0 today)
    calib/     intrinsics, stereo extrinsics, hand-eye results
    config/    rig / camera / cut parameters
    sim/       simulation side (uses ../sofa_twin_cluster scenes)
    real/      real-robot side (uses ../nova2-dual-arm-teleop ROS 2 nodes)

## Hardware check (2026-12-03)

| Camera | Device today | Modes | Role |
| --- | --- | --- | --- |
| EMEET SmartCam S600 (usb 80:14.0-12.2) | /dev/video6 | MJPG up to 3840x2160 | stereo cam A, top-down |
| EMEET SmartCam S600 (usb 80:14.0-2)    | /dev/video0 | MJPG up to 3840x2160 | stereo cam B, top-down |
| USB2.0 PC CAMERA (Gembird)             | /dev/video2 | YUYV 640x480 | close-up side view |
| USB2.0 PC CAMERA (Gembird)             | /dev/video4 | YUYV 640x480 | close-up side view |

- Both EMEETs stream at the same time, 1920x1080 MJPG at 30 fps each. Frames in a pair
  arrive within ~2 ms (software sync, no hardware trigger, which is fine for a static foam).
- `scripts/stereo_capture.py` finds the EMEETs by name and USB path, not by /dev number.
- The two cameras are not parallel (different rotation/scale between views), so a full stereo
  calibration + rectification is required before depth.
- Robot NIC `eno2` was DOWN at the time of the check (arms not connected / cable unplugged).

    python3 scripts/probe_cameras.py                  # one frame from every camera
    python3 scripts/stereo_capture.py --n 3           # 3 synchronised pairs
    python3 scripts/stereo_capture.py --n 25 --live   # SPACE to save (calibration board images)

## Stereo calibration status (2026-12-03)

- `calib/stereo.yaml`: the ChArUco calibration as delivered (2026-12-02; 7x5 board, 20 mm squares, 30 views,
  0.64 px). Valid only at focus 410 (AF off), exposure 7.5 ms, WB 5500 K, zoom 150: run
  `scripts/set_camera_controls.sh` after every replug or reboot.
- **LEFT = EMEET on usb 80:14.0-12.2 (video6 today), RIGHT = usb 80:14.0-2 (video0)**, found with
  `scripts/check_extrinsics.py` (the pose seen in the images matches the calibration only with that assignment).
- With the delivered extrinsics, matches were 10.5 px off their epipolar lines on every pair: the camera pair has
  rotated ~0.66 deg since calibration (mostly yaw). `scripts/refine_extrinsics.py` fits a rotation-only
  correction (K, D, T kept) -> `calib/stereo_refined.yaml`, 0.50 px on all 7 pairs. `scripts/stereo.py` uses it.
- Depth: `scripts/depth_demo.py` (SGBM, half resolution, padded so the full overlap is matched; 0.35 s).
  The rig sits 330-420 mm from the left camera.
- `scripts/measure_foam.py`: foam top plane (0.2 mm rms), 28.0 mm above the load-cell bar tops; top face
  ~48.0 x 32.7 mm. The absolute scale is NOT yet verified: compare with a ruler or the ChArUco board.
- Run heavy scripts under a memory cap (an NxN SVD once got the VS Code/tmux scope OOM-killed):
  `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 python3 scripts/...`

## Defaults in force (agreed 2026-12-03, `config/task.yaml`)

World = right Nova 2 base. Hand-eye by touching fixture points with the knife tip. Plan once from vision,
then execute. **No forces are used, in the real world or in simulation** (decision 2026-12-03): the real arm
is position-controlled (ENTER before every phase, 1 mm per-command step limit, Ctrl+C = straight-up retract,
e-stop), and the simulated cut is geometric (`--geometric-cut`). Cut: straight line between the
two points, 5 mm deep, blade tilted 30 deg back so the edge leads, 3 mm/s (plunge 2 mm/s).

## Code

    dissect/stereo.py     rectification, SGBM disparity (padded), triangulation; uses calib/stereo_refined.yaml
    dissect/foam.py       foam pose + size from a stereo pair (frame F: top-face centre, z up, x long edge);
                          pixel <-> foam-frame conversion
    dissect/planner.py    knife-tip trajectory in F: approach, plunge, cut, retract (min-jerk, 50 Hz); safety checks
    dissect/loadcells.py  ESP32 load-cell stream decoder (frame format + CRC); NOT used by the pipeline
    dissect/nova.py       GetPose, pose <-> matrix (Rz Ry Rx assumed, checked by the pivot step), ServoP via ROS 2
    dissect/calib.py      pivot calibration, rigid fit (hand-eye), knife frame in the flange
    scripts/real_calibrate.py   pivot | blade | handeye  -> calib/robot.yaml   (you jog the robot; it reads poses)
    scripts/real_cut.py         perception -> plan -> preview -> (confirm) -> ServoP stream (position only)
    sim/run_sim_cut.py          the same planner driving the SOFA twin (teleop/live_sim.py --autopilot)

## Real robot: foam mask and default cut (2026-12-03)

- Foam mask: SAM 2 (`scripts/segment_foam.py`, run in `.venv-seg`, PyTorch cu128 for the RTX 5090). Its
  point prompt is automatic: the largest compact region 10-60 mm above the dominant (fixture) plane. The
  mask replaces the dark-pixel rule; plane, outline and corners are computed inside it. `--seg dark` = old rule.
- Default cut (no points given): start at the top-face corner nearest the right arm's base (inset 3.5 mm),
  plunge 5 mm, cut diagonally to the opposite corner, retract.
- **Park the left arm clear first**: the runner does not know where the left instrument is (in the
  2026-12-03 images its jaws rest on the far corner, which is where the cut ends).

    cd ~/medical_robotics/autonomous_dissection
    uv venv .venv-seg --python 3.12
    VIRTUAL_ENV=$PWD/.venv-seg uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    VIRTUAL_ENV=$PWD/.venv-seg uv pip install ultralytics opencv-python-headless pyyaml scipy

## Moving the arm without DobotStudio: `scripts/jog.py`

DobotStudio Pro is Windows-only (CRStudio: tablet). On this PC, run `python3 scripts/jog.py` in your own terminal:
right arm only, SpeedFactor 5 %, one bounded MovL+Sync per key press (<= 5 mm / 5 deg from a fresh pose reading),
enabling only after typing `enable`, never homes the arm. Keys: w/s a/d q/e = base +-X +-Y +-Z, i/k j/l u/o =
rotate about base X/Y/Z, 1-4 = step size, z = lift 10 mm, r/b/h = record pivot / blade / hand-eye point,
p = print pose, D = disable, x = quit. No ROS command server may run at the same time (it checks).

## Calibration, step by step (each command only READS the robot; you move it)

    python3 scripts/real_calibrate.py pivot --reset
    python3 scripts/real_calibrate.py pivot --record      # x 5-6: tip on ONE fixed point, tool tilted differently
    python3 scripts/real_calibrate.py pivot --solve       # tip offset; residual < ~0.5 mm
    python3 scripts/real_calibrate.py blade --record      # tool axis vertical, cutting edge along base +X
    python3 scripts/real_calibrate.py handeye --pick --n 6   # click 6 fixture points (window on the desktop)
    python3 scripts/real_calibrate.py handeye --record --point K   # tip on point K (see calib/handeye_points.jpg)
    python3 scripts/real_calibrate.py handeye --solve     # camera pose in the base; rms < ~2 mm

## Real robot: order of operations

    source /opt/ros/humble/setup.bash && export ROS_LOCALHOST_ONLY=1
    python3 scripts/real_cut.py --dry-run --click            # any time: perception + plan + preview only
    # once, with the arm enabled (jog with DobotStudio / hand guiding):
    python3 scripts/real_calibrate.py pivot                  # >= 5 orientations on one point
    python3 scripts/real_calibrate.py blade                  # tool vertical, edge along base +X
    python3 scripts/real_calibrate.py handeye --n 6          # click 6 fixture points, touch each
    # cut (right arm command server running, nothing else publishing to /nova2_right/move_pose_rpy):
    python3 scripts/real_cut.py --dry-run --click            # check real/runs/<stamp>/preview.jpg and the base-frame numbers
    python3 scripts/real_cut.py --click

Load cells are not used (no force sensing). For reference, `dissect/loadcells.py` decodes their stream;
channel 8 is very noisy (sd ~350 counts vs 25-100 for the others).
The da Vinci wrist is assumed held fixed during calibration and cutting (the knife orientation comes
from the Nova 2 alone); re-run pivot + blade if the instrument or its wrist angles change.

## Simulation

    python3 sim/run_sim_cut.py --p0 -20 -8 --p1 20 8          # live mesh (10x8x5), ~30 s
    python3 sim/run_sim_cut.py --p0 -20 -8 --p1 20 8 --full   # dataset mesh (19x16x8), slow

`teleop/live_sim.py` got three opt-in flags (without them nothing changes):
- `--autopilot <npz>`: the knife follows a planned trajectory instead of the console;
- `--cut-dir-window <s>`: the cutting rule estimates the blade's direction of motion over this window. The
  default 0.1 s with `MIN_TRAVEL` 0.3 mm means the blade must move >= 3 mm/s, so slow autonomous cuts
  (2-3 mm/s) were never cut (push computed as 0). `run_sim_cut.py` passes 0.5 s.
- `--geometric-cut`: the cutting rule ignores forces (no 0.8 N threshold): the edge cuts what it sweeps while
  moving within its plane. Needed anyway: with the force rule, a slow blade fully under the surface slips
  between the surface triangles (0 N contact) and the cut stopped ~60% along the line. `run_sim_cut.py` always
  uses it and reports no forces.
- Result 2026-12-03, full mesh, 5 mm deep, geometric cut (`sim/outputs/full_5mm_geom`): 62 faces, the cut opened
  from 0 to 42.4 mm of the 43.1 mm line; tip tracking <= 0.06 mm; ~53 min of compute for 47 s simulated.
Live mesh, 9 mm deep: the point compresses the foam ~3 N before piercing, then the blade drags at ~0.5 N in its
own cut. On the live mesh a 5 mm cut cannot open (node layers are 5.2 mm apart): use `--full` for 5 mm. The sim foam is still the 86 x 71 x 21 mm orange/cream sponge.

## Stereo re-check 2026-12-10

- Camera settings had reset (autofocus on): always run `scripts/set_camera_controls.sh` first.
- The pair had drifted again: 6.0 px epipolar error with the 12-03 file (16.6 px with the original); a further
  0.36 deg relative rotation (mostly yaw), and the left camera moved ~4.6 px (~0.1 deg) relative to the rig.
  Re-fitted (rotation only) from `captures/stereo_check_1210/` -> `calib/stereo_refined.yaml`, 0.42 px.
  Previous file kept as `calib/stereo_refined_20261203.yaml`. The mount is not fully rigid: hand-eye must be
  redone whenever the cameras move relative to the robot.
- `real_cut.py` now checks the calibration on every run (`dissect.stereo.epipolar_error`) and aborts above 1.5 px.
- New foam: grey top on white base, 47.3 x 33.6 x 28.4 mm. The dark-top rule fails on it; SAM 2 (`--seg sam`,
  default) segments it cleanly (0.6-0.8 s on the RTX 5090; weights in `models/sam2.1_b.pt`).
- Calibration status: stereo valid; pivot, blade and hand-eye NOT done yet (no `calib/robot.yaml`).

## Calibration with the live window (2026-12-10)

Two terminals on this PC (e-stop within reach, left arm disabled and clear):

    python3 scripts/drag_mode.py          # terminal 1: right arm compliant (hand-guiding); ENTER leaves drag mode
    python3 scripts/calibrate_gui.py      # terminal 2: live stereo view + step-by-step instructions on the video

- `drag_mode.py`: StartDrag/StopDrag on the dashboard. Enables only after you type `enable`, starts drag only after
  `drag`, always sends StopDrag on exit (ENTER, Ctrl+C, error). Payload is unmeasured: test for drift in free air first.
  `--arm left|both`, `--stop`. Alternative: `scripts/jog.py` (small motor-controlled steps).
- `calibrate_gui.py` only reads the arm. Steps: CHECK (stereo <= 1.5 px, robot readable) -> PIVOT (R x5-6, S) -> BLADE (R)
  -> PICK (both images frozen; per point click LEFT then the same feature in RIGHT; refined by `dissect.stereo.match_point`,
  works over the whole image incl. the corner screws) -> TOUCH (tip on each point, R; S solves camera -> base) -> VERIFY
  (cyan cross = calibrated tip, must sit on the real tip) -> FOAM (F: SAM 2 + stereo -> nominal foam pose) -> DONE.
  Recording averages 6 poses and refuses if the arm moved. Saves `calib/robot.yaml` and `calib/handeye_reference_left.png`.
- Why two clicks: automatic matching of a single click picked wrong depths at foam/hole edges (36-87 mm off on a grid
  test); with the right-image click the search is +-8 px around it and a click on another feature is refused.
- 2026-12-10 fix: EnableRobot got an empty dashboard reply while the calibration window was polling (the dashboard
  drops a connection under concurrent clients). `dissect/dobot.py` now retries reads and confirms state changes by the
  robot mode (`change_state`) instead of re-sending blindly; the window polls at 2 Hz.
- Drag-mode safety (`drag_mode.py`): leaving drag = StopDrag (motors hold) or, if that fails, DisableRobot (brakes hold).
  Done in-process on ENTER / Ctrl+C / TERM / HUP (terminal closed) / QUIT / exceptions, and by a separate watchdog
  process (own session) on a crash, `kill -9`, or a frozen script (heartbeat > 2 s). Tested with `--simulate` (nothing
  sent to the robot): all 6 exit paths end in "motors hold". Watchdog log: `real/drag_watchdog.log`.
- 2026-12-10 17:31: stereo invalid again (2.05 px): both cameras shifted vs the fixture since 16:45 (left 2.9 px, right
  1.2 px), during the hand-guiding session. Re-fitted -> 0.38 px (backup `calib/stereo_refined_20261210_1645.yaml`).
  The calibration window's CHECK step now has **C = re-fit** (3 live pairs -> refine_extrinsics.py -> reload -> re-check).
  The mount is NOT rigid: hand-eye stays valid only while the cameras don't move relative to the robot.
- 2026-12-10: calibration points = the SPONGE's 4 top corners (user's choice), not fixture screws. Pivot on one top
  corner (touch lightly), step 3 finds the 4 corners automatically (SAM 2 + stereo top-face rectangle; P re-detects),
  step 4 touches each corner once. Corner accuracy ~1-2 mm (rounded soft foam edges). The fit is local to the sponge,
  i.e. where the cut happens. Do not move the sponge between steps 3 and 4.

## Arm <-> sponge calibration by 2 corner touches (2026-12-10, user's method)

    python3 scripts/drag_mode.py [--arm left]          # terminal 1: hand-guiding
    python3 scripts/arm_sponge_calib.py --arm right    # terminal 2: touch corner A, then B (ENTER each)
    python3 scripts/arm_sponge_calib.py --arm left     # same corners A, B, same order
    python3 scripts/arm_sponge_calib.py --show

A and B = the two ends of one LONG edge of the sponge top. Tip = GetPose x CAD tip (Omar's FK note, wrist straight).
Sponge frame S = top-face centre, x along A->B, z up (= base z; corner heights must agree within 2 mm), side of the sponge
asked once. Gives T_base<-sponge per arm and T_right<-left = T_r<-S * inv(T_l<-S). Synthetic check (0.5 mm touch noise):
sponge 0.2-0.3 mm per arm; left-arm points near the sponge in the right frame ~1 mm (95 % 2 mm); the left base origin
1 m away ~9 mm (short 47 mm baseline). Result: calib/arm_sponge.yaml. No camera involved.

## Calibration result 2026-12-10 (touch corners + camera rectangle)

Robot side (`scripts/diag_corners.py`, `calib/diag_corners.yaml`): right tip on corner P + left tip on the diagonal
corner Q, then swapped; third corner touched by the right arm. Tip = GetPose x CAD tip (wrist straight).
- sponge top centre: right base (448.0, -529.1, 84.1) mm; left base (-483.4, -482.1, 79.1) mm
- right <- left base: (947.9, -64.2, 5.1) mm, -2.0 deg about z; arms agree at P/Q within 1.7 mm
- third corner fixes the mirror (+1); edges by the robot 48.1 x 33.8 mm, corner angle 86.3 deg
Camera side (`scripts/match_camera.py --sign 1`, `calib/camera_robot.yaml`): the camera's top-face rectangle (SAM 2 +
stereo, 46.5 x 33.7 mm) fitted to each arm's 4 corners: corner rms 0.27 mm (right), 1.18 mm (left). The 180-degree
twin is rejected by the image sides (right base on the image's right, left base on the image's left) and by the touch-based
right <- left (agreement 1.9 deg). Camera at (487, -398, 398) mm in the right base.
Re-checking camera <-> robot after the camera mount moves needs NO arm motion: re-run match_camera.py on a fresh image
(sponge not moved since the touches). If the sponge moves, the camera re-locates it (camera not moved).
Tools: scripts/scene3d.py (live interactive 3D, sofa venv), scripts/show_scene.py (2D), scripts/goto_corners.py and
scripts/identify_corners.py (motion, IK-checked; the right arm must be in the bent-elbow posture, |J3|, |J5| >= 15 deg).
- GUI (2026-12-10): `~/sofa/venv/bin/python scripts/scene3d.py` = live interactive 3D (left) + live left-camera image
  with both arms, their instrument tips and the sponge outline projected from the calibration (right). The overlay is a
  continuous calibration check: tips/outline off the real ones = the camera moved -> re-run match_camera.py --sign 1.
  First check: both projected tips landed on the real instrument tips, the outline on the sponge top.
- CUT in the GUI (2026-12-10, `dissect/cut_controller.py`): C (or CUT button) -> right-click A, B on the sponge (camera or
  3D) -> plan checked (chained controller IK, |J3|,|J5| >= 15 deg, joint jumps <= 20 deg, left gripper >= 50 mm, both arms
  mode 5) -> G = GO: 20 mm above A, 2 mm above, plunge 5 mm (2 %), straight cut to B (2 %), lift 20 mm; S/STOP button =
  ResetRobot; U = lift 20 mm; `--dry` = plan only. Orientation kept as is (blade direction not calibrated). In the
  bent-elbow teleop posture a test plan passes; in the hand-guided stretched posture it is refused (singular).
- 2026-12-10: GUI arms drawn from the official Dobot URDF meshes (`dissect/nova_urdf.py`, assets in
  sofa_twin_cluster/assets/dobot_nova2, FK identical to nova_fk) + drive box (184.5 mm, cross-section estimated) + shaft.
- IK check (user's question): the right arm at J3 -23 / J5 6 is NOT singular (controller + own IK solve 2 mm moves with
  <= 2.7 deg joint change; condition 72 vs 5 in the bent-elbow posture) but it is at the edge of reach: max straight lift
  11 mm, point A of a test cut out of reach. Cut checks now: controller IK chained (the real gate), |J5| >= 5, |J3| >= 8
  (lab limits), joint jumps <= 20 deg, approach height adaptive 20 -> 6 mm.
- da Vinci wrist control (2026-12-10): `dissect/davinci.py` (reuses the lab's DecoupleControl + orientation_kinematics:
  scales roll 0.282 / pitch 0.26 / yaw 0.35 deg per count, motor signs +1/-1/+1, centres 0 after the lab calibration;
  limits here roll +-90, pitch/yaw +-60; grasp preload kept; refuses if another program commands the boards).
  `dissect/instrument_fk.py` = Omar's flange -> tip chain (checked against the PDF eq. 38). GUI: three sliders (right
  wrist roll/pitch/yaw, move on release at 10 deg/s), WRIST 0 button, blade drawn in gold, status shows the blade angle
  from vertical; the cut uses the live wrist tip. Encoder -> PDF joint SIGNS NOT confirmed (config wrist_signs [1,1,1]):
  check by bending the wrist and comparing the gold overlay with the real blade in the camera panel.
- GO sequence (2026-12-10, dissect/cut_controller.py): lift (high enough for the wrist swing) -> wrist POINT DOWN
  (instrument_fk.point_down) -> CHECK pause (GO = continue / X = abort; needed because the wrist pitch/roll signs are not
  confirmed: wrong signs would leave the blade ~104 deg off) -> approach, plunge -> SAW to B (default 3 mm stroke,
  1.5 mm advance) -> lift. Options: --saw-stroke/--saw-step (0 = straight), --no-blade-down. Dry test: 37 steps, all
  IK-checked, blade 0.1 deg from vertical, pause and resume OK.
- Blade alignment (2026-12-10): the GO sequence now solves the full blade orientation (instrument_fk.align_blade): axis
  straight down AND the cutting edge (tip-frame axis config instrument_cad.blade_edge_axis, assumed +y4) facing A->B;
  if unreachable it cuts the same line B->A. Camera panel: cyan "edge" arrow = where the edge faces now. BLADE 90 deg
  button cycles the edge axis (+y4, +x4, -y4, -x4; saved). The 19:23 run confirmed the blade points down (wrist signs OK).
- Left-gripper assist (2026-12-10, dissect/assist.py, on by default; --no-assist turns it off): the left gripper grasps
  the foam 11-20 mm beside the cut line (jaws down, closing across the line, lab preload 20 closed / -75 open), holds
  it during the cut, then releases. Order: right lift to 40 mm + blade down -> CHECK blade -> left (joint move to the
  bent-elbow posture if stretched) wrist, open, approach, 3 mm into the foam, close, lift 2 mm -> CHECK grip -> cut ->
  left release. Collision: every step simulated with capsules (dissect/collision.py; tip 4 mm, shaft 5, box 45,
  links 55 mm radius); required gaps tip/wrist 3 mm, instrument parts 10 mm, links/box 30 mm. STOP resets both arms
  and holds both wrists (the grip stays). scripts/repose.py --arm left [--check-only]: standalone re-posture.
- Instrument boards after a power-cycle (2026-12-11): they come up with rotation LOCKED (no motor current, encoders
  frozen at 0) and ignore all position commands. dissect/davinci.Wrist.start() now sends unlock_rotation (0x1000|id)
  to both boards, as the lab's calibration.py does. Encoder zero = the pose at power-on (check the instruments are
  straight on the camera after a power-cycle).
- Sponge measured at GUI start (2026-12-11, dissect/sponge_detect.py): stereo pair -> SAM 2 prompted with 5 points
  inside the last sponge -> instruments masked out from the live arm/wrist poses -> RANSAC top plane + rectangle
  (dissect/foam.py) -> calib/sponge_top.yaml (right base). The controller and both GUI panels use it; the touched corners
  are only the fallback. DETECT SPONGE button / D key re-measures while running; --no-detect skips it at start.
- Plunge-force test (2026-12-11, scripts/plunge_force.py): the knife goes straight down in ONE constant-speed MovL
  (SpeedL scaled from an air test; default 2 mm/s, 15 mm, capped at sponge height - 5 mm) while the rig load cells
  (ESP32, 8 channels, 10 Hz; raw counts, not yet calibrated) and the arm's 30004 stream (125 Hz) are logged.
  --live shows the chart, --record saves it as MP4. Output real/force_tests/<time>/ (log.csv, plot.png,
  summary.txt). Five runs: contact exactly at the camera-measured top; loading to 7-11 mm, then a punch-through drop
  (-50 %) or a plateau. Load-cell sign/size depend on the position (bending bars): calibrate with a known mass.
  media/plunge_force_live.mp4: live chart of run 5. The Nova's own TCP-force estimate shows no signal.
