#!/usr/bin/env python3
"""

Command I ran for this file:

python record_keyboard.py \
  --repo-id colin/so101_marker_pick_place \
  --task "Pick up the marker and place it in the cup" \
  --top-cam 0

  
Keyboard end-effector teleop + LeRobot dataset recording for the SO-101.

Example:
  python record_keyboard.py --repo-id colin/so101_marker_pick_place \
      --task "Pick up the marker and place it in the cup" \
      --top-cam 0 --wrist-cam 1

Keys (hold to move; terminal key-repeat does the rest)
  Arrow Up / Down     tip up / down        (base-frame z)
  Arrow Left / Right  tip left / right     (base-frame y)
  w / s               tip forward / back   (base-frame x)
  q / e               wrist flex  -/+
  a / d               wrist roll  -/+
  z / x               gripper close / open   (verify direction on your arm!)
  r                   start recording an episode
  k                   stop recording and KEEP (saves the episode)
  b                   stop recording and BIN it (discards the episode)
  h                   go back to the home pose (only while not recording)
  Ctrl-C              quit (an in-progress episode is discarded)

Notes
  * Everything is in degrees (use_degrees=True) so the URDF kinematics match.
    Datasets recorded this way are NOT compatible with leader-arm datasets
    recorded in the default normalized units.
  * The camera names ("top", "wrist") become feature keys. Use the same
    cameras at training and deployment time.
  * Written against the lerobot 0.4-style API. If an import or signature
    fails, compare with lerobot/scripts/lerobot_record.py in your install.
"""
import argparse
import os
import select
import shutil
import sys
import termios
import time
import tty
from pathlib import Path

import numpy as np

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import HF_LEROBOT_HOME
from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features
from lerobot.model.kinematics import RobotKinematics  # pip install placo
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

# --------------------------------------------------------------------------
# Args
# --------------------------------------------------------------------------
p = argparse.ArgumentParser()
p.add_argument("--repo-id", required=True, help="e.g. colin/so101_marker_pick_place")
p.add_argument("--task", required=True, help="language instruction stored with every frame")
p.add_argument("--port", default="/dev/ttyACM0")
p.add_argument("--robot-id", default="dave_arm", help="selects the calibration file")
p.add_argument("--urdf", default="/home/colin/SO-ARM100/Simulation/SO101/so101_new_calib.urdf")
p.add_argument("--top-cam", default="0", help="index or /dev/videoN; 'none' to disable")
p.add_argument("--wrist-cam", default=None, help="index or /dev/videoN")
p.add_argument("--fps", type=int, default=30)
p.add_argument("--speed", type=float, default=0.10, help="tip speed in m/s (slower = cleaner grasps)")
p.add_argument("--resume", action="store_true", help="append to an existing local dataset instead of replacing it")
p.add_argument("--push", action="store_true", help="push_to_hub() when quitting")
args = p.parse_args()

HZ = args.fps
HOLD = 0.12        # seconds a key counts as "down" after its last event
LEAD_DEG = 12.0    # max distance the commanded pose may run ahead of the real arm
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
HOME_OVERRIDE = {}  # e.g. {"wrist_flex": 0, "wrist_roll": 0, "gripper": 50}; empty = pose at launch

# --------------------------------------------------------------------------
# Robot + cameras
# --------------------------------------------------------------------------
def cam_cfg(src):
    src = int(src) if str(src).isdigit() else src
    cam = OpenCVCameraConfig(index_or_path=0, width=640, height=480, fps=HZ, fourcc="MJPG")
    return cam

cameras = {}
if args.top_cam and args.top_cam.lower() != "none":
    cameras["top"] = cam_cfg(args.top_cam)
if args.wrist_cam:
    cameras["wrist"] = cam_cfg(args.wrist_cam)

config = SO101FollowerConfig(port=args.port, id=args.robot_id,
                             max_relative_target=5.0, use_degrees=True,
                             cameras=cameras)
robot = SO101Follower(config)
robot.connect()

kin = RobotKinematics(urdf_path=args.urdf, target_frame_name="gripper_frame_link",
                      joint_names=JOINTS[:5])

# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
features = {
    **hw_to_dataset_features(robot.action_features, "action", use_video=True),
    **hw_to_dataset_features(robot.observation_features, "observation", use_video=True),
}
n_threads = 4 * max(len(cameras), 1)
if args.resume:
    dataset = LeRobotDataset(args.repo_id)
    if cameras:
        dataset.start_image_writer(num_processes=0, num_threads=n_threads)
else:
    dataset_root = HF_LEROBOT_HOME / args.repo_id
    resolved_root = dataset_root.resolve()
    cache_root = HF_LEROBOT_HOME.resolve()
    if resolved_root == cache_root or not resolved_root.is_relative_to(cache_root):
        raise ValueError(f"Dataset path must be inside {cache_root}: {dataset_root}")
    if dataset_root.is_symlink():
        raise ValueError(f"Refusing to replace dataset path because it is a symlink: {dataset_root}")
    if dataset_root.exists():
        print(f"Replacing existing local dataset at {dataset_root} (use --resume to append instead).")
        if dataset_root.is_dir():
            shutil.rmtree(dataset_root)
        else:
            dataset_root.unlink()
    dataset = LeRobotDataset.create(args.repo_id, HZ, robot_type=robot.name,
                                    features=features, use_videos=True,
                                    image_writer_threads=n_threads)

# --------------------------------------------------------------------------
# State / kinematics
# --------------------------------------------------------------------------
def read_state(obs):
    return np.array([obs[f"{j}.pos"] for j in JOINTS], dtype=float)

def fk(q5):
    return kin.forward_kinematics(q5)[:3, 3]

def ik_step(q5, dx, lam=0.02, max_deg=3.0, eps_deg=0.5):
    """Damped least-squares: change in the first 3 joints (deg) that moves the tip by dx (m).
    q5 = [pan, lift, elbow, wrist_flex, wrist_roll] in degrees; the last two are held fixed."""
    base = fk(q5)
    J = np.zeros((3, 3))
    for i in range(3):
        d = q5.copy()
        d[i] += eps_deg
        J[:, i] = (fk(d) - base) / np.radians(eps_deg)
    dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(3), dx)
    return np.clip(np.degrees(dq), -max_deg, max_deg)

state = read_state(robot.get_observation())
HOME = state.copy()
for name, val in HOME_OVERRIDE.items():
    HOME[JOINTS.index(name)] = val
cmd = state.copy()   # commanded joint targets, degrees (gripper 0-100)

def go_home():
    for _ in range(300):
        robot.send_action({f"{j}.pos": float(HOME[i]) for i, j in enumerate(JOINTS)})
        s = read_state(robot.get_observation())
        if np.max(np.abs(s - HOME)) < 1.5:
            break
        time.sleep(1 / HZ)
    cmd[:] = read_state(robot.get_observation())

# --------------------------------------------------------------------------
# Keyboard
# --------------------------------------------------------------------------
UP, DOWN, RIGHT, LEFT = "\x1b[A", "\x1b[B", "\x1b[C", "\x1b[D"
EE_KEYS = {  # base frame: x forward, y left, z up. Flip a sign if an axis feels backwards.
    UP:    np.array([0, 0, +1.0]),
    DOWN:  np.array([0, 0, -1.0]),
    LEFT:  np.array([0, +1.0, 0]),
    RIGHT: np.array([0, -1.0, 0]),
    "w":   np.array([+1.0, 0, 0]),
    "s":   np.array([-1.0, 0, 0]),
}
JOINT_KEYS = {  # key -> (index into JOINTS, direction)
    "q": (3, -1), "e": (3, +1),   # wrist flex
    "a": (4, -1), "d": (4, +1),   # wrist roll
    "z": (5, -1), "x": (5, +1),   # gripper
}
JOINT_RATE = {3: 45.0, 4: 60.0, 5: 80.0}   # deg/s (gripper: units/s)

fd = sys.stdin.fileno()
last_seen = {}

def read_keys():
    keys = []
    while select.select([sys.stdin], [], [], 0)[0]:
        buf = os.read(fd, 64).decode(errors="ignore")
        i = 0
        while i < len(buf):
            if buf.startswith("\x1b[", i) and i + 2 < len(buf):
                keys.append(buf[i:i + 3])
                i += 3
            else:
                keys.append(buf[i])
                i += 1
    return keys

# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------
print(__doc__)
print(f"Cameras: {list(cameras) or 'none'} | task: {args.task!r} | {dataset.num_episodes} episodes already in dataset\n")

old_tty = termios.tcgetattr(fd)
recording = False
n_frames = 0
last_print = 0.0
period = 1.0 / HZ

try:
    tty.setcbreak(fd)
    while True:
        t0 = time.perf_counter()
        now = time.time()

        # ---- keys
        for k in read_keys():
            if len(k) == 1:
                k = k.lower()
            if k == "\x03":
                raise KeyboardInterrupt
            if k == "r" and not recording:
                recording, n_frames = True, 0
            elif k == "k" and recording:
                recording = False
                if n_frames > 0:
                    print("\r\nsaving episode...", flush=True)
                    dataset.save_episode()
                    termios.tcflush(fd, termios.TCIFLUSH)  # drop key-repeats queued while saving
            elif k == "b" and recording:
                recording = False
                dataset.clear_episode_buffer()
            elif k == "h" and not recording:
                go_home()
            else:
                last_seen[k] = now

        def down(key):
            return now - last_seen.get(key, 0.0) < HOLD

        # ---- observe, and keep the command from running far ahead of the real arm
        obs = robot.get_observation()
        s = read_state(obs)
        cmd[:5] = s[:5] + np.clip(cmd[:5] - s[:5], -LEAD_DEG, LEAD_DEG)

        # ---- tip motion via IK
        v = np.zeros(3)
        for key, d in EE_KEYS.items():
            if down(key):
                v += d
        if np.any(v):
            dx = v / np.linalg.norm(v) * args.speed / HZ
            cmd[:3] += ik_step(cmd[:5], dx)

        # ---- joint-space keys (wrist flex, wrist roll, gripper)
        for key, (idx, sign) in JOINT_KEYS.items():
            if down(key):
                cmd[idx] += sign * JOINT_RATE[idx] / HZ
        cmd[5] = np.clip(cmd[5], 0.0, 100.0)

        # ---- act, then record (observation from before the action, like lerobot-record)
        action = {f"{j}.pos": float(cmd[i]) for i, j in enumerate(JOINTS)}
        sent = robot.send_action(action)
        if recording:
            frame = {
                **build_dataset_frame(dataset.features, obs, prefix="observation"),
                **build_dataset_frame(dataset.features, sent, prefix="action"),
                "task": args.task,
            }
            dataset.add_frame(frame)
            n_frames += 1

        # ---- status line
        if now - last_print > 0.25:
            tag = f"REC {n_frames / HZ:5.1f}s" if recording else "idle     "
            print(f"\r[{tag}] episodes saved: {dataset.num_episodes:3d}   ", end="", flush=True)
            last_print = now

        time.sleep(max(0.0, period - (time.perf_counter() - t0)))

except KeyboardInterrupt:
    print("\nquitting...")
finally:
    termios.tcsetattr(fd, termios.TCSADRAIN, old_tty)
    try:
        if recording:
            dataset.clear_episode_buffer()
        if hasattr(dataset, "finalize"):
            dataset.finalize()
        if args.push and dataset.num_episodes > 0:
            dataset.push_to_hub()
    finally:
        robot.disconnect()