#!/usr/bin/env bash
# usage: ./record.sh <dataset_name> [num_episodes] [extra lerobot-record flags...]
set -euo pipefail

NAME=${1:?usage: ./record.sh <dataset_name> [num_episodes]}
EPISODES=${2:-50}
shift $(( $# >= 2 ? 2 : $# ))

lerobot-record \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=dave_follower \
  --robot.cameras="{world: {type: opencv, index_or_path: /dev/v4l/by-id/usb-046d_081b_040E8270-video-index0, width: 640, height: 480, fps: 30, fourcc: MJPG, warmup_s: 3}}" \
  --teleop.type=so101_leader \
  --teleop.port=/dev/ttyACM1 \
  --teleop.id=dave_leader \
  --display_data=false \
  --dataset.repo_id=colin/"$NAME" \
  --dataset.single_task="Pick up the cube and place it in the cup" \
  --dataset.num_episodes="$EPISODES" \
  --dataset.episode_time_s=20 \
  --dataset.reset_time_s=10 \
  --dataset.fps=30 \
  --dataset.push_to_hub=false \
  "$@"
