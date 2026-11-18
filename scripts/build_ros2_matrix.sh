#!/usr/bin/env bash
set -euo pipefail

# Build isolated robot containers against any desired ROS 2 distribution combination.
# Usage:
#   ./scripts/build_ros2_matrix.sh [TRACER_ROS_DISTRO] [GO1_ROS_DISTRO]
# Examples:
#   ./scripts/build_ros2_matrix.sh jazzy humble
#   ./scripts/build_ros2_matrix.sh kilted jazzy
#   ./scripts/build_ros2_matrix.sh humble humble

TRACER_DISTRO="${1:-jazzy}"
GO1_DISTRO="${2:-humble}"

echo "==> Building isolated Tracer 1.0 AMR container [ROS_DISTRO=${TRACER_DISTRO}]"
docker build \
  --build-arg ROS_DISTRO="${TRACER_DISTRO}" \
  -f docker/Dockerfile.tracer \
  -t "warehouse/tracer-amr:${TRACER_DISTRO}" .

echo "==> Building isolated Unitree Go1 container [ROS_DISTRO=${GO1_DISTRO}]"
docker build \
  --build-arg ROS_DISTRO="${GO1_DISTRO}" \
  -f docker/Dockerfile.go1 \
  -t "warehouse/unitree-go1:${GO1_DISTRO}" .

echo "==> Building Physical AI Agent + MCP + Safety Verifier container"
docker build \
  -f docker/Dockerfile.agent \
  -t "warehouse/physical-ai-agent:latest" .

echo "Done! Launch with:"
echo "  TRACER_ROS_DISTRO=${TRACER_DISTRO} GO1_ROS_DISTRO=${GO1_DISTRO} docker compose -f docker/docker-compose.yml up"
