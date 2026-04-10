#!/bin/bash
# Usage: ./build_docker_hy.sh [user|root]
set -e

user=${1:-root}
echo "Chosen build mode=$user"

if [ "$user" = "root" ]; then
  docker build \
    -f Dockerfile_hy.dev \
    --build-arg MODE=root \
    -t human-robot-gym/${user}:v1 .
elif [ "$user" = "user" ]; then
  docker build \
    -f Dockerfile_hy.dev \
    --build-arg MODE=user \
    --build-arg USER_UID=$(id -u) \
    --build-arg USER_GID=$(id -g) \
    --build-arg USERNAME=$USER \
    -t human-robot-gym/${user}:v1 .
else
  echo "Unknown mode. Use 'user' or 'root'."
  exit 1
fi