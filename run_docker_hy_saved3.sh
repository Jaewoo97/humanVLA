#! /bin/bash
# Usage:
#   ./run_docker_hy.sh [root|user] [gui|none] [container_name] [image(optional)]
#   ex) ./run_docker_hy.sh user none lerobot_hrg
set -e

TTY_ARGS=(-i)
if [ -t 0 ]; then
  TTY_ARGS+=(-t)
fi

user=${1:-root}
echo "Chosen user mode=$user"
gui=${2:-none}
echo "Chosen gui mode=$gui"
name=${3:-lerobot_hrg}
echo "Chosen container name=$name"

# 기본 이미지는 v1 (CUDA 12.2 기반)
IMAGE_DEFAULT="human-robot-gym/$user:v1"
IMAGE="${4:-$IMAGE_DEFAULT}"
echo "Chosen image=$IMAGE"

HOST_VLA="/mnt/hoyong4"
CONT_VLA="/mnt/hoyong4"
HOST_PWD="$(pwd)"
MUJOCO_HOST="/home/$USER/.mujoco"
MUJOCO_CONT="/home/.mujoco"

MOUNTS=()
MOUNTS+=( --mount type=bind,src="$HOST_PWD",dst=/home/human-robot-gym )
if [ -d "$MUJOCO_HOST" ]; then
  MOUNTS+=( --mount type=bind,src="$MUJOCO_HOST",dst="$MUJOCO_CONT" )
fi
if [ -d "$HOST_VLA" ]; then
  echo "Mounting $HOST_VLA -> $CONT_VLA"
  MOUNTS+=( --mount type=bind,src="$HOST_VLA",dst="$CONT_VLA" )
else
  echo "Warning: $HOST_VLA not found, skipping VLA mount."
fi

ENVS=(
  -e EIGEN3_INCLUDE_DIR=/usr/local/include/eigen3
  -e NVIDIA_VISIBLE_DEVICES=all
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,video
  -e PYTHONPATH=/mnt/hoyong4/vla/human-robot-gym-yyh:/home/human-robot-gym:/mnt/hoyong4/vla/lerobot/src:$PYTHONPATH
  -e MUJOCO_PY_MUJOCO_PATH=/home/.mujoco/mujoco210
  -e LD_LIBRARY_PATH=/opt/conda/envs/hrgym/lib:/home/.mujoco/mujoco210/bin:/usr/lib/nvidia:$LD_LIBRARY_PATH
  -e LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libGLEW.so
)

OPTS=(
  --gpus all
  --net host
  --privileged
  --runtime nvidia
  --ipc=host
)

# 같은 이름 컨테이너 있으면 정리
if docker ps -a --format '{{.Names}}' | grep -q "^${name}\$"; then
  echo "Container ${name} exists. Removing..."
  docker rm -f "${name}" >/dev/null 2>&1 || true
fi

if [ "$gui" = "gui" ]; then
  XAUTH=/tmp/.docker.xauth
  echo "Preparing Xauthority data..."
  xauth_list=$(xauth nlist :0 | tail -n 1 | sed -e 's/^..../ffff/')
  if [ ! -f "$XAUTH" ]; then
    if [ -n "$xauth_list" ]; then
      echo "$xauth_list" | xauth -f "$XAUTH" nmerge -
    else
      touch "$XAUTH"
    fi
    chmod a+r "$XAUTH"
  fi
  GUI_ENVS=( -e DISPLAY=$DISPLAY -e QT_X11_NO_MITSHM=1 -e XAUTHORITY=$XAUTH )
  GUI_MOUNTS=( --mount type=bind,src=/tmp/.X11-unix,dst=/tmp/.X11-unix --mount type=bind,src="$XAUTH",dst="$XAUTH" )

  if [ "$user" = "root" ]; then
    docker run "${TTY_ARGS[@]}" --name "$name" \
      "${ENVS[@]}" "${GUI_ENVS[@]}" "${MOUNTS[@]}" "${GUI_MOUNTS[@]}" "${OPTS[@]}" \
      "$IMAGE" /bin/bash
  else
    docker run "${TTY_ARGS[@]}" --name "$name" --user "$(id -u):$(id -g)" \
      "${ENVS[@]}" "${GUI_ENVS[@]}" "${MOUNTS[@]}" "${GUI_MOUNTS[@]}" "${OPTS[@]}" \
      "$IMAGE" /bin/bash
  fi

else
  # Headless (EGL)
  ENVS+=( -e MUJOCO_GL=egl -e MUJOCO_EGL_DEVICE_ID=0 -e DISPLAY= )

  if [ "$user" = "root" ]; then
    docker run "${TTY_ARGS[@]}" --name "$name" \
      "${ENVS[@]}" "${MOUNTS[@]}" "${OPTS[@]}" \
      "$IMAGE" /bin/bash
  else
    docker run "${TTY_ARGS[@]}" --name "$name" --user "$(id -u):$(id -g)" \
      "${ENVS[@]}" "${MOUNTS[@]}" "${OPTS[@]}" \
      "$IMAGE" /bin/bash
  fi
fi
