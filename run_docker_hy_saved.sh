#! /bin/bash
# Usage: ./run_docker.sh [root|user] [gui|none] [container_name]
set -e

user=${1:-root}
echo "Chosen user mode=$user"
gui=${2:-none}
echo "Chosen gui mode=$gui"
name=${3:-lerobot_hrg}
echo "Chosen container name=$name"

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
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
  -e PYTHONPATH=/mnt/hoyong4/vla/lerobot/src:$PYTHONPATH
)

OPTS=(
  --gpus all
  --net host
  --privileged
  --runtime nvidia
)

IMAGE="human-robot-gym/$user:v1"

if [ "$gui" = "gui" ]; then
  # (GUI 경로는 그대로 두되 LD_PRELOAD/LD_LIBRARY_PATH는 빼둡니다)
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
    docker run -it --name "$name" \
      "${ENVS[@]}" "${GUI_ENVS[@]}" "${MOUNTS[@]}" "${GUI_MOUNTS[@]}" "${OPTS[@]}" \
      "$IMAGE" \
      bash -lc "apt-get update -y && apt-get install -y libglew-dev && export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libGLEW.so && bash"
  else
    docker run -it --name "$name" --user "$(id -u):$(id -g)" \
      "${ENVS[@]}" "${GUI_ENVS[@]}" "${MOUNTS[@]}" "${GUI_MOUNTS[@]}" "${OPTS[@]}" \
      --entrypoint bash "$IMAGE" \
      -lc "apt-get update -y && apt-get install -y libglew-dev && export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libGLEW.so && bash"
  fi

else
  # Headless (EGL)
  ENVS+=( -e MUJOCO_GL=egl -e MUJOCO_EGL_DEVICE_ID=0 -e DISPLAY= )

  if [ "$user" = "root" ]; then
    docker run -it --name "$name" \
      "${ENVS[@]}" "${MOUNTS[@]}" "${OPTS[@]}" \
      "$IMAGE" \
      bash -lc "apt-get update -y && apt-get install -y libglew-dev && export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libGLEW.so && bash"
  else
    docker run -it --name "$name" --user "$(id -u):$(id -g)" \
      "${ENVS[@]}" "${MOUNTS[@]}" "${OPTS[@]}" \
      --entrypoint bash "$IMAGE" \
      -lc "apt-get update -y && apt-get install -y libglew-dev && export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libGLEW.so && bash"
  fi
fi
