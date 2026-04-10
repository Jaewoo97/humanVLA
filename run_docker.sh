#! /bin/bash
# Run this file either with ./build_docker.sh user or ./build_docker.sh root. 
# User mode will create a user in docker so that the files you create are not made by root.
# Root mode creates a "classic" root user in docker.
# Currently, only root allows building safety_shield_py properly. Sorry.
# You can add the argument gui to allow graphical output.
# 
# If not working, first do: sudo rm -rf /tmp/.docker.xauth
# It still not working, try running the script as root.
user=${1:-root}
echo "Chosen user mode"=$user
gui=${2:-none}
echo "Chosen user mode"=$gui

if [ "$gui" = "gui" ]
then
    XAUTH=/tmp/.docker.xauth

    echo "Preparing Xauthority data..."
    xauth_list=$(xauth nlist :0 | tail -n 1 | sed -e 's/^..../ffff/')
    if [ ! -f $XAUTH ]; then
        if [ ! -z "$xauth_list" ]; then
            echo $xauth_list | xauth -f $XAUTH nmerge -
        else
            touch $XAUTH
        fi
        chmod a+r $XAUTH
    fi

    echo "Done."
    echo ""
    echo "Verifying file contents:"
    file $XAUTH
    echo "--> It should say \"X11 Xauthority data\"."
    echo ""
    echo "Permissions:"
    ls -FAlh $XAUTH
    echo ""
    echo "Running docker..."

    if [ "$user" = "root" ]
    then
    docker run -it \
        --env="EIGEN3_INCLUDE_DIR=/usr/local/include/eigen3" \
        --gpus=all \
        --env="DISPLAY=$DISPLAY" \
        --env="QT_X11_NO_MITSHM=1" \
        --volume="/tmp/.X11-unix:/tmp/.X11-unix:rw" \
        --env="XAUTHORITY=$XAUTH" \
        --volume="$XAUTH:$XAUTH" \
        --volume="$(pwd):/home/human-robot-gym/" \
        --volume="/home/$USER/.mujoco/:/home/.mujoco/" \
        --net=host \
        --privileged \
        --runtime=nvidia \
        human-robot-gym/$USER:v1 \
        bash -c "pip install pin==2.7.0 && apt-get update -y && apt-get install -y libglew-dev && export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libGLEW.so && bash" \
        -e NVIDIA_VISIBLE_DEVICES=all \
        -e LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libGLEW.so \
        -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
        -e LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
    elif [ "$user" = "user" ]
    then
    docker run -it \
        --env="EIGEN3_INCLUDE_DIR=/usr/local/include/eigen3" \
        --user "$(id -u):$(id -g)" \
        --gpus=all \
        --env="DISPLAY=$DISPLAY" \
        --env="QT_X11_NO_MITSHM=1" \
        --volume="/tmp/.X11-unix:/tmp/.X11-unix:rw" \
        --env="XAUTHORITY=$XAUTH" \
        --volume="$XAUTH:$XAUTH" \
        --volume="$(pwd):/home/$USER/human-robot-gym/" \
        --volume="/home/$USER/.mujoco/:/home/$USER/.mujoco/" \
        --net=host \
        --privileged \
        --runtime=nvidia \
        --entrypoint bash \
        human-robot-gym/$USER:v1 \
        bash -c "pip install pin==2.7.0 && apt-get update -y && apt-get install -y libglew-dev && export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libGLEW.so && bash"
    else
    echo "User mode unkown. Please choose user, root, or leave it out for default user"
    fi
else
    if [ "$user" = "root" ]
    then
        docker run -it \
            --env="EIGEN3_INCLUDE_DIR=/usr/local/include/eigen3" \
            --gpus=all \
            --volume="$(pwd):/home/human-robot-gym/" \
            --volume="/home/$USER/.mujoco/:/home/.mujoco/" \
            --net=host \
            --privileged \
            --runtime=nvidia \
            human-robot-gym/$USER:v1 \
        bash -c "pip install pin==2.7.0 && apt-get update -y && apt-get install -y libglew-dev && export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libGLEW.so && bash"
    elif [ "$user" = "user" ]
    then
        docker run -it \
            --env="EIGEN3_INCLUDE_DIR=/usr/local/include/eigen3" \
            --user "$(id -u):$(id -g)" \
            --gpus=all \
            --volume="$(pwd):/home/$USER/human-robot-gym/" \
            --volume="/home/$USER/.mujoco/:/home/$USER/.mujoco/" \
            --net=host \
            --privileged \
            --runtime=nvidia \
            --entrypoint bash \
            human-robot-gym/$USER:v1 \
        bash -c "pip install pin==2.7.0 && apt-get update -y && apt-get install -y libglew-dev && export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libGLEW.so && bash"
    else
        echo "User mode unkown. Please choose user, root, or leave it out for default user"
    fi
fi



