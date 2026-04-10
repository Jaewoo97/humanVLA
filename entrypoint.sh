#!/usr/bin/env bash
# 목적:
# - conda hrgym 활성화
# - sara-shield 트리 전체 CMakeLists.txt 최소 버전 상향(3.16)
# - 트리 전체의 python3.X 하드코딩을 현재 파이썬 주버전.부버전으로 치환
# - setup.py 내 CMake 파라미터(파이썬 include/lib) 안전 치환
# - CMake에 정답 경로 강제 주입(CMAKE_ARGS, 환경변수)
# - HRG를 --no-deps로 설치
# - 필수 러닝타임 의존성(핀 등) 재고정

set -euo pipefail

# --- conda 활성화 ---
set +u
source /opt/conda/etc/profile.d/conda.sh
set -u
conda activate hrgym
CONDA_PREFIX=${CONDA_PREFIX:-"/opt/conda/envs/hrgym"}
PY_BIN="${CONDA_PREFIX}/bin/python"
PIP_BIN="${CONDA_PREFIX}/bin/pip"
if [ "$(id -u)" -eq 0 ]; then
  SUDO=""
else
  SUDO="sudo -E"
fi

# --- 파이썬 버전/경로 계산 ---
PY_MAJMIN="$(python - <<'PY'
import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")
PY
)"
PY_INC="$(python - <<'PY'
import sysconfig; print(sysconfig.get_paths()["include"])
PY
)"
PY_LIB="$(python - <<'PY'
import sysconfig, os
libdir = sysconfig.get_config_var("LIBDIR") or ""
lib    = sysconfig.get_config_var("LDLIBRARY") or ""
p = os.path.join(libdir, lib) if libdir and lib else ""
# 선호: .so, 폴백: 계산된 경로
cand = [os.path.join(libdir, f) for f in (f"libpython{__import__('sys').version_info.major}.{__import__('sys').version_info.minor}.so",
                                          f"libpython{__import__('sys').version_info.major}.{__import__('sys').version_info.minor}m.so")]
print(next((c for c in cand if os.path.isfile(c)), p))
PY
)"

# --- sara-shield 패치 & 빌드 ---
SHIELD_DIR="/tmp/human-robot-gym/human_robot_gym/controllers/failsafe_controller/sara-shield"
if [ -d "$SHIELD_DIR" ]; then
  cd "$SHIELD_DIR"
  rm -rf build safety_shield/build || true

  # 1) 트리 전체 CMake 최소 버전 3.16으로 재귀 패치
  while IFS= read -r -d '' cml; do
    if grep -Eq '^[[:space:]]*cmake_minimum_required' "$cml"; then
      sed -E -i 's/^[[:space:]]*cmake_minimum_required\(.*\)/cmake_minimum_required(VERSION 3.16)/' "$cml"
    else
      sed -i '1i cmake_minimum_required(VERSION 3.16)' "$cml"
    fi
  done < <(find "$SHIELD_DIR" -type f -name CMakeLists.txt -print0)

  # 2) 트리 전체 파일에서 python3.X 하드코딩을 현재 버전으로 치환
  #    예: python3.8 -> python3.10
  find "$SHIELD_DIR" -type f -print0 \
    | xargs -0 sed -E -i "s/python3\.[0-9]+/python${PY_MAJMIN}/g"

  # 3) setup.py 내 CMake 인자 정확화(포맷까지 고정)
  if [ -f "setup.py" ]; then
    sed -E -i "s|-DPYTHON_INCLUDE_DIR(:[^=]+)?=[^'\" ]+|-DPYTHON_INCLUDE_DIR:PATH=${PY_INC}|g" setup.py
    sed -E -i "s|-DPYTHON_LIBRARY(:[^=]+)?=[^'\" ]+|-DPYTHON_LIBRARY:FILEPATH=${PY_LIB}|g" setup.py
  fi

  # 4) CMake 강제 오버라이드(마지막 승리하도록 전역 인자/환경변수 주입)
  export CMAKE_ARGS="${CMAKE_ARGS:-} -DPYTHON_INCLUDE_DIR:PATH=${PY_INC} -DPYTHON_LIBRARY:FILEPATH=${PY_LIB} -DPYTHON_EXECUTABLE:FILEPATH=$(which python)"
  export PYTHON_INCLUDE_DIR="${PY_INC}"
  export PYTHON_LIBRARY="${PY_LIB}"

  # 5) 빌드
  ${SUDO} "${PY_BIN}" setup.py install
else
  echo "WARN: $SHIELD_DIR not found. Skipping safety_shield build."
fi

# --- HRG editable 설치 (이미 의존성은 도커 레이어에서 맞춤) ---
HRG_ROOT="/tmp/human-robot-gym"
if [ -d "$HRG_ROOT" ]; then
  cd "$HRG_ROOT"
  # 구버전 고정들 방어적으로 완화
  if [ -f "setup.py" ]; then
    sed -i 's/robosuite==1\.3\.[0-9]/robosuite==1.4.0/g' setup.py || true
    sed -i '/mujoco_py==2\.1\.2\.14/d' setup.py || true
    sed -i '/gym==0\.21\.0/d' setup.py || true
  fi
  if [ -f "requirements.txt" ]; then
    sed -i 's/robosuite==1\.3\.[0-9]/robosuite==1.4.0/g' requirements.txt || true
    sed -i '/mujoco_py==2\.1\.2\.14/d' requirements.txt || true
    sed -i '/gym==0\.21\.0/d' requirements.txt || true
  fi
  ${SUDO} "${PIP_BIN}" install --no-deps -e .
else
  echo "ERROR: HRG root not found at $HRG_ROOT"
  exit 1
fi

# --- 필수 런타임 의존성 재보정 ---
${SUDO} "${PIP_BIN}" install -q --no-cache-dir --upgrade \
  'cmeel-boost==1.83.0' \
  'cmeel-urdfdom==3.1.1.1' \
  'cmeel-urdfdom-headers==1.1.2' \
  'eigenpy==3.5.1' \
  'pin==2.7.0' \
  'hpp-fcl==2.3.7' \
  'bvh==0.3' \
  'pybullet>=3.2.1' \
  'numpy==1.26.4'

${SUDO} -E "${PIP_BIN}" install -U 'pin==2.7.0' 'hpp-fcl==2.4.4'

# 최종 커맨드 실행
exec "$@"


# !/usr/bin/env bash
# 목적:
# - conda hrgym 활성화
# - sara-shield 트리 전체 CMakeLists.txt 최소 버전 상향(3.16)
# - 트리 전체의 python3.X 하드코딩을 현재 파이썬 주버전.부버전으로 치환
# - setup.py 내 CMake 파라미터(파이썬 include/lib) 안전 치환
# - CMake에 정답 경로 강제 주입(CMAKE_ARGS, 환경변수)
# - HRG를 --no-deps로 설치
# - 필수 러닝타임 의존성(핀 등) 재고정

# set -euo pipefail

# # --- conda 활성화 ---
# set +u
# source /opt/conda/etc/profile.d/conda.sh
# set -u
# conda activate hrgym
# CONDA_PREFIX=${CONDA_PREFIX:-"/opt/conda/envs/hrgym"}
# PY_BIN="${CONDA_PREFIX}/bin/python"
# PIP_BIN="${CONDA_PREFIX}/bin/pip"
# if [ "$(id -u)" -eq 0 ]; then
#   SUDO=""
# else
#   SUDO="sudo -E"
# fi

# # --- 파이썬 버전/경로 계산 (one-liners: no here-docs) ---
# PY_MAJMIN="$("${PY_BIN}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
# PY_INC="$("${PY_BIN}" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"
# PY_LIB="$("${PY_BIN}" -c 'import sysconfig, os, sys
# libdir = sysconfig.get_config_var("LIBDIR") or ""
# lib    = sysconfig.get_config_var("LDLIBRARY") or ""
# p = os.path.join(libdir, lib) if libdir and lib else ""
# mm=f"{sys.version_info.major}.{sys.version_info.minor}"
# cand = [os.path.join(libdir, f"libpython{mm}.so"), os.path.join(libdir, f"libpython{mm}m.so")]
# print(next((c for c in cand if os.path.isfile(c)), p))')"

# # --- sara-shield 패치 & 빌드 ---
# SHIELD_DIR="/tmp/human-robot-gym/human_robot_gym/controllers/failsafe_controller/sara-shield"
# if [ -d "$SHIELD_DIR" ]; then
#   cd "$SHIELD_DIR"
#   rm -rf build safety_shield/build || true

#   # 1) CMake 최소 버전 3.16
#   while IFS= read -r -d '' cml; do
#     if grep -Eq '^[[:space:]]*cmake_minimum_required' "$cml"; then
#       sed -E -i 's/^[[:space:]]*cmake_minimum_required\(.*\)/cmake_minimum_required(VERSION 3.16)/' "$cml"
#     else
#       sed -i '1i cmake_minimum_required(VERSION 3.16)' "$cml"
#     fi
#   done < <(find "$SHIELD_DIR" -type f -name CMakeLists.txt -print0)

#   # 2) python3.X 하드코딩 치환
#   find "$SHIELD_DIR" -type f -print0 \
#     | xargs -0 sed -E -i "s/python3\.[0-9]+/python${PY_MAJMIN}/g"

#   # 3) setup.py 내 CMake 인자 정확화
#   if [ -f "setup.py" ]; then
#     sed -E -i "s|-DPYTHON_INCLUDE_DIR(:[^=]+)?=[^'\" ]+|-DPYTHON_INCLUDE_DIR:PATH=${PY_INC}|g" setup.py
#     sed -E -i "s|-DPYTHON_LIBRARY(:[^=]+)?=[^'\" ]+|-DPYTHON_LIBRARY:FILEPATH=${PY_LIB}|g" setup.py
#   fi

#   # 4) CMake 강제 오버라이드
#   export CMAKE_ARGS="${CMAKE_ARGS:-} -DPYTHON_INCLUDE_DIR:PATH=${PY_INC} -DPYTHON_LIBRARY:FILEPATH=${PY_LIB} -DPYTHON_EXECUTABLE:FILEPATH=${PY_BIN}"
#   export PYTHON_INCLUDE_DIR="${PY_INC}"
#   export PYTHON_LIBRARY="${PY_LIB}"

#   # 5) 빌드
#   ${SUDO} "${PY_BIN}" setup.py install
# else
#   echo "WARN: $SHIELD_DIR not found. Skipping safety_shield build."
# fi

# # --- HRG editable 설치 ---
# HRG_ROOT="/tmp/human-robot-gym"
# if [ -d "$HRG_ROOT" ]; then
#   cd "$HRG_ROOT"
#   # 구버전 고정 완화
#   if [ -f "setup.py" ]; then
#     sed -i 's/robosuite==1\.3\.[0-9]/robosuite==1.4.0/g' setup.py || true
#     sed -i '/mujoco_py==2\.1\.2\.14/d' setup.py || true
#     sed -i '/gym==0\.21\.0/d' setup.py || true
#   fi
#   if [ -f "requirements.txt" ]; then
#     sed -i 's/robosuite==1\.3\.[0-9]/robosuite==1.4.0/g' requirements.txt || true
#     sed -i '/mujoco_py==2\.1\.2\.14/d' requirements.txt || true
#     sed -i '/gym==0\.21\.0/d' requirements.txt || true
#   fi
#   ${SUDO} "${PIP_BIN}" install --no-deps -e .
# else
#   echo "ERROR: HRG root not found at $HRG_ROOT"
#   exit 1
# fi

# # --- 필수 런타임 의존성 재보정 ---
# # NOTE: If you meant the Pinocchio robotics library, the package is 'pinocchio' (not 'pin').
# ${SUDO} "${PIP_BIN}" install -q --no-cache-dir --upgrade \
#   'cmeel-boost==1.83.0' \
#   'cmeel-urdfdom==3.1.1.1' \
#   'cmeel-urdfdom-headers==1.1.2' \
#   'eigenpy==3.5.1' \
#   'pinocchio==2.7.0' \
#   'hpp-fcl==2.4.4' \
#   'bvh==0.3' \
#   'pybullet>=3.2.1' \
#   'numpy==1.26.4'

# # 최종 커맨드 실행
# exec "$@"
