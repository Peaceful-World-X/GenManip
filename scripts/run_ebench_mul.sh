#!/usr/bin/env bash
set -euo pipefail

POLICY_BACKEND=${POLICY_BACKEND:-openpi}
case "${POLICY_BACKEND}" in
  pi|openpi)
    POLICY_BACKEND=openpi
    LOG_PREFIX=pi
    ;;
  giga|gigabrain)
    POLICY_BACKEND=gigabrain
    LOG_PREFIX=giga
    ;;
  *)
    echo "Unsupported POLICY_BACKEND=${POLICY_BACKEND}. Use openpi or gigabrain."
    exit 1
    ;;
esac

CLIENT_SCRIPT=${CLIENT_SCRIPT:-scripts/ebench_eval_client_offline.py}
EVAL_ENDPOINT=${EVAL_ENDPOINT:-http://127.0.0.1:8087}
EVAL_TOKEN=${EBENCH_SUBMIT_TOKEN:-${EVAL_TOKEN:-}}
MODEL_HOST=${MODEL_HOST:-None}
BASE_PORT=${BASE_PORT:-8000}
NUM_PORTS=${NUM_PORTS:-1}
WORKERS_PER_PORT=${WORKERS_PER_PORT:-1}
HORIZON=${HORIZON:-None}
BASE_ACTION_MODE=${BASE_ACTION_MODE:-delta}  # 当前 base 动作执行模式
SMOOTH_INTRA_CHUNK=${SMOOTH_INTRA_CHUNK:-false}  # 是否开启 chunk 内关节平滑
SMOOTH_INTER_CHUNK=${SMOOTH_INTER_CHUNK:-false}  # 是否开启 chunk 间关节平滑
GRIPPER_HOLD_GUARD=${GRIPPER_HOLD_GUARD:-false}  # 是否开启夹爪夹持保护
export BASE_ACTION_MODE

if [[ "${SMOOTH_INTRA_CHUNK}" != "true" && "${SMOOTH_INTRA_CHUNK}" != "false" ]]; then
  echo "SMOOTH_INTRA_CHUNK must be true or false"
  exit 1
fi
if [[ "${SMOOTH_INTER_CHUNK}" != "true" && "${SMOOTH_INTER_CHUNK}" != "false" ]]; then
  echo "SMOOTH_INTER_CHUNK must be true or false"
  exit 1
fi
if [[ "${GRIPPER_HOLD_GUARD}" != "true" && "${GRIPPER_HOLD_GUARD}" != "false" ]]; then
  echo "GRIPPER_HOLD_GUARD must be true or false"
  exit 1
fi

smooth_args=()
if [[ "${SMOOTH_INTRA_CHUNK}" == "true" ]]; then
  smooth_args+=(--smooth-intra-chunk)
fi
if [[ "${SMOOTH_INTER_CHUNK}" == "true" ]]; then
  smooth_args+=(--smooth-inter-chunk)
fi
gripper_args=(--no-gripper-hold-guard)
if [[ "${GRIPPER_HOLD_GUARD}" == "true" ]]; then
  gripper_args=(--gripper-hold-guard)
fi

if [ -z "${RUN_ID:-}" ]; then
  echo "RUN_ID must be set, e.g. export RUN_ID=your_eval_run"
  exit 1
fi

if [ ! -f "${CLIENT_SCRIPT}" ]; then
  echo "Client script not found: ${CLIENT_SCRIPT}"
  exit 1
fi

time_str=$(date +%Y%m%d_%H%M)
LOG_DIR=/mnt/pfs/users/wenyao.xue/code/.logs/client/ebench_${time_str}
mkdir -p "${LOG_DIR}"

pids=()
last_log_file=""
for ((i = 0; i < NUM_PORTS; i++)); do
  port=$((BASE_PORT + i))

  for ((j = 0; j < WORKERS_PER_PORT; j++)); do
    worker_id=$((i * WORKERS_PER_PORT + j))
    log_file="${LOG_DIR}/${LOG_PREFIX}_port${port}_worker${worker_id}.log"
    echo "[${i}.${j}] ${POLICY_BACKEND} ${MODEL_HOST}:${port}, worker_id=${worker_id}, log=${log_file}"

    python "${CLIENT_SCRIPT}" \
      --backend "${POLICY_BACKEND}" \
      --run_id "${RUN_ID}" \
      --worker_id "${worker_id}" \
      --eval_endpoint "${EVAL_ENDPOINT}" \
      --eval_token "${EVAL_TOKEN}" \
      --model_host "${MODEL_HOST}" \
      --model_port "${port}" \
      --horizon "${HORIZON}" \
      "${smooth_args[@]}" \
      "${gripper_args[@]}" \
      > "${log_file}" 2>&1 &

    pids+=("$!")
    last_log_file="${log_file}"
  done
done

sleep 1

echo
echo "All ${POLICY_BACKEND} EBench eval clients started."
echo "Log directory: ${LOG_DIR}"
echo "Showing logs: ${last_log_file}"
echo

tail -n 200 -F "${last_log_file}" &
tail_pid=$!

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done

kill "${tail_pid}" 2>/dev/null || true
wait "${tail_pid}" 2>/dev/null || true
exit "${status}"
