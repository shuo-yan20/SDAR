set -euo pipefail

ENGINE=${1:-vllm}
GPUS_TO_WAIT=${GPUS_TO_WAIT:-4,5,6,7}
POLL_SECONDS=${POLL_SECONDS:-60}
LAUNCH_LOG=${LAUNCH_LOG:-outputs/hssd_launcher.log}
WAIT_LOG=${WAIT_LOG:-outputs/hssd_waiter.log}
PYTHON_BIN=${PYTHON_BIN:-/root/miniconda3/envs/sdar/bin/python3}
WAIT_PROCESS_PATTERN=${WAIT_PROCESS_PATTERN:-[B]CGOPDTaskRunner.run}
GPU_FREE_POLLS_REQUIRED=${GPU_FREE_POLLS_REQUIRED:-1}
STALE_PROCESS_GPU_FREE_POLLS=${STALE_PROCESS_GPU_FREE_POLLS:-5}

cd "$(dirname "$0")/../.."
mkdir -p "$(dirname "$LAUNCH_LOG")" "$(dirname "$WAIT_LOG")"

gpu_uuid_regex() {
    nvidia-smi --query-gpu=index,uuid --format=csv,noheader,nounits \
        | awk -F", " -v gpus="$GPUS_TO_WAIT" '
            BEGIN {
                split(gpus, arr, ",")
                for (i in arr) wanted[arr[i]] = 1
            }
            wanted[$1] { print $2 }
        ' \
        | paste -sd "|" -
}

busy_processes() {
    local re
    re="$(gpu_uuid_regex)"
    if [ -z "$re" ]; then
        return 0
    fi
    nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null \
        | awk -F", " -v re="$re" '$1 ~ re {print $2 " " $3 " " $4 "MiB"}'
}

busy_wait_processes() {
    if [ -z "$WAIT_PROCESS_PATTERN" ]; then
        return 0
    fi
    pgrep -af "$WAIT_PROCESS_PATTERN" | grep -v "wait_then_run_alfworld_3b" || true
}

free_gpu_polls=0

while true; do
    ts="$(date "+%F %T")"
    busy_gpu="$(busy_processes || true)"
    busy_driver="$(busy_wait_processes || true)"

    if [ -z "$busy_gpu" ]; then
        free_gpu_polls=$((free_gpu_polls + 1))
    else
        free_gpu_polls=0
    fi

    process_ready=false
    if [ -z "$busy_driver" ]; then
        process_ready=true
    elif [ "$STALE_PROCESS_GPU_FREE_POLLS" -gt 0 ] && [ "$free_gpu_polls" -ge "$STALE_PROCESS_GPU_FREE_POLLS" ]; then
        process_ready=true
    fi

    if [ "$free_gpu_polls" -ge "$GPU_FREE_POLLS_REQUIRED" ] && [ "$process_ready" = true ]; then
        if [ -z "$busy_driver" ]; then
            echo "[$ts] GPUs $GPUS_TO_WAIT are free and wait process '$WAIT_PROCESS_PATTERN' is gone. Launching HSSD." | tee -a "$WAIT_LOG"
        else
            echo "[$ts] GPUs $GPUS_TO_WAIT have been free for $free_gpu_polls polls; launching HSSD despite lingering process pattern '$WAIT_PROCESS_PATTERN'." | tee -a "$WAIT_LOG"
            echo "$busy_driver" | tee -a "$WAIT_LOG"
        fi
        PYTHON_BIN="$PYTHON_BIN" nohup bash examples/hssd_trainer/run_alfworld_3b.sh "$ENGINE" > "$LAUNCH_LOG" 2>&1 &
        echo "[$ts] HSSD launch PID: $!" | tee -a "$WAIT_LOG"
        echo "[$ts] HSSD launch log: $LAUNCH_LOG" | tee -a "$WAIT_LOG"
        exit 0
    fi

    {
        echo "[$ts] Waiting for GPUs $GPUS_TO_WAIT."
        echo "Free GPU polls: $free_gpu_polls/$GPU_FREE_POLLS_REQUIRED; stale-process fallback: $STALE_PROCESS_GPU_FREE_POLLS polls."
        if [ -n "$busy_gpu" ]; then
            echo "$busy_gpu"
        fi
        if [ -n "$busy_driver" ]; then
            echo "Waiting for process pattern '$WAIT_PROCESS_PATTERN':"
            echo "$busy_driver"
        fi
    } | tee -a "$WAIT_LOG"
    sleep "$POLL_SECONDS"
done
