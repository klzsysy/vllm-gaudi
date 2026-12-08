#!/usr/bin/env bash
# Portable start / stop / restart / status / logs / warmup controller for
# Qwen/Qwen4-35B-A3B on Intel Gaudi2 (wraps examples/serve_qwen4_35b_a3b_gaudi2.sh).
#
# Usage:
#   ./qwen4.sh start   [--warmup] [--no-wait] [-- <extra vllm serve args...>]
#   ./qwen4.sh stop    [--force]
#   ./qwen4.sh restart [--warmup] [--no-wait] [-- <extra vllm serve args...>]
#   ./qwen4.sh status
#   ./qwen4.sh logs    [-f] [-n LINES]
#   ./qwen4.sh warmup  [extra warmup_qwen4_server.py args...]
#   ./qwen4.sh help
#
# Optional persistent overrides can be placed in <BASE_DIR>/.qwen4.env
# (use VAR="${VAR:-value}" so command-line env vars keep precedence), e.g.:
#   MODEL_PATH="${MODEL_PATH:-${HOME}/models/Qwen4-35B-A3B-Gaudi2-FP8}"
#   PORT="${PORT:-8000}"
#   MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
#   MAX_NUM_SEQS="${MAX_NUM_SEQS:-12}"
#   MTP_TOKENS="${MTP_TOKENS:-2}"
#   AUTO_WARMUP="${AUTO_WARMUP:-0}"
set -euo pipefail

# Resolve real script path and caller path (supports symlinks like ~/vllm-hpu/qwen4.sh).
_resolve_path() {
    local target="$1"
    if command -v readlink >/dev/null 2>&1 && readlink -f "$target" >/dev/null 2>&1; then
        readlink -f "$target"
    else
        python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$target"
    fi
}

SCRIPT_INVOKED="${BASH_SOURCE[0]}"
SCRIPT_CALL_DIR="$(cd "$(dirname "$SCRIPT_INVOKED")" && pwd -P)"
SCRIPT_REAL="$(_resolve_path "$SCRIPT_INVOKED")"
REPO_DIR="$(cd "$(dirname "$SCRIPT_REAL")/.." && pwd -P)"
PARENT_DIR="$(cd "${REPO_DIR}/.." && pwd -P)"

if [[ -n "${VLLM_HPU_ROOT:-}" ]]; then
    BASE_DIR="$(cd "${VLLM_HPU_ROOT}" && pwd -P)"
elif [[ -x "${SCRIPT_CALL_DIR}/.venv/bin/python" ]]; then
    BASE_DIR="${SCRIPT_CALL_DIR}"
elif [[ -x "${PARENT_DIR}/.venv/bin/python" ]]; then
    BASE_DIR="${PARENT_DIR}"
else
    BASE_DIR="${REPO_DIR}"
fi

# Load optional local config file (gitignored / server-local).
ENV_FILE="${QWEN4_ENV_FILE:-${BASE_DIR}/.qwen4.env}"
if [[ -f "${ENV_FILE}" ]]; then
    # shellcheck disable=SC1090
    set -a
    source "${ENV_FILE}"
    set +a
fi

VENV_DIR="${VENV_DIR:-${BASE_DIR}/.venv}"
RUN_DIR="${RUN_DIR:-${BASE_DIR}/.run}"
PID_FILE="${PID_FILE:-${RUN_DIR}/qwen4_server.pid}"
LOG_FILE="${LOG_FILE:-${RUN_DIR}/qwen4_server.log}"
LOCK_FILE="${LOCK_FILE:-${RUN_DIR}/qwen4_server.lock}"
SERVE_SCRIPT="${REPO_DIR}/examples/serve_qwen4_35b_a3b_gaudi2.sh"
WARMUP_SCRIPT="${REPO_DIR}/examples/warmup_qwen4_server.py"
TPC_BUILD_SCRIPT="${REPO_DIR}/tools/build_qwen4_tpc.py"
TPC_BUILD_DIR="${VLLM_QWEN4_TPC_BUILD_DIR:-${REPO_DIR}/build/hpu}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
PROBE_HOST="${HOST}"
if [[ "${PROBE_HOST}" == "0.0.0.0" || "${PROBE_HOST}" == "::" ]]; then
    PROBE_HOST="127.0.0.1"
fi
BASE_URL="http://${PROBE_HOST}:${PORT}"

CACHE_BASE="${CACHE_BASE:-${HOME}/.cache/vllm-gaudi-qwen4}"
START_TIMEOUT="${START_TIMEOUT:-300}"
STOP_TIMEOUT="${STOP_TIMEOUT:-60}"
AUTO_WARMUP="${AUTO_WARMUP:-0}"
SKIP_TPC_CHECK="${SKIP_TPC_CHECK:-0}"
CHECK_HPU_IDLE="${CHECK_HPU_IDLE:-1}"
HPU_IDLE_WARN_MIB="${HPU_IDLE_WARN_MIB:-2048}"

# Auto-detect local converted checkpoint if MODEL_PATH is unset.
if [[ -z "${MODEL_PATH:-}" ]]; then
    if [[ -d "${HOME}/models/Qwen4-35B-A3B-Gaudi2-FP8" ]]; then
        MODEL_PATH="${HOME}/models/Qwen4-35B-A3B-Gaudi2-FP8"
    elif [[ -d "${HOME}/models/Qwen4-35B-A3B" ]]; then
        MODEL_PATH="${HOME}/models/Qwen4-35B-A3B"
    else
        MODEL_PATH="Qwen/Qwen4-35B-A3B"
    fi
fi

PYTHON_BIN="python3"
if [[ -x "${VENV_DIR}/bin/python" ]]; then
    PYTHON_BIN="${VENV_DIR}/bin/python"
fi

usage() {
    local prog
    prog="$(basename "${SCRIPT_INVOKED}")"
    cat <<EOF
Qwen4-35B-A3B Gaudi2 vLLM Service Controller

Usage:
  ${prog} start   [--warmup] [--no-wait] [-- <extra vllm args...>]
  ${prog} stop    [--force]
  ${prog} restart [--warmup] [--no-wait] [-- <extra vllm args...>]
  ${prog} status
  ${prog} logs    [-f] [-n LINES]
  ${prog} warmup  [extra warmup_qwen4_server.py args...]
  ${prog} help

Current paths & defaults:
  BASE_DIR   : ${BASE_DIR}
  REPO_DIR   : ${REPO_DIR}
  VENV_DIR   : ${VENV_DIR}
  MODEL_PATH : ${MODEL_PATH}
  LISTEN     : ${HOST}:${PORT}
  CACHE_BASE : ${CACHE_BASE}
  PID_FILE   : ${PID_FILE}
  LOG_FILE   : ${LOG_FILE}
  ENV_FILE   : ${ENV_FILE} (optional)

Common overrides (env or .qwen4.env):
  MODEL_PATH=... PORT=8000 MAX_MODEL_LEN=1048576 MAX_NUM_SEQS=12 MTP_TOKENS=2
  HABANA_VISIBLE_MODULES=7 (or 6 to pin one card on multi-card hosts)
  GPU_MEMORY_UTILIZATION=0.88 AUTO_WARMUP=1 START_TIMEOUT=300 STOP_TIMEOUT=60
EOF
}

_LOCK_HELD=0
acquire_lock() {
    if ((_LOCK_HELD == 1)); then
        return 0
    fi
    mkdir -p "${RUN_DIR}"
    exec 200>"${LOCK_FILE}"
    if ! flock -w 30 200; then
        echo "[ERROR] Another start/stop/restart operation is holding ${LOCK_FILE}." >&2
        exit 1
    fi
    _LOCK_HELD=1
}

proc_cmdline() {
    local pid="$1"
    if [[ -r "/proc/${pid}/cmdline" ]]; then
        tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null || true
    fi
}

is_vllm_proc() {
    local pid="$1"
    [[ "${pid}" =~ ^[0-9]+$ ]] || return 1
    [[ "${pid}" != "$$" && "${pid}" != "${PPID:-}" ]] || return 1
    kill -0 "${pid}" 2>/dev/null || return 1
    local cmd
    cmd="$(proc_cmdline "${pid}")"
    [[ -n "${cmd}" ]] || return 1
    # Never match this controller script itself (even if placed inside a *vllm* directory).
    if [[ "${cmd}" == *"qwen4_service.sh"* || "${cmd}" == *"qwen4.sh"* ]]; then
        return 1
    fi
    [[ "${cmd}" == *"VLLM::"* \
        || "${cmd}" == *"/vllm serve "* \
        || "${cmd}" == "vllm serve "* \
        || "${cmd}" == *"vllm.entrypoints.openai.api_server"* \
        || "${cmd}" == *"serve_qwen4_35b_a3b_gaudi2.sh"* ]]
}

read_pid() {
    if [[ -f "${PID_FILE}" ]]; then
        local pid=""
        read -r pid < "${PID_FILE}" || pid=""
        if [[ "${pid}" =~ ^[0-9]+$ ]]; then
            printf '%s\n' "${pid}"
            return 0
        fi
    fi
    return 1
}

pgid_vllm_pids() {
    local root_pid="$1"
    [[ "${root_pid}" =~ ^[0-9]+$ ]] || return 0
    local p
    while read -r p; do
        [[ -n "${p}" ]] || continue
        if is_vllm_proc "${p}"; then
            printf '%s\n' "${p}"
        fi
    done < <(ps -eo pid=,ppid=,pgid= 2>/dev/null | awk -v r="${root_pid}" '
        { pid[NR]=$1; ppid[NR]=$2; pgid[NR]=$3 }
        END {
            seen[r]=1
            changed=1
            while (changed) {
                changed=0
                for (i=1; i<=NR; i++) {
                    if (!(pid[i] in seen) && (pgid[i]==r || (ppid[i] in seen))) {
                        seen[pid[i]]=1
                        changed=1
                    }
                }
            }
            for (p in seen) print p
        }' | sort -n)
}

probe_health() {
    if command -v curl >/dev/null 2>&1; then
        curl --noproxy '*' --fail --silent --max-time 2 "${BASE_URL}/health" >/dev/null 2>&1
    else
        env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
            "${PYTHON_BIN}" - "${BASE_URL}/health" <<'PY' >/dev/null 2>&1
import sys, urllib.request
with urllib.request.urlopen(sys.argv[1], timeout=2) as r:
    sys.exit(0 if r.status == 200 else 1)
PY
    fi
}

query_models() {
    env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
        "${PYTHON_BIN}" - "${BASE_URL}/v1/models" <<'PY' 2>/dev/null || true
import json, sys, urllib.request
with urllib.request.urlopen(sys.argv[1], timeout=3) as r:
    data = json.loads(r.read().decode("utf-8")).get("data", [])
for m in data:
    print(f"  - {m.get('id')} (max_model_len={m.get('max_model_len')})")
PY
}

port_in_use() {
    "${PYTHON_BIN}" - "${HOST}" "${PORT}" <<'PY' 2>/dev/null
import socket, sys
host, port = sys.argv[1], int(sys.argv[2])
family = socket.AF_INET6 if ":" in host else socket.AF_INET
s = socket.socket(family, socket.SOCK_STREAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
    s.bind((host, port))
except OSError:
    sys.exit(0)  # in use
finally:
    s.close()
sys.exit(1)  # free
PY
}

_visible_module() {
    local mod_id="$1"
    if [[ -z "${HABANA_VISIBLE_MODULES:-}" ]]; then
        return 0
    fi
    [[ ",${HABANA_VISIBLE_MODULES// /}," == *",${mod_id},"* ]]
}

check_hpu_memory() {
    [[ "${CHECK_HPU_IDLE}" == "1" ]] || return 0
    command -v hl-smi >/dev/null 2>&1 || return 0
    local total_vis=0 free_vis=0
    local idx mod used
    while IFS=',' read -r idx mod used; do
        idx="${idx//[[:space:]]/}"
        mod="${mod//[[:space:]]/}"
        used="$(printf '%s' "${used}" | tr -dc '0-9')"
        [[ -n "${used}" ]] || continue
        if ! _visible_module "${mod}"; then
            continue
        fi
        ((total_vis += 1))
        if ((used <= HPU_IDLE_WARN_MIB)); then
            ((free_vis += 1))
        fi
    done < <(hl-smi --query-aip=index,module_id,memory.used --format=csv,noheader,nounits 2>/dev/null || true)

    if ((total_vis > 0 && free_vis == 0)); then
        echo "[WARN] All visible Gaudi2 AIP(s) currently have > ${HPU_IDLE_WARN_MIB} MiB HBM in use." >&2
        echo "[WARN] Ensure no other workload is holding the card (or set HABANA_VISIBLE_MODULES=<id>)." >&2
    fi
}

wait_hpu_driver_release() {
    command -v hl-smi >/dev/null 2>&1 || return 0
    local timeout="${1:-30}"
    local elapsed=0
    while ((elapsed < timeout)); do
        local busy_unowned=0
        local idx mod used
        while IFS=',' read -r idx mod used; do
            idx="${idx//[[:space:]]/}"
            mod="${mod//[[:space:]]/}"
            used="$(printf '%s' "${used}" | tr -dc '0-9')"
            [[ -n "${used}" ]] || continue
            if ! _visible_module "${mod}"; then
                continue
            fi
            if ((used > HPU_IDLE_WARN_MIB)); then
                # Check if any process still has /dev/accel/accel<idx> open (best effort).
                if ! command -v lsof >/dev/null 2>&1 || ! lsof "/dev/accel/accel${idx}" >/dev/null 2>&1; then
                    busy_unowned=1
                fi
            fi
        done < <(hl-smi --query-aip=index,module_id,memory.used --format=csv,noheader,nounits 2>/dev/null || true)
        if ((busy_unowned == 0)); then
            return 0
        fi
        if ((elapsed == 0)); then
            echo "[INFO] Waiting for habanalabs driver to finish releasing HBM ..."
        fi
        sleep 1
        ((elapsed += 1))
    done
}

check_tpc_kernels() {
    [[ "${VLLM_QWEN4_DISABLE_TPC:-0}" != "1" ]] || return 0
    [[ "${SKIP_TPC_CHECK}" != "1" ]] || return 0
    local bundle="${TPC_BUILD_DIR}/libvllm_qwen4_tpc_bundle.so"
    local bridge="${TPC_BUILD_DIR}/vllm_qwen4_tpc_bridge.so"
    if [[ ! -f "${bundle}" || ! -f "${bridge}" ]]; then
        echo "[WARN] Gaudi2 TPC-C bundle missing in ${TPC_BUILD_DIR}. Build with:" >&2
        echo "       ${PYTHON_BIN} ${TPC_BUILD_SCRIPT} --ensure" >&2
        return 0
    fi
    if [[ -f "${TPC_BUILD_SCRIPT}" ]]; then
        local err=""
        if ! err="$("${PYTHON_BIN}" "${TPC_BUILD_SCRIPT}" --check 2>&1)"; then
            echo "[ERROR] Gaudi2 TPC-C kernels in ${TPC_BUILD_DIR} are out of date:" >&2
            [[ -n "${err}" ]] && printf '        %s\n' "${err}" >&2
            echo "        Rebuild with: ${PYTHON_BIN} ${TPC_BUILD_SCRIPT} --ensure" >&2
            echo "        Or bypass with: SKIP_TPC_CHECK=1 (or VLLM_QWEN4_DISABLE_TPC=1)" >&2
            exit 1
        fi
    fi
}

do_warmup() {
    if [[ ! -f "${WARMUP_SCRIPT}" ]]; then
        echo "[ERROR] Missing warmup script: ${WARMUP_SCRIPT}" >&2
        exit 1
    fi
    echo "[INFO] Running warmup against ${BASE_URL} ..."
    env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
        NO_PROXY="*" no_proxy="*" \
        "${PYTHON_BIN}" "${WARMUP_SCRIPT}" --base-url "${BASE_URL}" "$@"
}

do_start() {
    local run_warmup="${AUTO_WARMUP}"
    local wait_ready=1
    local extra_args=()

    while (($# > 0)); do
        case "$1" in
            --warmup)
                run_warmup=1
                shift
                ;;
            --no-warmup)
                run_warmup=0
                shift
                ;;
            --no-wait)
                wait_ready=0
                shift
                ;;
            --)
                shift
                extra_args+=("$@")
                break
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                extra_args+=("$1")
                shift
                ;;
        esac
    done

    acquire_lock

    local pid=""
    if pid="$(read_pid)"; then
        if is_vllm_proc "${pid}"; then
            echo "[INFO] Qwen4 vLLM server is already running (PID ${pid}, ${BASE_URL})."
            if [[ "${run_warmup}" == "1" ]]; then
                do_warmup
            fi
            return 0
        fi
        rm -f "${PID_FILE}"
    fi

    if [[ ! -x "${SERVE_SCRIPT}" ]]; then
        if [[ ! -f "${SERVE_SCRIPT}" ]]; then
            echo "[ERROR] Missing launcher script: ${SERVE_SCRIPT}" >&2
            exit 1
        fi
    fi

    if [[ -d "${VENV_DIR}/bin" ]]; then
        export PATH="${VENV_DIR}/bin:${PATH}"
    fi
    if ! command -v vllm >/dev/null 2>&1; then
        echo "[ERROR] 'vllm' executable not found (checked ${VENV_DIR}/bin and PATH)." >&2
        exit 1
    fi

    if [[ "${MODEL_PATH}" == /* && ! -d "${MODEL_PATH}" ]]; then
        echo "[ERROR] MODEL_PATH directory does not exist: ${MODEL_PATH}" >&2
        exit 1
    fi

    if port_in_use; then
        echo "[ERROR] Port ${HOST}:${PORT} is already in use by another process." >&2
        if command -v ss >/dev/null 2>&1; then
            ss -tlnp "sport = :${PORT}" 2>/dev/null || true
        fi
        exit 1
    fi

    check_tpc_kernels
    check_hpu_memory

    mkdir -p "${RUN_DIR}" "${CACHE_BASE}/vllm" "${CACHE_BASE}/recipes"
    if [[ -f "${BASE_DIR}/uv.toml" && -z "${UV_CONFIG_FILE:-}" ]]; then
        export UV_CONFIG_FILE="${BASE_DIR}/uv.toml"
    fi
    export MODEL_PATH HOST PORT CACHE_BASE

    {
        printf '\n========================================================================\n'
        printf '[%s] Starting Qwen4-35B-A3B vLLM server\n' "$(date -Is)"
        printf '  MODEL_PATH=%s  LISTEN=%s:%s  CACHE_BASE=%s\n' "${MODEL_PATH}" "${HOST}" "${PORT}" "${CACHE_BASE}"
        printf '========================================================================\n'
    } >> "${LOG_FILE}"

    if command -v setsid >/dev/null 2>&1; then
        setsid nohup bash "${SERVE_SCRIPT}" "${extra_args[@]}" \
            >> "${LOG_FILE}" 2>&1 < /dev/null 200>&- &
    else
        nohup bash "${SERVE_SCRIPT}" "${extra_args[@]}" \
            >> "${LOG_FILE}" 2>&1 < /dev/null 200>&- &
    fi
    pid=$!
    printf '%s\n' "${pid}" > "${PID_FILE}"

    echo "[INFO] Launching Qwen4-35B-A3B (PID ${pid}, model=${MODEL_PATH}, listen=${HOST}:${PORT}) ..."
    echo "[INFO] Log: ${LOG_FILE}"

    if [[ "${wait_ready}" == "0" ]]; then
        echo "[INFO] Started in background (--no-wait). Use '$(basename "${SCRIPT_INVOKED}") status' or 'logs -f' to monitor."
        return 0
    fi

    local elapsed=0
    while ((elapsed < START_TIMEOUT)); do
        if ! kill -0 "${pid}" 2>/dev/null; then
            rm -f "${PID_FILE}"
            echo "[ERROR] Server exited during startup after ${elapsed}s. Last 40 log lines:" >&2
            tail -n 40 "${LOG_FILE}" >&2
            exit 1
        fi
        if probe_health; then
            echo "[OK] Qwen4-35B-A3B is ready at ${BASE_URL} (PID ${pid}, took ${elapsed}s)."
            query_models
            if [[ "${run_warmup}" == "1" ]]; then
                do_warmup
            fi
            return 0
        fi
        if ((elapsed > 0 && elapsed % 15 == 0)); then
            echo "[INFO] Still loading model / initializing HPU ... (${elapsed}s / ${START_TIMEOUT}s)"
        fi
        sleep 1
        ((elapsed += 1))
    done

    echo "[ERROR] Server did not pass /health within ${START_TIMEOUT}s (PID ${pid} still running)." >&2
    echo "        Check logs: tail -n 50 ${LOG_FILE}" >&2
    exit 1
}

do_stop() {
    local force=0
    while (($# > 0)); do
        case "$1" in
            --force|-f)
                force=1
                shift
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                echo "[ERROR] Unknown stop option: $1" >&2
                exit 1
                ;;
        esac
    done

    acquire_lock

    local pid=""
    if ! pid="$(read_pid)"; then
        echo "[INFO] Qwen4 vLLM server is not running (no PID file at ${PID_FILE})."
        if probe_health; then
            echo "[WARN] However, ${BASE_URL}/health is responding (unmanaged instance outside PID file)." >&2
        fi
        return 0
    fi

    if ! is_vllm_proc "${pid}"; then
        local orphan_arr=()
        local op
        while read -r op; do
            if [[ -n "${op}" ]]; then
                orphan_arr+=("${op}")
            fi
        done < <(pgid_vllm_pids "${pid}")
        if ((${#orphan_arr[@]} == 0)); then
            rm -f "${PID_FILE}"
            echo "[INFO] Removed stale PID file (PID ${pid} no longer running)."
            return 0
        fi
        echo "[WARN] Main PID ${pid} already exited; stopping remaining vLLM group members: ${orphan_arr[*]}"
        if [[ "${force}" == "1" ]]; then
            kill -KILL "${orphan_arr[@]}" 2>/dev/null || true
        else
            kill -TERM "${orphan_arr[@]}" 2>/dev/null || true
        fi
    else
        echo "[INFO] Stopping Qwen4 vLLM server (PID ${pid}) ..."
        if [[ "${force}" == "1" ]]; then
            kill -KILL "${pid}" 2>/dev/null || true
        else
            kill -TERM "${pid}" 2>/dev/null || true
        fi
    fi

    local elapsed=0
    while ((elapsed < STOP_TIMEOUT)); do
        local alive=()
        if is_vllm_proc "${pid}"; then
            alive+=("${pid}")
        fi
        local p
        while read -r p; do
            if [[ -n "${p}" && "${p}" != "${pid}" ]]; then
                alive+=("${p}")
            fi
        done < <(pgid_vllm_pids "${pid}")

        if ((${#alive[@]} == 0)); then
            rm -f "${PID_FILE}"
            echo "[OK] Qwen4 vLLM server stopped cleanly (${elapsed}s)."
            return 0
        fi
        if [[ "${force}" == "1" ]]; then
            kill -KILL "${alive[@]}" 2>/dev/null || true
        fi
        sleep 1
        ((elapsed += 1))
    done

    # Escalate to SIGKILL for verified vLLM processes still in the same process group.
    local remaining=()
    if is_vllm_proc "${pid}"; then
        remaining+=("${pid}")
    fi
    local p
    while read -r p; do
        if [[ -n "${p}" && "${p}" != "${pid}" ]]; then
            remaining+=("${p}")
        fi
    done < <(pgid_vllm_pids "${pid}")

    if ((${#remaining[@]} > 0)); then
        echo "[WARN] Graceful stop timed out after ${STOP_TIMEOUT}s; sending SIGKILL to: ${remaining[*]}" >&2
        kill -KILL "${remaining[@]}" 2>/dev/null || true
        local k=0
        while ((k < 15)); do
            local still=0
            for p in "${remaining[@]}"; do
                if is_vllm_proc "${p}"; then
                    still=1
                    break
                fi
            done
            if ((still == 0)); then
                rm -f "${PID_FILE}"
                echo "[OK] Qwen4 vLLM server force-stopped."
                return 0
            fi
            sleep 1
            ((k += 1))
        done
        echo "[ERROR] Failed to stop PID(s): ${remaining[*]}. Inspect with 'ps -fp ${remaining[*]}'." >&2
        exit 1
    fi

    rm -f "${PID_FILE}"
    echo "[OK] Qwen4 vLLM server stopped."
}

do_restart() {
    acquire_lock
    do_stop
    # Wait for TCP socket and async habanalabs HBM teardown before relaunching.
    local w=0
    while ((w < 15)) && port_in_use; do
        sleep 1
        ((w += 1))
    done
    wait_hpu_driver_release 30
    sleep 1
    do_start "$@"
}

do_status() {
    local pid=""
    local running=0
    if pid="$(read_pid)" && is_vllm_proc "${pid}"; then
        running=1
        local etime
        etime="$(ps -o etime= -p "${pid}" 2>/dev/null | xargs || true)"
        echo "Service  : RUNNING (PID ${pid}, uptime ${etime:-unknown})"
        local group_pids
        group_pids="$(pgid_vllm_pids "${pid}" | tr '\n' ' ' | xargs || true)"
        [[ -n "${group_pids}" ]] && echo "GroupPIDs: ${group_pids}"
    elif [[ -f "${PID_FILE}" ]]; then
        echo "Service  : STOPPED (stale PID file: ${PID_FILE})"
    else
        echo "Service  : STOPPED"
    fi

    if probe_health; then
        echo "Endpoint : ${BASE_URL}/health -> 200 OK"
        query_models
    else
        echo "Endpoint : ${BASE_URL}/health -> unreachable"
    fi

    if command -v hl-smi >/dev/null 2>&1; then
        local idx mod m_used m_tot util pwr temp
        while IFS=',' read -r idx mod m_used m_tot util pwr temp; do
            idx="${idx//[[:space:]]/}"
            mod="${mod//[[:space:]]/}"
            [[ -n "${idx}" ]] || continue
            printf 'Gaudi2[%s]: mod=%s,%s /%s,%s,%s,%s\n' \
                "${idx}" "${mod}" "${m_used}" "${m_tot}" "${util}" "${pwr}" "${temp}"
        done < <(hl-smi --query-aip=index,module_id,memory.used,memory.total,utilization.aip,power.draw,temperature.aip --format=csv,noheader 2>/dev/null || true)
    fi

    if [[ -d "${CACHE_BASE}/recipes" ]]; then
        local csize
        csize="$(du -sh "${CACHE_BASE}/recipes" 2>/dev/null | awk '{print $1}' || true)"
        echo "Recipes  : ${CACHE_BASE}/recipes (${csize:-0})"
    fi

    echo "Model    : ${MODEL_PATH}"
    echo "Log      : ${LOG_FILE}"

    if ((running == 1)); then
        return 0
    fi
    return 3
}

do_logs() {
    if [[ ! -f "${LOG_FILE}" ]]; then
        echo "[INFO] Log file does not exist yet: ${LOG_FILE}"
        return 0
    fi
    local follow=0
    local lines=80
    while (($# > 0)); do
        case "$1" in
            -f|--follow)
                follow=1
                shift
                ;;
            -n|--lines)
                lines="${2:?missing line count}"
                shift 2
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                echo "[ERROR] Unknown logs option: $1" >&2
                exit 1
                ;;
        esac
    done
    if ((follow == 1)); then
        exec tail -n "${lines}" -f "${LOG_FILE}"
    else
        tail -n "${lines}" "${LOG_FILE}"
    fi
}

cmd="${1:-help}"
if (($# > 0)); then
    shift
fi

case "${cmd}" in
    start)
        do_start "$@"
        ;;
    stop)
        do_stop "$@"
        ;;
    restart)
        do_restart "$@"
        ;;
    status)
        do_status
        ;;
    logs)
        do_logs "$@"
        ;;
    warmup)
        do_warmup "$@"
        ;;
    help|-h|--help)
        usage
        ;;
    *)
        echo "[ERROR] Unknown command: ${cmd}" >&2
        echo >&2
        usage >&2
        exit 1
        ;;
esac
