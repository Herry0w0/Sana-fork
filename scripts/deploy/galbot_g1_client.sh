#!/usr/bin/env bash
# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
#
# SPDX-License-Identifier: Apache-2.0
#
# Galbot G1 launcher for SANA-Robot-AR (sana_robot.deploy.galbot_g1.client).
#
# Optional managed SSH port-forwarding tunnel (auto-enabled when SANA_SSH_PASSWORD,
# SANA_SSH_KEY, or SANA_SSH_HOST is set, or when SANA_SSH_TUNNEL=1):
#   SANA_SSH_TUNNEL          auto (default) | 1 | 0
#   SANA_SSH_HOST            SSH server IP/hostname (set in scripts/deploy/.env or env)
#   SANA_SSH_PORT            SSH server port (default: 22)
#   SANA_SSH_USER            SSH username (default: current $USER)
#   SANA_SSH_PASSWORD        SSH login password (or private key passphrase), passed via SSH_ASKPASS
#   SANA_SSH_KEY             Optional SSH private key path (e.g. ~/.ssh/id_ed25519)
#   SANA_LOCAL_PORT          Local forwarded port (default: matches --port, or 8000)
#   SANA_REMOTE_PORT         Remote policy server port (default: 8000)
#   SANA_SSH_CONNECT_TIMEOUT Tunnel readiness timeout in seconds (default: 15)
#   SANA_SSH_CIPHER          SSH cipher (default: aes128-gcm@openssh.com)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# Auto-load private SSH settings from scripts/deploy/.env (gitignored) without overriding
# variables already set in the caller's environment.
ENV_FILE="${SANA_ENV_FILE:-${SCRIPT_DIR}/.env}"
if [ -f "${ENV_FILE}" ]; then
    while IFS= read -r line || [ -n "${line}" ]; do
        line="${line%$'\r'}"
        case "${line}" in
            ''|\#*) continue ;;
        esac
        line="${line#export }"
        key="${line%%=*}"
        val="${line#*=}"
        key="${key#"${key%%[![:space:]]*}"}"
        key="${key%"${key##*[![:space:]]}"}"
        if [ -z "${key}" ] || [ "${key}" = "${line}" ]; then
            continue
        fi
        if [[ "${val}" =~ ^\'(.*)\'$ ]] || [[ "${val}" =~ ^\"(.*)\"$ ]]; then
            val="${BASH_REMATCH[1]}"
        fi
        if [ -z "${!key+x}" ]; then
            export "${key}=${val}"
        fi
    done < "${ENV_FILE}"
fi

GALBOT_LIB="${GALBOT_LIB:-/data/galbot/lib}"
PYTHON_BIN="${GALBOT_PYTHON:-/home/galbot/miniforge3/envs/flash_pyrt311/bin/python}"

if [ ! -x "${PYTHON_BIN}" ]; then
    PYTHON_BIN="$(command -v python3)"
fi

# Skip tunnel setup for --help / -h, and detect explicit --host / --port arguments.
IS_HELP=0
HAS_HOST_ARG=0
HAS_PORT_ARG=0
CLI_HOST=""
CLI_PORT=""
PREV_FLAG=""
for arg in "$@"; do
    case "${arg}" in
        -h|--help) IS_HELP=1 ;;
        --host) HAS_HOST_ARG=1 ;;
        --host=*)
            HAS_HOST_ARG=1
            CLI_HOST="${arg#--host=}"
            ;;
        --port) HAS_PORT_ARG=1 ;;
        --port=*)
            HAS_PORT_ARG=1
            CLI_PORT="${arg#--port=}"
            ;;
    esac
    if [ "${PREV_FLAG}" = "--host" ]; then
        CLI_HOST="${arg}"
    elif [ "${PREV_FLAG}" = "--port" ]; then
        CLI_PORT="${arg}"
    fi
    PREV_FLAG="${arg}"
done

# Decide whether to manage an SSH port-forwarding tunnel.
SANA_SSH_TUNNEL="${SANA_SSH_TUNNEL:-auto}"
ENABLE_TUNNEL=0
if [ "${IS_HELP}" -eq 0 ]; then
    case "${SANA_SSH_TUNNEL}" in
        1|true|yes|on|TRUE|YES|ON)
            ENABLE_TUNNEL=1
            ;;
        0|false|no|off|FALSE|NO|OFF)
            ENABLE_TUNNEL=0
            ;;
        auto|AUTO)
            if [ "${HAS_HOST_ARG}" -eq 1 ] && [ "${CLI_HOST}" != "127.0.0.1" ] && [ "${CLI_HOST}" != "localhost" ]; then
                ENABLE_TUNNEL=0
            elif [ -n "${SANA_SSH_PASSWORD:-}" ] || [ -n "${SANA_SSH_KEY:-}" ] || [ -n "${SANA_SSH_HOST:-}" ]; then
                ENABLE_TUNNEL=1
            fi
            ;;
        *)
            echo "[ERROR] Invalid SANA_SSH_TUNNEL=${SANA_SSH_TUNNEL} (expected auto, 1, or 0)" >&2
            exit 2
            ;;
    esac
fi

# Direct mode (no SSH tunnel): replace shell directly with Python client.
if [ "${ENABLE_TUNNEL}" -eq 0 ]; then
    exec env \
        LD_LIBRARY_PATH="${GALBOT_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
        PYTHONPATH="${REPO_ROOT}:${GALBOT_LIB}${PYTHONPATH:+:${PYTHONPATH}}" \
        "${PYTHON_BIN}" -m sana_robot.deploy.galbot_g1.client "$@"
fi

SANA_SSH_HOST="${SANA_SSH_HOST:-}"
SANA_SSH_PORT="${SANA_SSH_PORT:-22}"
SANA_SSH_USER="${SANA_SSH_USER:-${USER:-}}"
SANA_LOCAL_PORT="${SANA_LOCAL_PORT:-${CLI_PORT:-8000}}"
SANA_REMOTE_PORT="${SANA_REMOTE_PORT:-8000}"
SANA_SSH_CONNECT_TIMEOUT="${SANA_SSH_CONNECT_TIMEOUT:-15}"
SANA_SSH_CIPHER="${SANA_SSH_CIPHER:-aes128-gcm@openssh.com}"
SANA_SHUTDOWN_TIMEOUT="${SANA_SHUTDOWN_TIMEOUT:-10}"

if [ -z "${SANA_SSH_HOST}" ] || [ -z "${SANA_SSH_USER}" ]; then
    echo "[ERROR] SSH tunnel enabled, but SANA_SSH_HOST or SANA_SSH_USER is empty. Set them in ${ENV_FILE} or environment." >&2
    exit 2
fi

TUNNEL_PID=""
CLIENT_PID=""
ASKPASS_SCRIPT=""
SSH_LOG_FILE=""
CLEANED_UP=0
SIGNAL_COUNT=0

cleanup() {
    if [ "${CLEANED_UP}" -eq 1 ]; then
        return 0
    fi
    CLEANED_UP=1

    if [ -n "${ASKPASS_SCRIPT}" ] && [ -f "${ASKPASS_SCRIPT}" ]; then
        rm -f "${ASKPASS_SCRIPT}"
    fi
    if [ -n "${SSH_LOG_FILE}" ] && [ -f "${SSH_LOG_FILE}" ]; then
        rm -f "${SSH_LOG_FILE}"
    fi

    if [ -n "${TUNNEL_PID}" ] && kill -0 "${TUNNEL_PID}" 2>/dev/null; then
        echo "[SSH Tunnel] Closing tunnel (pid=${TUNNEL_PID}, 127.0.0.1:${SANA_LOCAL_PORT} -> ${SANA_SSH_HOST}:${SANA_REMOTE_PORT})..." >&2
        kill -TERM -- "-${TUNNEL_PID}" 2>/dev/null || kill -TERM "${TUNNEL_PID}" 2>/dev/null || true
        for _ in $(seq 1 20); do
            if ! kill -0 "${TUNNEL_PID}" 2>/dev/null; then
                break
            fi
            sleep 0.1
        done
        if kill -0 "${TUNNEL_PID}" 2>/dev/null; then
            kill -KILL -- "-${TUNNEL_PID}" 2>/dev/null || kill -KILL "${TUNNEL_PID}" 2>/dev/null || true
        fi
        wait "${TUNNEL_PID}" 2>/dev/null || true
        echo "[SSH Tunnel] Tunnel closed." >&2
    fi
}

on_signal() {
    local sig="$1"
    local code="$2"
    SIGNAL_COUNT=$((SIGNAL_COUNT + 1))

    if [ -n "${CLIENT_PID}" ] && kill -0 "${CLIENT_PID}" 2>/dev/null; then
        if [ "${SIGNAL_COUNT}" -ge 2 ]; then
            echo "[Launcher] Second interrupt received; force-stopping client (pid=${CLIENT_PID})..." >&2
            kill -KILL "${CLIENT_PID}" 2>/dev/null || true
            wait "${CLIENT_PID}" 2>/dev/null || true
        else
            # Let the Python client stop the chassis (wz=0) and disconnect GalbotSDK cleanly first.
            kill "-${sig}" "${CLIENT_PID}" 2>/dev/null || true
            local ticks=$(( SANA_SHUTDOWN_TIMEOUT * 10 ))
            local i=0
            while [ "${i}" -lt "${ticks}" ] && kill -0 "${CLIENT_PID}" 2>/dev/null; do
                sleep 0.1
                i=$((i + 1))
            done
            if kill -0 "${CLIENT_PID}" 2>/dev/null; then
                echo "[Launcher] Client did not exit within ${SANA_SHUTDOWN_TIMEOUT}s; sending SIGTERM..." >&2
                kill -TERM "${CLIENT_PID}" 2>/dev/null || true
                for _ in $(seq 1 20); do
                    kill -0 "${CLIENT_PID}" 2>/dev/null || break
                    sleep 0.1
                done
            fi
            if kill -0 "${CLIENT_PID}" 2>/dev/null; then
                echo "[Launcher] Client still running; sending SIGKILL..." >&2
                kill -KILL "${CLIENT_PID}" 2>/dev/null || true
            fi
            wait "${CLIENT_PID}" 2>/dev/null || true
        fi
    fi
    cleanup
    exit "${code}"
}

trap cleanup EXIT
trap 'on_signal INT 130' INT
trap 'on_signal TERM 143' TERM
trap 'on_signal HUP 129' HUP

port_is_listening() {
    local port="$1"
    if command -v ss >/dev/null 2>&1; then
        ss -H -tln "sport = :${port}" 2>/dev/null | grep -qE "(127\.0\.0\.1|0\.0\.0\.0|\*|\[::1?\]):${port}\b"
    else
        "${PYTHON_BIN}" -c "import socket, sys; s = socket.socket(); s.settimeout(0.2); rc = s.connect_ex(('127.0.0.1', int(sys.argv[1]))); s.close(); sys.exit(0 if rc == 0 else 1)" "${port}"
    fi
}

if port_is_listening "${SANA_LOCAL_PORT}"; then
    echo "[ERROR] Local port 127.0.0.1:${SANA_LOCAL_PORT} is already in use. Stop the existing process or set SANA_LOCAL_PORT=<free_port>." >&2
    exit 1
fi

SSH_OPTS=(
    -N -4
    -p "${SANA_SSH_PORT}"
    -c "${SANA_SSH_CIPHER}"
    -o Compression=no
    -o IPQoS=lowdelay
    -o ExitOnForwardFailure=yes
    -o ServerAliveInterval=15
    -o ServerAliveCountMax=3
    -o TCPKeepAlive=yes
    -o StrictHostKeyChecking=accept-new
    -o ConnectTimeout="${SANA_SSH_CONNECT_TIMEOUT}"
    -L "127.0.0.1:${SANA_LOCAL_PORT}:127.0.0.1:${SANA_REMOTE_PORT}"
)

if [ -n "${SANA_SSH_KEY:-}" ]; then
    if [ ! -f "${SANA_SSH_KEY}" ]; then
        echo "[ERROR] SANA_SSH_KEY file not found: ${SANA_SSH_KEY}" >&2
        exit 1
    fi
    SSH_OPTS+=(-i "${SANA_SSH_KEY}" -o IdentitiesOnly=yes)
    if [ -z "${SANA_SSH_PASSWORD:-}" ]; then
        SSH_OPTS+=(-o BatchMode=yes)
    fi
elif [ -n "${SANA_SSH_PASSWORD:-}" ]; then
    SSH_OPTS+=(
        -o PubkeyAuthentication=no
        -o PreferredAuthentications=password,keyboard-interactive
        -o NumberOfPasswordPrompts=1
    )
else
    SSH_OPTS+=(-o BatchMode=yes)
fi

SSH_LOG_FILE="$(mktemp /tmp/sana_ssh_tunnel.XXXXXX.log)"
chmod 600 "${SSH_LOG_FILE}"

echo "[SSH Tunnel] Connecting ${SANA_SSH_USER}@${SANA_SSH_HOST}:${SANA_SSH_PORT} (127.0.0.1:${SANA_LOCAL_PORT} -> 127.0.0.1:${SANA_REMOTE_PORT})..." >&2

if [ -n "${SANA_SSH_PASSWORD:-}" ]; then
    # OpenSSH reads the password/passphrase from SSH_ASKPASS when detached from a tty via setsid;
    # the secret stays in the environment variable and is never written to disk or argv.
    ASKPASS_SCRIPT="$(mktemp /tmp/sana_ssh_askpass.XXXXXX)"
    chmod 700 "${ASKPASS_SCRIPT}"
    cat > "${ASKPASS_SCRIPT}" <<'EOF'
#!/bin/sh
printf '%s\n' "${SANA_SSH_PASSWORD}"
EOF
    setsid env \
        DISPLAY="none:0" \
        SSH_ASKPASS="${ASKPASS_SCRIPT}" \
        SSH_ASKPASS_REQUIRE="force" \
        SANA_SSH_PASSWORD="${SANA_SSH_PASSWORD}" \
        ssh "${SSH_OPTS[@]}" "${SANA_SSH_USER}@${SANA_SSH_HOST}" \
        </dev/null >"${SSH_LOG_FILE}" 2>&1 &
    TUNNEL_PID=$!
else
    setsid ssh "${SSH_OPTS[@]}" "${SANA_SSH_USER}@${SANA_SSH_HOST}" \
        </dev/null >"${SSH_LOG_FILE}" 2>&1 &
    TUNNEL_PID=$!
fi

# Wait until 127.0.0.1:${SANA_LOCAL_PORT} is actively listening (or fail fast if ssh exits).
DEADLINE=$(( $(date +%s) + SANA_SSH_CONNECT_TIMEOUT ))
READY=0
while [ "$(date +%s)" -le "${DEADLINE}" ]; do
    if ! kill -0 "${TUNNEL_PID}" 2>/dev/null; then
        echo "[ERROR] SSH tunnel exited unexpectedly during startup:" >&2
        cat "${SSH_LOG_FILE}" >&2 || true
        TUNNEL_PID=""
        exit 1
    fi
    if port_is_listening "${SANA_LOCAL_PORT}"; then
        READY=1
        break
    fi
    sleep 0.1
done

# Remove askpass helper immediately after the SSH handshake completes.
if [ -n "${ASKPASS_SCRIPT}" ] && [ -f "${ASKPASS_SCRIPT}" ]; then
    rm -f "${ASKPASS_SCRIPT}"
    ASKPASS_SCRIPT=""
fi

if [ "${READY}" -ne 1 ]; then
    echo "[ERROR] Timed out waiting ${SANA_SSH_CONNECT_TIMEOUT}s for SSH tunnel on 127.0.0.1:${SANA_LOCAL_PORT}." >&2
    cat "${SSH_LOG_FILE}" >&2 || true
    exit 1
fi

echo "[SSH Tunnel] Ready on 127.0.0.1:${SANA_LOCAL_PORT} (pid=${TUNNEL_PID})." >&2

EXTRA_ARGS=()
if [ "${HAS_HOST_ARG}" -eq 0 ]; then
    EXTRA_ARGS+=(--host 127.0.0.1)
fi
if [ "${HAS_PORT_ARG}" -eq 0 ]; then
    EXTRA_ARGS+=(--port "${SANA_LOCAL_PORT}")
fi

# Preserve interactive stdin (<&0) so the operator ENTER confirmation prompt works while bash
# holds the EXIT/INT/TERM traps to guarantee tunnel teardown.
env \
    LD_LIBRARY_PATH="${GALBOT_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    PYTHONPATH="${REPO_ROOT}:${GALBOT_LIB}${PYTHONPATH:+:${PYTHONPATH}}" \
    "${PYTHON_BIN}" -m sana_robot.deploy.galbot_g1.client "${EXTRA_ARGS[@]}" "$@" <&0 &
CLIENT_PID=$!

CLIENT_RC=0
wait "${CLIENT_PID}" || CLIENT_RC=$?
CLIENT_PID=""
exit "${CLIENT_RC}"
