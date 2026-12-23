#!/usr/bin/env bash
# run.sh —— 設定前置作業 (run:setup): 只準備這台機器的設定樹與工作區連結; 不安裝、不啟動服務。
# 冪等 (idempotent): 可重複執行, 已存在的檔案與目錄不覆寫。
set -euo pipefail

APP_NAME="surf_analysis"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_DIR="${HOME}/.config/${APP_NAME}"
LINK_PATH="${REPO_DIR}/tmp/config"

mkdir -p "${CONFIG_DIR}/data" "${CONFIG_DIR}/logs" "${REPO_DIR}/tmp"

if [[ -e "${LINK_PATH}" && ! -L "${LINK_PATH}" ]]; then
    echo "run:setup 中止: ${LINK_PATH} 已存在且不是 symlink; 請先確認內容後移除。" >&2
    exit 1
fi

ln -sfn "${CONFIG_DIR}" "${LINK_PATH}"

echo "symlink ${LINK_PATH} -> $(readlink "${LINK_PATH}")"
