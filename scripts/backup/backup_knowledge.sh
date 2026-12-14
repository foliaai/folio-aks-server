#!/usr/bin/env bash
# ============================================================
# 知识库全量备份（MySQL + MongoDB + MinIO [+ Milvus]）
#
# 目标：可完全还原。四类数据互相引用，为最小完整集：
#   MySQL  文件树/权限/chunk·section 元数据/会话/团队
#   Mongo  元素内容/chunk 内容/section 摘要/对话消息
#   MinIO  源文件本体（不可再生）+ 图片元素
#   Milvus 向量索引（可选；不备则恢复后需重传文件重建索引）
#   Kafka/Redis 瞬态数据不备份（恢复后自愈）。
#
# 用法（在能连到各服务且装有客户端的机器上运行，推荐数据主机）：
#   ./backup_knowledge.sh --env /path/to/.env \
#       --out /data/backups \
#       --buckets dev-default,agent-workspace \
#       --keep 7
#
# 依赖：mysqldump / mongodump / mc（缺失即报错退出；
#       milvus-backup 可选，缺失仅 WARN 跳过向量备份）
# ============================================================
set -euo pipefail

ENV_FILE=".env"
OUT_ROOT="/data/backups/aks"
BUCKETS=""
KEEP=7

while [[ $# -gt 0 ]]; do
  case "$1" in
    --env) ENV_FILE="$2"; shift 2 ;;
    --out) OUT_ROOT="$2"; shift 2 ;;
    --buckets) BUCKETS="$2"; shift 2 ;;
    --keep) KEEP="$2"; shift 2 ;;
    *) echo "未知参数: $1"; exit 1 ;;
  esac
done

# ---------- 依赖检测 ----------
for cmd in mysqldump mongodump mc; do
  command -v "$cmd" >/dev/null 2>&1 || { echo "❌ 缺少客户端: $cmd"; exit 1; }
done
MILVUS_BACKUP="$(command -v milvus-backup || true)"

# ---------- 加载环境（安全解析，复用 AKS .env，避免第二份连接配置） ----------
# 不用 source：.env 值含 & 空格 $ 等字符时会被 bash 当语法执行（如密码 root&xx
# 会被截断+后半截当命令跑）。逐行解析，仅接受白名单前缀的 KEY=VALUE，
# 值不做任何求值，成对引号剥掉。
load_env() {
  local f="$1" line key val
  [[ -f "$f" ]] || { echo "❌ .env 不存在: $f"; exit 1; }
  while IFS= read -r line || [[ -n "$line" ]]; do
    [[ "$line" =~ ^[[:space:]]*(#|$) ]] && continue
    key="${line%%=*}"; val="${line#*=}"
    [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    case "$key" in
      MYSQL_*|MONGODB_*|MINIO_*|MILVUS_*)
        if [[ "${#val}" -ge 2 && ( "${val:0:1}" == '"' && "${val: -1}" == '"' \
           || "${val:0:1}" == "'" && "${val: -1}" == "'" ) ]]; then
          val="${val:1:${#val}-2}"
        fi
        printf -v "$key" '%s' "$val"
        ;;
    esac
  done < "$f"
}

load_env "$ENV_FILE"

: "${MYSQL_HOST:?MYSQL_HOST 未设置}"
: "${MYSQL_DATABASE:?}"; : "${MYSQL_USER:?}"; : "${MYSQL_PASSWORD:?}"
: "${MONGODB_HOST:?}"; : "${MONGODB_DATABASE:?}"
: "${MONGODB_USER:?}"; : "${MONGODB_PASSWORD:?}"
: "${MINIO_ENDPOINT:?}"; : "${MINIO_ACCESS_KEY:?}"; : "${MINIO_SECRET_KEY:?}"
[[ -n "$BUCKETS" ]] || BUCKETS="${MINIO_BUCKET:?--buckets 未指定且 .env 无 MINIO_BUCKET}"

TS="$(date +%Y%m%d_%H%M%S)"
BACKUP_DIR="${OUT_ROOT}/${TS}"
mkdir -p "$BACKUP_DIR"
MANIFEST="${BACKUP_DIR}/MANIFEST.txt"
echo "知识库备份 ${TS}" > "$MANIFEST"
echo "库: MySQL=${MYSQL_DATABASE} Mongo=${MONGODB_DATABASE} Milvus=${MILVUS_DATABASE:-default}" >> "$MANIFEST"

echo "==> 备份目录: ${BACKUP_DIR}"

# ---------- 1. MySQL（--single-transaction: InnoDB 一致性快照不锁表） ----------
echo "==> [1/4] MySQL ${MYSQL_DATABASE}"
MYSQL_PORT="${MYSQL_PORT:-3306}"
mysqldump -h"$MYSQL_HOST" -P"$MYSQL_PORT" -u"$MYSQL_USER" -p"$MYSQL_PASSWORD" \
  --single-transaction --routines --triggers --events --set-gtid-purged=OFF \
  "$MYSQL_DATABASE" | gzip > "${BACKUP_DIR}/mysql_${MYSQL_DATABASE}.sql.gz"
mysql_rows=$(gzip -dc "${BACKUP_DIR}/mysql_${MYSQL_DATABASE}.sql.gz" | wc -c)
echo "MySQL: $(du -h "${BACKUP_DIR}/mysql_${MYSQL_DATABASE}.sql.gz" | cut -f1), 解压 ${mysql_rows} 字节" | tee -a "$MANIFEST"

# ---------- 2. MongoDB（--archive 单文件 + gzip） ----------
echo "==> [2/4] MongoDB ${MONGODB_DATABASE}"
MONGO_PORT="${MONGODB_PORT:-27017}"
MONGO_AUTH_DB="${MONGODB_AUTH_SOURCE:-admin}"
mongodump --host "$MONGODB_HOST" --port "$MONGO_PORT" \
  --username "$MONGODB_USER" --password "$MONGODB_PASSWORD" --authenticationDatabase "$MONGO_AUTH_DB" \
  --db "$MONGODB_DATABASE" --gzip --archive="${BACKUP_DIR}/mongo_${MONGODB_DATABASE}.archive.gz"
echo "Mongo: $(du -h "${BACKUP_DIR}/mongo_${MONGODB_DATABASE}.archive.gz" | cut -f1)" | tee -a "$MANIFEST"

# ---------- 3. MinIO（mc mirror 在线拉取，不停机安全） ----------
echo "==> [3/4] MinIO buckets: ${BUCKETS}"
mc alias set aks_backup "http://${MINIO_ENDPOINT}" "$MINIO_ACCESS_KEY" "$MINIO_SECRET_KEY" >/dev/null
IFS=',' read -ra BK_ARR <<< "$BUCKETS"
for bk in "${BK_ARR[@]}"; do
  mc mirror "aks_backup/${bk}" "${BACKUP_DIR}/minio/${bk}" >/dev/null
  n=$(find "${BACKUP_DIR}/minio/${bk}" -type f | wc -l)
  echo "MinIO ${bk}: ${n} 对象, $(du -sh "${BACKUP_DIR}/minio/${bk}" | cut -f1)" | tee -a "$MANIFEST"
done

# ---------- 4. Milvus（可选；官方 milvus-backup 工具） ----------
if [[ -n "$MILVUS_BACKUP" ]]; then
  echo "==> [4/4] Milvus ${MILVUS_DATABASE:-default}"
  MBACK_NAME="aks_${TS}"
  if "$MILVUS_BACKUP" create -n "$MBACK_NAME" >/dev/null 2>&1; then
    echo "Milvus: 备份名 ${MBACK_NAME}（存于 milvus-backup 配置的目标存储，见其 backup.yaml）" | tee -a "$MANIFEST"
  else
    echo "Milvus: 备份命令失败，向量未备份（恢复后需重传文件重建索引）" | tee -a "$MANIFEST"
  fi
else
  echo "==> [4/4] 跳过 Milvus（未安装 milvus-backup；恢复后需重传文件重建向量索引）" | tee -a "$MANIFEST"
fi

# ---------- 汇总 + 轮转 ----------
TOTAL="$(du -sh "$BACKUP_DIR" | cut -f1)"
echo "总计: ${TOTAL}" | tee -a "$MANIFEST"
echo "✅ 备份完成: ${BACKUP_DIR} (${TOTAL})"

# 按 timestamp 目录名保留最近 KEEP 份
ls -1d "${OUT_ROOT}"/20* 2>/dev/null | sort | head -n -"$KEEP" | while read -r old; do
  echo "轮转删除: ${old}"
  rm -rf "$old"
done
