#!/usr/bin/env bash
# ============================================================
# 知识库还原（配合 backup_knowledge.sh 的产物）
#
# 用法：
#   ./restore_knowledge.sh --backup /data/backups/aks/<时间戳目录> \
#       --env /path/to/.env [--yes]
#
# 行为（默认交互确认，--yes 跳过）：
#   MySQL   gzip 解压整库导入（覆盖目标库现有表）
#   Mongo   --archive --drop 按集合覆盖
#   MinIO   备份目录 mirror 回 bucket（新增/覆盖，不删除多余对象；
#           需要严格镜像可加 --remove 手动执行）
#   Milvus  存在 milvus-backup 备份时提示还原命令（名称见 MANIFEST）
#
# 注意：还原目标库现有同库数据会被覆盖，先停 AKS API/workers
#       再执行，完成后启动服务。
# ============================================================
set -euo pipefail

BACKUP_DIR=""
ENV_FILE=".env"
ASSUME_YES=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backup) BACKUP_DIR="$2"; shift 2 ;;
    --env) ENV_FILE="$2"; shift 2 ;;
    --yes) ASSUME_YES=1; shift ;;
    *) echo "未知参数: $1"; exit 1 ;;
  esac
done

[[ -d "$BACKUP_DIR" ]] || { echo "❌ 备份目录不存在: $BACKUP_DIR"; exit 1; }
[[ -f "$ENV_FILE" ]] || { echo "❌ .env 不存在: $ENV_FILE"; exit 1; }

for cmd in mysql mongorestore mc; do
  command -v "$cmd" >/dev/null 2>&1 || { echo "❌ 缺少客户端: $cmd"; exit 1; }
done

# ---------- 安全加载环境（同 backup_knowledge.sh：不 source，防密码特殊字符） ----------
load_env() {
  local f="$1" line key val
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
: "${MYSQL_HOST:?}"; : "${MYSQL_DATABASE:?}"; : "${MYSQL_USER:?}"; : "${MYSQL_PASSWORD:?}"
: "${MONGODB_HOST:?}"; : "${MONGODB_DATABASE:?}"
: "${MONGODB_USER:?}"; : "${MONGODB_PASSWORD:?}"
: "${MINIO_ENDPOINT:?}"; : "${MINIO_ACCESS_KEY:?}"; : "${MINIO_SECRET_KEY:?}"

MYSQL_DUMP="${BACKUP_DIR}/mysql_${MYSQL_DATABASE}.sql.gz"
MONGO_ARCHIVE="${BACKUP_DIR}/mongo_${MONGODB_DATABASE}.archive.gz"
[[ -f "$MYSQL_DUMP" ]] || { echo "❌ 缺 MySQL 备份: $MYSQL_DUMP"; exit 1; }
[[ -f "$MONGO_ARCHIVE" ]] || { echo "❌ 缺 Mongo 备份: $MONGO_ARCHIVE"; exit 1; }

cat "${BACKUP_DIR}/MANIFEST.txt" 2>/dev/null || true
if [[ "$ASSUME_YES" -ne 1 ]]; then
  read -rp "将覆盖 ${MYSQL_DATABASE}(MySQL) / ${MONGODB_DATABASE}(Mongo) 现有数据并 mirror MinIO，确认? [y/N] " ans
  [[ "$ans" == "y" || "$ans" == "Y" ]] || exit 1
fi

# ---------- 1. MySQL ----------
echo "==> [1/3] 还原 MySQL ${MYSQL_DATABASE}"
MYSQL_PORT="${MYSQL_PORT:-3306}"
gzip -dc "$MYSQL_DUMP" | mysql -h"$MYSQL_HOST" -P"$MYSQL_PORT" -u"$MYSQL_USER" -p"$MYSQL_PASSWORD" "$MYSQL_DATABASE"
echo "MySQL 导入完成"

# ---------- 2. MongoDB（--drop：备份里有的集合先清空再灌） ----------
echo "==> [2/3] 还原 MongoDB ${MONGODB_DATABASE}"
MONGO_PORT="${MONGODB_PORT:-27017}"
mongorestore --host "$MONGODB_HOST" --port "$MONGO_PORT" \
  --username "$MONGODB_USER" --password "$MONGODB_PASSWORD" \
  --authenticationDatabase "${MONGODB_AUTH_SOURCE:-admin}" \
  --archive="$MONGO_ARCHIVE" --gzip --drop \
  --db "$MONGODB_DATABASE" --nsFrom "${MONGODB_DATABASE}.*" --nsTo "${MONGODB_DATABASE}.*"
echo "Mongo 导入完成"

# ---------- 3. MinIO ----------
echo "==> [3/3] 还原 MinIO"
mc alias set aks_restore "http://${MINIO_ENDPOINT}" "$MINIO_ACCESS_KEY" "$MINIO_SECRET_KEY" >/dev/null
for bkdir in "${BACKUP_DIR}"/minio/*/; do
  bk="$(basename "$bkdir")"
  mc mirror "$bkdir" "aks_restore/${bk}" >/dev/null
  echo "MinIO ${bk}: mirror 完成"
done

# ---------- Milvus（提示手工步骤） ----------
grep -q "Milvus: 备份名" "${BACKUP_DIR}/MANIFEST.txt" 2>/dev/null && \
  echo "ℹ️ Milvus 备份存在，手工执行: milvus-backup restore -n <MANIFEST 中的备份名>"
echo "✅ 还原完成。启动 AKS 服务后按 MANIFEST 行数核对，并抽查一个文件可预览可问答。"
