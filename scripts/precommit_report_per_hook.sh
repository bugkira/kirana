#!/usr/bin/env bash
# Запуск каждого pre-commit хука по отдельности с записью результата в свой файл.
# Запускать из корня репозитория: ./scripts/precommit_report_per_hook.sh
# Отчёты пишутся в reports/lint/precommit/

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OUT_DIR="${OUT_DIR:-reports/lint/precommit}"
mkdir -p "$OUT_DIR"

CONFIG=".pre-commit-config.yaml"
if [[ ! -f "$CONFIG" ]]; then
  echo "Не найден $CONFIG. Запускайте из корня репозитория." >&2
  exit 1
fi

# Список id хуков из конфига
HOOK_IDS=()
while IFS= read -r id; do
  [[ -n "$id" ]] && HOOK_IDS+=("$id")
done < <(grep -E '^\s+-\s+id:' "$CONFIG" | sed 's/.*id: *//;s/ .*//')

echo "Отчёты по каждому хуку пишутся в $OUT_DIR/"
echo "Хуков: ${#HOOK_IDS[@]}"
echo ""

SUMMARY_FILE="$OUT_DIR/_summary.txt"
echo "Pre-commit: отчёт по хукам — $(date -Iseconds)" > "$SUMMARY_FILE"
echo "" >> "$SUMMARY_FILE"

i=0
for hook_id in "${HOOK_IDS[@]}"; do
  i=$((i + 1))
  safe_name="${hook_id//\//-}"
  report="$OUT_DIR/${safe_name}.txt"
  echo "[$i/${#HOOK_IDS[@]}] $hook_id → $report"
  set +e
  output=$(NO_COLOR=1 pre-commit run "$hook_id" --all-files 2>&1)
  ec=$?
  set -e
  {
    echo "=== pre-commit run $hook_id --all-files ==="
    echo "Дата: $(date -Iseconds)"
    echo "Exit code: $ec"
    echo ""
    echo "$output" | sed 's/\x1b\[[0-9;]*m//g'
  } > "$report"
  if [[ $ec -eq 0 ]]; then status="OK"; else status="FAIL"; fi
  echo "  $status"
  printf "  %-20s %s\n" "$hook_id" "$status" >> "$SUMMARY_FILE"
done

echo ""
echo "Итог: папка $OUT_DIR/"
echo "  Сводка: $SUMMARY_FILE"
echo "  По одному файлу на хук: ${OUT_DIR}/<hook_id>.txt"
echo ""
echo "Пример: cat $OUT_DIR/ruff.txt  или  cat $OUT_DIR/flake8.txt"
