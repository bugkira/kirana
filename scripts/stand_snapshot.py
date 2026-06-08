#!/usr/bin/env python3
"""Снимок / восстановление стенда Kirana: в первую очередь PostgreSQL (полное состояние пайплайна в БД).

Elasticsearch и Qdrant хранят тексты чанков и векторы — без них RAG и profile-снапшот по ES
не совпадут с «золотым» состоянием. Полный стенд: save/restore с --export-es / --import-es;
Qdrant — --trigger-qdrant-snapshot при save (см. docs/infra/README.md).

Примеры::

    poetry run python scripts/stand_snapshot.py save --label preprod-pushkin
    poetry run python scripts/stand_snapshot.py restore --label preprod-pushkin --yes

Переменные окружения (или .env в корне репозитория): POSTGRES_URL; ELASTICSEARCH_HOSTS (или
HOST+PORT) для --export-es / --import-es; опционально QDRANT_* для --trigger-qdrant-snapshot.
Выгрузка ES через elasticdump (npx elasticdump@latest или бинарник в PATH).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote, unquote, urlparse, urlunparse

# Индексы Kirana (см. kirana.database.elastic_search.client)
KIRANA_ES_INDEX_NAMES: tuple[str, ...] = (
    "chunks",
    "summaries",
    "entities",
    "structural_units_text",
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _load_dotenv() -> dict[str, str | None]:
    try:
        from dotenv import dotenv_values
    except ImportError:
        return {}
    env_path = _repo_root() / ".env"
    raw = dotenv_values(env_path)
    return {k: v for k, v in raw.items() if v is not None and str(v).strip() != ""}


def _es_public_base(dot: dict[str, str | None]) -> str:
    url = (os.environ.get("ELASTICSEARCH_HOSTS") or dot.get("ELASTICSEARCH_HOSTS") or "").strip()
    if url:
        return url.split(",")[0].strip()
    host = (os.environ.get("ELASTICSEARCH_HOST") or dot.get("ELASTICSEARCH_HOST") or "127.0.0.1").strip()
    port = (os.environ.get("ELASTICSEARCH_PORT") or dot.get("ELASTICSEARCH_PORT") or "9200").strip()
    return f"http://{host}:{port}"


def _es_request(url: str, method: str, dot: dict[str, str | None]) -> urllib.request.Request:
    req = urllib.request.Request(url, method=method)
    ak = (os.environ.get("ELASTICSEARCH_API_KEY") or dot.get("ELASTICSEARCH_API_KEY") or "").strip()
    user = (os.environ.get("ELASTICSEARCH_USERNAME") or dot.get("ELASTICSEARCH_USERNAME") or "").strip()
    password = (os.environ.get("ELASTICSEARCH_PASSWORD") or dot.get("ELASTICSEARCH_PASSWORD") or "").strip()
    if ak:
        req.add_header("Authorization", f"ApiKey {ak}")
    elif user:
        tok = base64.b64encode(f"{user}:{password}".encode()).decode()
        req.add_header("Authorization", f"Basic {tok}")
    return req


def _es_index_exists(base: str, index: str, dot: dict[str, str | None]) -> bool:
    url = f"{base.rstrip('/')}/{index}"
    req = _es_request(url, "HEAD", dot)
    try:
        urllib.request.urlopen(req, timeout=30)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise
    else:
        return True


def _es_delete_index(base: str, index: str, dot: dict[str, str | None]) -> None:
    url = f"{base.rstrip('/')}/{index}"
    req = _es_request(url, "DELETE", dot)
    try:
        urllib.request.urlopen(req, timeout=120)
    except urllib.error.HTTPError as e:
        if e.code not in (404, 200):
            raise


def _elasticdump_input_url(base: str, index: str, dot: dict[str, str | None]) -> tuple[str, list[str]]:
    """URL для --input/--output elasticdump и доп. флаги (например ApiKey)."""
    in_url = f"{base.rstrip('/')}/{index}"
    ak = (os.environ.get("ELASTICSEARCH_API_KEY") or dot.get("ELASTICSEARCH_API_KEY") or "").strip()
    user = (os.environ.get("ELASTICSEARCH_USERNAME") or dot.get("ELASTICSEARCH_USERNAME") or "").strip()
    password = (os.environ.get("ELASTICSEARCH_PASSWORD") or dot.get("ELASTICSEARCH_PASSWORD") or "").strip()
    if ak:
        hdr = json.dumps({"Authorization": f"ApiKey {ak}"})
        return in_url, [f"--headers={hdr}"]
    if user:
        p = urlparse(base)
        host = p.hostname or "127.0.0.1"
        port = p.port or 9200
        scheme = p.scheme or "http"
        netloc = f"{quote(user, safe='')}:{quote(password, safe='')}@{host}:{port}"
        auth_base = urlunparse((scheme, netloc, "", "", "", ""))
        return f"{auth_base}/{index}", []
    return in_url, []


def _resolve_elasticdump_invocation() -> list[str]:
    exe = shutil.which("elasticdump")
    if exe:
        return [exe]
    npx = shutil.which("npx")
    if not npx:
        msg = "Для --export-es / --import-es нужен npx (Node.js) или elasticdump в PATH"
        raise SystemExit(msg)
    return [npx, "--yes", "elasticdump@latest"]


def _run_elasticdump(
    *,
    input_ref: str,
    output_ref: str,
    dump_type: str,
    extra_args: list[str],
    timeout: int,
) -> None:
    argv = [
        *_resolve_elasticdump_invocation(),
        f"--input={input_ref}",
        f"--output={output_ref}",
        f"--type={dump_type}",
        *extra_args,
    ]
    print("Выполняю:", argv[0], "…", dump_type, flush=True)
    subprocess.run(argv, check=True, timeout=timeout)


def cmd_export_elasticsearch(slot: Path, dot: dict[str, str | None], timeout_data: int = 3600) -> dict[str, object]:
    base = _es_public_base(dot)
    es_dir = slot / "elasticsearch"
    es_dir.mkdir(parents=True, exist_ok=True)
    exported: list[str] = []
    for index in KIRANA_ES_INDEX_NAMES:
        if not _es_index_exists(base, index, dot):
            print(f"ES: индекс «{index}» нет — пропуск", flush=True)
            continue
        in_url, in_extra = _elasticdump_input_url(base, index, dot)
        map_path = es_dir / f"{index}_mapping.json"
        data_path = es_dir / f"{index}_data.json"
        _run_elasticdump(
            input_ref=in_url,
            output_ref=str(map_path),
            dump_type="mapping",
            extra_args=in_extra,
            timeout=min(timeout_data, 300),
        )
        _run_elasticdump(
            input_ref=in_url,
            output_ref=str(data_path),
            dump_type="data",
            extra_args=in_extra,
            timeout=timeout_data,
        )
        exported.append(index)
    if not exported:
        return {"error": "ни один из ожидаемых индексов не найден в кластере", "base": base}
    return {"base": base, "indices": exported, "directory": es_dir.name}


def cmd_import_elasticsearch(slot: Path, dot: dict[str, str | None], timeout_data: int = 3600) -> None:
    base = _es_public_base(dot)
    es_dir = slot / "elasticsearch"
    if not es_dir.is_dir():
        msg = f"Нет каталога {es_dir}"
        raise SystemExit(msg)
    for path in sorted(es_dir.glob("*_mapping.json")):
        index = path.name.removesuffix("_mapping.json")
        data_path = es_dir / f"{index}_data.json"
        if not data_path.is_file():
            print(f"ES: нет {data_path.name} для {index}, пропуск", flush=True)
            continue
        out_url, out_extra = _elasticdump_input_url(base, index, dot)
        print(f"ES: восстановление индекса «{index}» …", flush=True)
        _es_delete_index(base, index, dot)
        _run_elasticdump(
            input_ref=str(path),
            output_ref=out_url,
            dump_type="mapping",
            extra_args=out_extra,
            timeout=min(timeout_data, 300),
        )
        _run_elasticdump(
            input_ref=str(data_path),
            output_ref=out_url,
            dump_type="data",
            extra_args=out_extra,
            timeout=timeout_data,
        )


def _parse_postgres_url(url: str) -> tuple[str, int, str, str, str]:
    if not url or not isinstance(url, str):
        msg = "Нужен POSTGRES_URL (postgresql+asyncpg://...)"
        raise ValueError(msg)
    normalized = url.replace("postgresql+asyncpg://", "postgresql://", 1)
    parsed = urlparse(normalized)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 5432
    user = unquote(parsed.username or "")
    password = unquote(parsed.password or "")
    path = (parsed.path or "/").lstrip("/").split("?")[0]
    dbname = path or "db"
    if not user:
        msg = "В POSTGRES_URL не указан пользователь"
        raise ValueError(msg)
    return host, port, user, password, dbname


def _require_pg_tools(tool: str) -> str:
    path = shutil.which(tool)
    if not path:
        msg = f"Не найден {tool} в PATH (установите postgresql-client)"
        raise SystemExit(msg)
    return path


def _pg_dump_via_docker(container: str, user: str, dbname: str, dump_path: Path) -> None:
    """Дамп с сервера через pg_dump внутри контейнера (версия совпадает с сервером)."""
    remote = "/tmp/kirana_stand.dump"
    inner = [
        "docker",
        "exec",
        container,
        "pg_dump",
        "-U",
        user,
        "-Fc",
        "-f",
        remote,
        dbname,
    ]
    print("Выполняю:", " ".join(inner[:4] + ["…", "pg_dump", "-U", user, "-Fc", "-f", remote, dbname]), flush=True)
    subprocess.run(inner, check=True)
    subprocess.run(["docker", "cp", f"{container}:{remote}", str(dump_path)], check=True)
    subprocess.run(["docker", "exec", container, "rm", "-f", remote], check=False)


def _pg_restore_via_docker(container: str, user: str, dbname: str, dump_path: Path) -> int:
    remote = "/tmp/kirana_stand_restore.dump"
    subprocess.run(["docker", "cp", str(dump_path), f"{container}:{remote}"], check=True)
    inner = [
        "docker",
        "exec",
        container,
        "pg_restore",
        "--clean",
        "--if-exists",
        "-U",
        user,
        "-d",
        dbname,
        remote,
    ]
    print("Выполняю pg_restore в контейнере …", flush=True)
    proc = subprocess.run(inner, check=False)
    subprocess.run(["docker", "exec", container, "rm", "-f", remote], check=False)
    return int(proc.returncode)


def cmd_save(args: argparse.Namespace) -> int:
    dot = _load_dotenv()
    url = os.environ.get("POSTGRES_URL") or dot.get("POSTGRES_URL") or ""
    host, port, user, password, dbname = _parse_postgres_url(str(url))

    root = Path(args.backup_root).expanduser().resolve()
    slot = root / args.label
    slot.mkdir(parents=True, exist_ok=True)

    dump_path = slot / "kirana_pg.dump"

    if args.pg_docker:
        _pg_dump_via_docker(args.pg_docker, user, dbname, dump_path)
    else:
        _require_pg_tools("pg_dump")
        env = os.environ.copy()
        env["PGPASSWORD"] = password
        cmd = [
            "pg_dump",
            "-h",
            host,
            "-p",
            str(port),
            "-U",
            user,
            "-Fc",
            "-f",
            str(dump_path),
            dbname,
        ]
        print("Выполняю:", " ".join(cmd[:8] + ["-f", str(dump_path), dbname]), flush=True)
        subprocess.run(cmd, env=env, check=True)

    manifest: dict = {
        "created_at": datetime.now(UTC).isoformat(),
        "label": args.label,
        "postgres": {"host": host, "port": port, "database": dbname, "dump": dump_path.name},
        "notes": [
            "PostgreSQL: kirana_pg.dump. Полный стенд: --export-es / --import-es; Qdrant — отдельно.",
        ],
    }
    if args.export_es:
        es_info = cmd_export_elasticsearch(slot, dot)
        manifest["elasticsearch"] = es_info
        if isinstance(es_info, dict) and es_info.get("error"):
            print(f"Ошибка выгрузки ES: {es_info['error']}", file=sys.stderr)
            return 1
        manifest["notes"].append(
            "Elasticsearch: каталог elasticsearch/, elasticdump (mapping + data по индексу).",
        )
    if args.trigger_qdrant_snapshot:
        q_host = os.environ.get("QDRANT_HOST") or dot.get("QDRANT_HOST") or "127.0.0.1"
        q_port = int(os.environ.get("QDRANT_PORT") or dot.get("QDRANT_PORT") or "6333")
        coll = os.environ.get("QDRANT_COLLECTION_NAME") or dot.get("QDRANT_COLLECTION_NAME") or "kirana_chunks_default"
        snap_url = f"http://{q_host}:{q_port}/collections/{coll}/snapshots"
        curl = shutil.which("curl")
        if not curl:
            print("curl не найден — пропуск Qdrant snapshot", flush=True)
            manifest["qdrant"] = {"error": "curl not found"}
        else:
            try:
                proc = subprocess.run(
                    [
                        curl,
                        "-sS",
                        "-X",
                        "POST",
                        snap_url,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                body = json.loads(proc.stdout) if proc.stdout.strip() else {}
                manifest["qdrant"] = {
                    "request": snap_url,
                    "response": body,
                    "curl_exit": proc.returncode,
                    "curl_stderr": proc.stderr[:2000] if proc.stderr else "",
                }
                print("Qdrant snapshot:", body, flush=True)
            except (TimeoutError, json.JSONDecodeError, OSError) as e:
                print("Qdrant snapshot не создан:", e, flush=True)
                manifest["qdrant"] = {"error": str(e)}

    (slot / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Готово: {slot}", flush=True)
    return 0


def cmd_restore(args: argparse.Namespace) -> int:
    dot = _load_dotenv()
    url = os.environ.get("POSTGRES_URL") or dot.get("POSTGRES_URL") or ""
    host, port, user, password, dbname = _parse_postgres_url(str(url))

    root = Path(args.backup_root).expanduser().resolve()
    slot = root / args.label
    dump_path = slot / "kirana_pg.dump"
    if not dump_path.is_file():
        print(f"Нет файла {dump_path}", file=sys.stderr)
        return 2

    if not args.yes:
        print("Добавьте --yes для деструктивного восстановления (pg_restore --clean в существующую БД).")
        return 1

    if args.pg_docker:
        rc = _pg_restore_via_docker(args.pg_docker, user, dbname, dump_path)
    else:
        _require_pg_tools("pg_restore")
        env = os.environ.copy()
        env["PGPASSWORD"] = password
        cmd = [
            "pg_restore",
            "--clean",
            "--if-exists",
            "-h",
            host,
            "-p",
            str(port),
            "-U",
            user,
            "-d",
            dbname,
            str(dump_path),
        ]
        print("Выполняю pg_restore --clean --if-exists …", flush=True)
        rc = subprocess.run(cmd, env=env, check=False).returncode
    # pg_restore часто возвращает 1 при предупреждениях; 0 — полный успех
    if rc not in (0, 1):
        return rc
    if args.import_es:
        cmd_import_elasticsearch(slot, dot)
    print(
        "PostgreSQL восстановлен."
        + (" Elasticsearch импортирован из elasticsearch/." if args.import_es else "")
        + " Qdrant при необходимости отдельно (--trigger-qdrant-snapshot при save).",
        flush=True,
    )
    return 0


def cmd_export_es_only(args: argparse.Namespace) -> int:
    dot = _load_dotenv()
    root = Path(args.backup_root).expanduser().resolve()
    slot = root / args.label
    if not slot.is_dir():
        print(f"Нет каталога снимка: {slot}", file=sys.stderr)
        return 2
    info = cmd_export_elasticsearch(slot, dot)
    if info.get("error"):
        print(f"Ошибка выгрузки ES: {info['error']}", file=sys.stderr)
        return 1
    manifest_path = slot / "manifest.json"
    if manifest_path.is_file():
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        man["elasticsearch"] = info
        man.setdefault("notes", [])
        note = "Elasticsearch обновлён (export-es): каталог elasticsearch/."
        if note not in man["notes"]:
            man["notes"].append(note)
        manifest_path.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Elasticsearch выгружен в {slot / 'elasticsearch'}", flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Снимки стенда Kirana (PostgreSQL + опции)")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("save", help="Сохранить pg_dump -Fc в каталог")
    ps.add_argument("--label", required=True, help="Имя снимка, например preprod-20260402")
    ps.add_argument(
        "--backup-root",
        default=str(_repo_root() / "stand-backups"),
        help="Корень каталога снимков (по умолчанию stand-backups/)",
    )
    ps.add_argument(
        "--trigger-qdrant-snapshot",
        action="store_true",
        help="POST /collections/.../snapshots (файл остаётся в storage Qdrant)",
    )
    ps.add_argument(
        "--pg-docker",
        default=None,
        metavar="CONTAINER",
        help="Дамп через docker exec CONTAINER (если pg_dump на хосте старше сервера)",
    )
    ps.add_argument(
        "--export-es",
        action="store_true",
        help="Выгрузить индексы ES (elasticdump: mapping+data) в elasticsearch/",
    )
    ps.set_defaults(func=cmd_save)

    pr = sub.add_parser("restore", help="Восстановить из pg_dump (-Fc)")
    pr.add_argument("--label", required=True, help="Имя снимка")
    pr.add_argument(
        "--backup-root",
        default=str(_repo_root() / "stand-backups"),
        help="Корень каталога снимков",
    )
    pr.add_argument("--yes", action="store_true", help="Подтвердить деструктивное восстановление")
    pr.add_argument(
        "--pg-docker",
        default=None,
        metavar="CONTAINER",
        help="Восстановление через docker exec (если pg_restore на хосте не тянет формат дампа)",
    )
    pr.add_argument(
        "--import-es",
        action="store_true",
        help="После PG: импорт elasticsearch/ через elasticdump (индексы будут удалены и пересозданы)",
    )
    pr.set_defaults(func=cmd_restore)

    pe = sub.add_parser(
        "export-es",
        help="Только выгрузить ES в существующий каталог stand-backups/<label>/ (без pg_dump)",
    )
    pe.add_argument("--label", required=True)
    pe.add_argument(
        "--backup-root",
        default=str(_repo_root() / "stand-backups"),
        help="Корень каталога снимков",
    )
    pe.set_defaults(func=cmd_export_es_only)

    args = p.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
