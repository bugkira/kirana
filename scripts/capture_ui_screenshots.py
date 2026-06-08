#!/usr/bin/env python3
"""Capture Kirana Streamlit UI screenshots for VKR appendix D.

Output defaults to 123/latex/DIPLOMA/images/ui_screenshots/ (LaTeX-facing path).
Script lives in linter_polygon/scripts/ next to other automation.

Usage:
  python3 linter_polygon/scripts/capture_ui_screenshots.py
  KIRANA_UI_URL=http://127.0.0.1:8501 python3 linter_polygon/scripts/capture_ui_screenshots.py
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from urllib.error import URLError
from urllib.request import urlopen

try:
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright
except ImportError:
    print("playwright is required: pip install playwright && playwright install chromium", file=sys.stderr)
    sys.exit(1)

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = None  # type: ignore[misc, assignment]

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
WORKSPACE_ROOT = REPO_ROOT.parent
DEFAULT_OUTPUT = WORKSPACE_ROOT / "123" / "latex" / "DIPLOMA" / "images" / "ui_screenshots"
MOCKS_DIR = SCRIPT_DIR / "ui_screenshot_mocks"
MENU_IFRAME = 'iframe[title="streamlit_option_menu.option_menu"]'

CaptureMode = Literal["live", "mock", "placeholder"]


@dataclass
class ScreenResult:
    key: str
    filename: str
    mode: CaptureMode
    note: str = ""


@dataclass
class RunReport:
    ui_url: str
    api_reachable: bool
    ui_reachable: bool
    output_dir: str
    screens: list[ScreenResult]
    blockers: list[str]
    generated_at: str


def _workspace_path(*parts: str) -> Path:
    return WORKSPACE_ROOT.joinpath(*parts)


def ui_is_up(url: str, timeout: float = 3.0) -> bool:
    try:
        with urlopen(url, timeout=timeout) as resp:  # noqa: S310
            return resp.status == 200
    except (URLError, TimeoutError, OSError, ValueError):
        return False


def api_is_up(base: str, timeout: float = 3.0) -> bool:
    health = base.rstrip("/") + "/api/v1/health/"
    try:
        with urlopen(health, timeout=timeout) as resp:  # noqa: S310
            return resp.status == 200
    except (URLError, TimeoutError, OSError, ValueError):
        return False


def _host_ip_for_api_env() -> str:
    """Avoid config.py replacing localhost→host.docker.internal on Linux hosts."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def maybe_start_streamlit(ui_url: str, api_url: str) -> subprocess.Popen[str] | None:
    if ui_is_up(ui_url):
        return None
    host, _, port_str = ui_url.removeprefix("http://").removeprefix("https://").partition(":")
    port = port_str or "8501"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["KIRANA_API_URL"] = api_url
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(REPO_ROOT / "src" / "kirana" / "streamlit_app.py"),
        "--server.address",
        host if host else "127.0.0.1",
        "--server.port",
        port,
        "--server.headless",
        "true",
    ]
    proc = subprocess.Popen(  # noqa: S603
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    for _ in range(30):
        if ui_is_up(ui_url):
            return proc
        time.sleep(1)
    proc.terminate()
    return None


def wait_for_streamlit_ready(page, timeout_ms: int = 90_000) -> None:
    page.locator('[data-testid="stSidebar"]').wait_for(state="visible", timeout=timeout_ms)
    page.frame_locator(MENU_IFRAME).locator("body").wait_for(state="attached", timeout=timeout_ms)
    page.wait_for_timeout(3000)


def navigate_menu(page, label: str) -> None:
    menu = page.frame_locator(MENU_IFRAME)
    menu.get_by_text(label, exact=True).click()
    for _ in range(20):
        page.wait_for_timeout(500)
        text = page_body_text(page)
        if label == "Dashboard" and ("Обзор системы" in text or "Dashboard" in text):
            return
        if label == "Чат" and "ассистентом по документам" in text:
            return
        if label == "Обработка" and ("Обработка документов" in text or "Загруз" in text):
            return
    page.wait_for_timeout(2000)


def page_body_text(page) -> str:
    return page.evaluate(
        """() => {
            const el = document.querySelector('[data-testid="stAppViewContainer"]');
            return el ? el.innerText : document.body.innerText;
        }"""
    )


def screenshot_live_page(page, out_path: Path) -> None:
    page.set_viewport_size({"width": 1440, "height": 900})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(out_path), full_page=True)


def screenshot_mock_html(browser, html_path: Path, out_path: Path) -> None:
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.goto(html_path.as_uri(), wait_until="load")
    page.wait_for_timeout(500)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(out_path), full_page=True)
    page.close()


def screenshot_placeholder(out_path: Path, title: str, subtitle: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if Image is None:
        out_path.write_bytes(b"")
        return
    img = Image.new("RGB", (1440, 900), color=(250, 250, 250))
    draw = ImageDraw.Draw(img)
    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 36)
        font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
    except OSError:
        font_title = ImageFont.load_default()
        font_sub = ImageFont.load_default()
    draw.rectangle((40, 40, 1400, 860), outline=(200, 200, 200), width=2)
    draw.text((80, 380), title, fill=(50, 50, 50), font=font_title)
    draw.text((80, 440), subtitle, fill=(120, 120, 120), font=font_sub)
    draw.text((80, 820), "placeholder · Kirana UI screenshot script", fill=(160, 160, 160), font=font_sub)
    img.save(out_path, format="PNG")


def capture_dashboard(page, out_path: Path) -> ScreenResult:
    navigate_menu(page, "Dashboard")
    text = page_body_text(page)
    if "Dashboard" not in text and "Обзор системы" not in text:
        raise PlaywrightError("Dashboard content not detected")
    screenshot_live_page(page, out_path)
    return ScreenResult("dashboard", out_path.name, "live")


def capture_processing(page, out_path: Path, api_ok: bool) -> ScreenResult:
    navigate_menu(page, "Обработка")
    text = page_body_text(page)
    if not api_ok or "API недоступен" in text or "Celery worker недоступен" in text:
        raise PlaywrightError("Processing page blocked or API down")
    if "Обработка" not in text and "документ" not in text.lower():
        raise PlaywrightError("Processing content not detected")
    screenshot_live_page(page, out_path)
    return ScreenResult("processing", out_path.name, "live")


def capture_chat(page, out_path: Path, api_ok: bool) -> ScreenResult:
    navigate_menu(page, "Чат")
    text = page_body_text(page)
    if not api_ok or "API недоступен" in text:
        raise PlaywrightError("Chat page blocked — API down")
    if "Источники ответа" not in text and "📎" not in text:
        raise PlaywrightError("No RAG answer with citations in session")
    screenshot_live_page(page, out_path)
    return ScreenResult("chat", out_path.name, "live")


def capture_deep_research(page, out_path: Path, api_ok: bool) -> ScreenResult:
    navigate_menu(page, "Чат")
    text = page_body_text(page)
    if not api_ok or "API недоступен" in text:
        raise PlaywrightError("Deep research page blocked — API down")
    if "Ход исследования" not in text and "deep research" not in text.lower():
        raise PlaywrightError("No deep_research trace in session")
    screenshot_live_page(page, out_path)
    return ScreenResult("deep_research", out_path.name, "live")


def write_readme(output_dir: Path, report: RunReport) -> None:
    lines = [
        "# Kirana UI screenshots (appendix D)",
        "",
        f"Generated: {report.generated_at}",
        "",
        "## Output choice",
        "",
        "PNG files are stored here (`123/latex/DIPLOMA/images/ui_screenshots/`) so they can be",
        "referenced from LaTeX appendix D without copying across repos.",
        "",
        "## How to reproduce",
        "",
        "```bash",
        "cd linter_polygon",
        "pip install playwright pillow streamlit streamlit-option-menu",
        "playwright install chromium",
        "",
        "# Start Kirana stack (recommended)",
        "cd src/kirana/infra && make start",
        "# or: cd src/kirana/infra/docker && docker compose up -d",
        "",
        "python3 scripts/capture_ui_screenshots.py",
        "```",
        "",
        "## Environment",
        "",
        "| Variable | Default | Purpose |",
        "|----------|---------|---------|",
        "| `KIRANA_UI_URL` | `http://127.0.0.1:8501` | Streamlit base URL |",
        "| `KIRANA_API_URL` | host IP `:8000` | API health check / optional auto-start env |",
        "| `KIRANA_UI_OUTPUT_DIR` | `123/latex/DIPLOMA/images/ui_screenshots` | PNG destination |",
        "| `KIRANA_UI_AUTO_START` | `0` | Set `1` to spawn Streamlit if UI is down |",
        "",
        "## Required services",
        "",
        "- **Dashboard**: Streamlit only (degraded if API down).",
        "- **Processing**: Streamlit + API + Celery worker.",
        "- **Chat / Deep Research**: Streamlit + API + indexed documents (+ LLM for real answers).",
        "",
        "## This run",
        "",
        f"- UI reachable: **{report.ui_reachable}** (`{report.ui_url}`)",
        f"- API reachable: **{report.api_reachable}**",
        "",
        "| File | Mode | Note |",
        "|------|------|------|",
    ]
    for s in report.screens:
        note = s.note or "—"
        lines.append(f"| `{s.filename}` | {s.mode} | {note} |")
    if report.blockers:
        lines.extend(["", "## Blockers", ""])
        for b in report.blockers:
            lines.append(f"- {b}")
    lines.extend(
        [
            "",
            "## LaTeX paths (when inserting into appendix D)",
            "",
            "```tex",
            "\\includegraphics[width=0.95\\textwidth]{images/ui_screenshots/01_dashboard.png}",
            "\\includegraphics[width=0.95\\textwidth]{images/ui_screenshots/02_processing.png}",
            "\\includegraphics[width=0.95\\textwidth]{images/ui_screenshots/03_chat_rag_answer.png}",
            "\\includegraphics[width=0.95\\textwidth]{images/ui_screenshots/04_deep_research_trace.png}",
            "```",
            "",
        ]
    )
    (output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture Kirana UI screenshots for VKR appendix D")
    parser.add_argument("--ui-url", default=os.environ.get("KIRANA_UI_URL", "http://127.0.0.1:8501"))
    parser.add_argument(
        "--api-url",
        default=os.environ.get("KIRANA_API_URL", f"http://{_host_ip_for_api_env()}:8000"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("KIRANA_UI_OUTPUT_DIR", str(DEFAULT_OUTPUT))),
    )
    parser.add_argument(
        "--auto-start",
        action="store_true",
        default=os.environ.get("KIRANA_UI_AUTO_START", "0").strip() in {"1", "true", "yes"},
    )
    args = parser.parse_args()

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    blockers: list[str] = []
    streamlit_proc: subprocess.Popen[str] | None = None

    ui_ok = ui_is_up(args.ui_url)
    if not ui_ok and args.auto_start:
        streamlit_proc = maybe_start_streamlit(args.ui_url, args.api_url)
        ui_ok = ui_is_up(args.ui_url)
    if not ui_ok:
        blockers.append(f"Streamlit UI not reachable at {args.ui_url}")

    api_ok = api_is_up(args.api_url)
    if not api_ok:
        blockers.append(
            f"Kirana API not reachable at {args.api_url} "
            "(docker compose: cd linter_polygon/src/kirana/infra/docker && docker compose up -d)"
        )

    screens: list[ScreenResult] = []
    targets = {
        "dashboard": output_dir / "01_dashboard.png",
        "processing": output_dir / "02_processing.png",
        "chat": output_dir / "03_chat_rag_answer.png",
        "deep_research": output_dir / "04_deep_research_trace.png",
    }
    mock_map = {
        "processing": MOCKS_DIR / "processing.html",
        "chat": MOCKS_DIR / "chat_rag.html",
        "deep_research": MOCKS_DIR / "deep_research.html",
    }

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)

        if ui_ok:
            page = browser.new_page()
            page.goto(args.ui_url, wait_until="domcontentloaded", timeout=90_000)
            try:
                wait_for_streamlit_ready(page)
            except PlaywrightError as exc:
                blockers.append(f"Streamlit UI failed to load: {exc}")
                ui_ok = False
            else:
                try:
                    screens.append(capture_dashboard(page, targets["dashboard"]))
                except PlaywrightError as exc:
                    blockers.append(f"Live dashboard capture failed: {exc}")
                    screenshot_placeholder(
                        targets["dashboard"],
                        "Dashboard",
                        "Не удалось снять live-скриншот",
                    )
                    screens.append(
                        ScreenResult("dashboard", targets["dashboard"].name, "placeholder", str(exc))
                    )

                for key, capture_fn in (
                    ("processing", lambda: capture_processing(page, targets["processing"], api_ok)),
                    ("chat", lambda: capture_chat(page, targets["chat"], api_ok)),
                    ("deep_research", lambda: capture_deep_research(page, targets["deep_research"], api_ok)),
                ):
                    try:
                        screens.append(capture_fn())
                    except PlaywrightError as exc:
                        mock_html = mock_map[key]
                        if mock_html.exists():
                            screenshot_mock_html(browser, mock_html, targets[key])
                            screens.append(
                                ScreenResult(key, targets[key].name, "mock", f"fallback: {exc}")
                            )
                        else:
                            screenshot_placeholder(
                                targets[key],
                                key,
                                "mock HTML missing",
                            )
                            screens.append(
                                ScreenResult(key, targets[key].name, "placeholder", str(exc))
                            )
            page.close()
        else:
            for key, title in (
                ("dashboard", "Dashboard — обзор системы"),
                ("processing", "Обработка — загрузка FB2"),
                ("chat", "Чат — RAG-ответ и источники"),
                ("deep_research", "Deep Research — trace light"),
            ):
                mock_html = mock_map.get(key)
                if key == "dashboard" or not mock_html or not mock_html.exists():
                    screenshot_placeholder(targets[key], title, "UI недоступен")
                    screens.append(
                        ScreenResult(key, targets[key].name, "placeholder", "UI down")
                    )
                else:
                    screenshot_mock_html(browser, mock_html, targets[key])
                    screens.append(
                        ScreenResult(key, targets[key].name, "mock", "UI down — HTML mock")
                    )

        browser.close()

    if streamlit_proc is not None:
        streamlit_proc.terminate()

    report = RunReport(
        ui_url=args.ui_url,
        api_reachable=api_ok,
        ui_reachable=ui_ok,
        output_dir=str(output_dir),
        screens=screens,
        blockers=blockers,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    )
    write_readme(output_dir, report)
    (output_dir / "capture_report.json").write_text(
        json.dumps(asdict(report), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(asdict(report), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
