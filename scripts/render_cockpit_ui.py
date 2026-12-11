"""Render the real OOT Cockpit UI with anonymized project data."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import time
from urllib.request import urlopen

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import run_web_cockpit as cockpit


OUTPUT = ROOT / "figs" / "rendered_interfaces"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def wait_for_health(url: str, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urlopen(f"{url}/api/v1/health", timeout=2) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(0.2)
    raise TimeoutError("Cockpit HTTP server did not become ready")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cockpit.configure_cockpit_runtime(suite_oot=True, anonymize=True, theme="light")

    server = cockpit.ThreadingHTTPServer(("127.0.0.1", 0), cockpit.CockpitHandler)
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()

    try:
        wait_for_health(base_url)
        with sync_playwright() as playwright:
            launch = {"headless": True, "args": ["--no-sandbox"]}
            if CHROME.exists():
                launch["executable_path"] = str(CHROME)
            browser = playwright.chromium.launch(**launch)
            page = browser.new_page(
                viewport={"width": 1440, "height": 900},
                device_scale_factor=1,
            )
            page.goto(f"{base_url}/?theme=light", wait_until="domcontentloaded")
            page.wait_for_function(
                "document.querySelector('#kpiTotal')?.innerText.trim() !== '-' && "
                "!document.querySelector('#tableBody')?.innerText.includes('Carregando') && "
                "document.querySelector('#tableBody button')",
                timeout=60_000,
            )
            page.wait_for_function(
                "!document.querySelector('#dashMetaSub')?.innerText.includes('Carregando')",
                timeout=60_000,
            )
            page.wait_for_function(
                "document.querySelector('#tableBody')?.innerText.includes('*')",
                timeout=60_000,
            )
            page.add_style_tag(content="""
                #kpiGrid, #anomalyDashboard, .custom-filter-box { display: none !important; }
                header { display: none !important; }
                button[onclick='clearAllFilters()'], button[onclick='openColumnModal()'] { display: none !important; }
                .container { width: calc(100% - 48px) !important; max-width: none !important; margin: 8px 24px !important; }
                .preset-btn { font-size: 17px !important; padding: 11px 13px !important; }
                .filter-panel { padding: 12px !important; gap: 10px !important; }
                .search-input, .select-filter { font-size: 17px !important; min-height: 44px !important; }
                #tableTopScroll, #tableStickyScroll { display: none !important; }
                .table-responsive { overflow: hidden !important; }
                #dataTable { width: 100% !important; table-layout: fixed !important; }
                #dataTable th, #dataTable td { font-size: 17px !important; padding: 13px 10px !important; }
                #dataTable th:nth-child(n+5):not(:last-child), #dataTable td:nth-child(n+5):not(:last-child) { display: none !important; }
                #dataTable th:first-child, #dataTable td:first-child { width: 15% !important; }
                #dataTable th:nth-child(2), #dataTable td:nth-child(2) { width: 17% !important; }
                #dataTable th:nth-child(3), #dataTable td:nth-child(3) { width: 15% !important; }
                #dataTable th:nth-child(4), #dataTable td:nth-child(4) { width: 33% !important; }
                #dataTable th:last-child, #dataTable td:last-child { width: 20% !important; }
                #dataTable .btn-primary { font-size: 15px !important; padding: 9px 10px !important; white-space: nowrap !important; }
                #tableBody tr:nth-child(n+5) { display: none !important; }
            """)
            page.evaluate("""() => {
                const headers = [...document.querySelectorAll('#tableHead th')];
                headers.slice(4, -1).forEach((th) => {
                    const i = th.cellIndex + 1;
                    document.querySelectorAll(`#dataTable tr > :nth-child(${i})`).forEach((cell) => cell.style.display = 'none');
                });
            }""")
            focused_path = OUTPUT / "Cockpit_OOT_lista_UCs_render.png"
            page.screenshot(path=str(focused_path), clip={"x": 0, "y": 0, "width": 1440, "height": 600}, animations="disabled")
            browser.close()

        (OUTPUT / "render_manifest.json").write_text(
            json.dumps(
                {
                    "source": "scripts/run_web_cockpit.py",
                    "data": "experiments/runs/latest_suite.json -> oot_multiview/decisions.parquet",
                    "anonymized": True,
                    "theme": "light",
                    "view": "censored UC list, investigation presets, category filters, and X-Ray action",
                    "render": str(focused_path.relative_to(ROOT)),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Focused UI: {focused_path}")
        print("Source: scripts/run_web_cockpit.py | data: latest OOT suite | anonymized")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
