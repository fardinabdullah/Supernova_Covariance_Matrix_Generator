"""Take the pictures of the web application for the visual guide:  python docs/build/screenshots.py

Starts the application and a browser without a window (Microsoft Edge or Google Chrome), and saves the pictures in
docs/build/img. Two demo samples are built: the light curves of E_survey_lightcurves.csv with both methods, and
B_salt_parameters.FITRES, whose four surveys show the shared errors well. This takes about five minutes, because 110
light curves are fitted twice. Run it again when a page of the application has changed.
On Windows the server may report "connection was forcibly closed" when the browser leaves a page: that is harmless.
"""

from __future__ import annotations

import base64
import json
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from lib import browser
from websockets.sync.client import connect

ROOT = Path(__file__).resolve().parents[2]
IMG = Path(__file__).with_name("img")
DEMO = ROOT / "demo"
SIZE = dict(width=960, height=3200, deviceScaleFactor=2, mobile=False)  # tall: a whole page is visible at once

# the smallest visible element whose text begins like this, or what it belongs to: a button, a box ... (CSS selector)
FIND = """(text, kind) => [...document.querySelectorAll('[data-testid="stMain"] *, [data-testid="stSidebar"] *')]
    .filter(e => e.offsetParent && e.innerText && e.innerText.trim().startsWith(text) && e.closest(kind))
    .sort((a, b) => a.innerText.length - b.innerText.length)[0]?.closest(kind)"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(ready, what: str, seconds: float = 60):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            if value := ready():
                return value
        except OSError:
            pass  # not listening yet
        time.sleep(0.5)
    raise SystemExit(f"waited {seconds:.0f} s for {what}")


def page_address(port: int) -> str | None:
    """Where the browser listens for commands to its page."""
    pages = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=5))
    return next((p["webSocketDebuggerUrl"] for p in pages if p["type"] == "page"), None)


class Page:
    """One page of a browser, controlled over the Chrome DevTools protocol."""

    def __init__(self, ws):
        self.ws, self.n = ws, 0
        self.call("Emulation.setDeviceMetricsOverride", **SIZE)

    def call(self, method: str, **params) -> dict:
        self.n += 1
        self.ws.send(json.dumps(dict(id=self.n, method=method, params=params)))
        while True:
            answer = json.loads(self.ws.recv(timeout=120))
            if answer.get("id") == self.n:
                if "error" in answer:
                    raise RuntimeError(f"{method}: {answer['error']['message']}")
                return answer["result"]

    def js(self, code: str, value: bool = True):
        r = self.call("Runtime.evaluate", expression=code, returnByValue=value)
        if "exceptionDetails" in r:
            raise RuntimeError(f"{code[:200]}\n{r['exceptionDetails'].get('exception', {}).get('description')}")
        return r["result"].get("value") if value else r["result"]["objectId"]

    def find(self, text: str, kind: str = "*") -> str:
        return f"({FIND})({json.dumps(text)}, {json.dumps(kind)})"

    def wait(self, text: str, seconds: float = 60, kind: str = "*") -> None:
        wait_for(lambda: self.js(f"{self.find(text, kind)} !== undefined"), f"“{text}”", seconds)

    def idle(self) -> None:
        """Until the application has answered and the charts have been drawn."""
        time.sleep(1.5)
        wait_for(lambda: not self.js("!!document.querySelector('[data-testid=\"stStatusWidget\"]')"), "the application")
        time.sleep(1)

    def click(self, text: str, kind: str) -> None:
        self.wait(text, kind=kind)
        self.js(f"{self.find(text, kind)}.click()")
        self.idle()

    def tab(self, name: str) -> None:
        self.js(
            f"[...document.querySelectorAll('[role=tab]')].find(t => t.innerText.includes({json.dumps(name)})).click()"
        )
        self.idle()

    def choose(self, label: str, entry: str) -> None:
        """Take an entry of a drop-down list, with the mouse."""
        box = self.find(label, '[data-testid="stSelectbox"]') + ".querySelector('button')"
        x, y = self.js(f"(r => [r.left + r.width / 2, r.top + r.height / 2])({box}.getBoundingClientRect())")
        for kind in ("mousePressed", "mouseReleased"):
            self.call("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left", clickCount=1)
        found = f"[...document.querySelectorAll('[role=option]')].find(o => o.innerText.trim() === {json.dumps(entry)})"
        wait_for(lambda: self.js(f"!!{found}"), f"the entry “{entry}”")
        self.js(f"{found}.click()")
        self.idle()

    def upload(self, label: str, file: Path) -> None:
        box = f"""{self.find(label, '[data-testid="stFileUploader"]')}.querySelector('input[type=file]')"""
        self.call("DOM.setFileInputFiles", files=[str(file)], objectId=self.js(box, value=False))

    def picture(self, name: str, first: str, last: str, side: bool = False) -> None:
        """Save what lies between two elements (JavaScript expressions), over the whole width of the page."""
        self.js("document.activeElement.blur()")
        area = '[data-testid="stSidebarContent"]' if side else '[data-testid="stMainBlockContainer"]'
        x, w, pad = self.js(
            f"(() => {{ const e = document.querySelector('{area}'), r = e.getBoundingClientRect(), s = getComputedStyle(e);"
            " return [r.left, r.width, Math.min(parseFloat(s.paddingLeft), parseFloat(s.paddingRight))] })()"
        )
        top = self.js(f"{first}.getBoundingClientRect().top")
        bottom = self.js(f"{last}.getBoundingClientRect().bottom")
        cut = max(pad - 14, 0)
        clip = dict(x=x + cut, y=top - 12, width=w - 2 * cut, height=bottom - top + 24, scale=1)
        data = self.call("Page.captureScreenshot", format="png", clip=clip)["data"]
        out = IMG / f"{name}.png"
        out.write_bytes(base64.b64decode(data))
        print(f"{out.name}: {clip['width']:.0f} × {clip['height']:.0f}", flush=True)


TABS = "document.querySelector('[role=tablist]')"
SHOWN = "[...document.querySelectorAll('[role=tabpanel]')].find(p => p.offsetParent !== null)"


def chart(i: int = 0) -> str:
    return f"{SHOWN}.querySelectorAll('[data-testid=\"stPlotlyChart\"]')[{i}]"


def start(p: Page, address: str) -> None:
    """The start page of a new session."""
    p.call("Page.navigate", url=address)
    time.sleep(1)
    p.wait("Raw light curves", 180)
    p.idle()


def build(p: Page) -> None:
    p.js(p.find("Build covariance matrix", "button") + ".click()")
    p.wait("Built a", 900)
    p.idle()


def pictures_salt(p: Page) -> None:
    f = p.find
    p.tab("1 ·")
    p.picture(
        "step1",
        f("Supernova Distance Covariance Toolkit"),
        f("Combine with a published sample", "details"),
    )
    p.picture("step1_choices", f("From light curves to distances"), f("Build covariance matrix", "button"))
    p.tab("2 ·")
    p.picture("step2", TABS, chart())
    p.tab("3 ·")
    p.picture("step3", TABS, chart())
    p.picture("step3_numbers", f("Each supernova's own matrix"), f("Download all as separate files", "button"))
    p.tab("4 ·")
    p.picture("step4", TABS, chart())
    p.tab("Checks")
    p.picture("checks", TABS, SHOWN)


def pictures_direct(p: Page) -> None:
    p.tab("4 ·")
    p.wait("SALT and direct method compared")
    p.picture("compare", p.find("SALT and direct method compared"), chart(1))


def open_sample(p: Page) -> None:
    """The settings, and the sample with four surveys."""
    p.js("document.querySelector('[data-testid=\"stExpandSidebarButton\"]').click()")
    p.wait("Load a YAML config")
    p.idle()
    p.picture("settings", p.find("Settings"), p.find("sncov "), side=True)
    p.click("Light-curve fitting", "summary")
    box = p.find("Light-curve fitting", "details")
    p.picture("settings_lightcurves", box, box, side=True)
    p.upload("Load a YAML config", DEMO / "survey_config.yaml")
    p.wait("config loaded")
    p.idle()
    p.js("document.querySelector('[data-testid=\"stSidebarCollapseButton\"] button').click()")
    p.click("No raw light curves?", "summary")
    p.upload("Parameters or distances", DEMO / "B_salt_parameters.FITRES")
    p.wait("From light curves to distances")
    p.idle()


def pictures_matrix2(p: Page) -> None:
    f = p.find
    p.tab("5 ·")
    p.choose("Matrix", "systematic")
    p.picture("step5", TABS, chart())
    p.picture("step5_numbers", f("Read the numbers"), chart(1))
    table = "[...document.querySelectorAll('[data-testid=\"stDataFrame\"]')].findLast(e => e.offsetParent)"
    p.picture("step5_budget", f("Error budget"), table)
    p.tab("Downloads")
    while p.js(f"{f('Refresh downloads', 'button')} !== undefined"):
        p.click("Refresh downloads", "button")
    p.picture("downloads", TABS, SHOWN)


def main() -> None:
    app, debug = free_port(), free_port()
    options = {"port": app, "address": "localhost", "headless": "true"}
    server = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(ROOT / "src" / "sncov" / "app.py")]
        + [f"--server.{name}={value}" for name, value in options.items()]
        + ["--browser.gatherUsageStats=false"],
        stdout=subprocess.DEVNULL,
    )
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        window = subprocess.Popen(
            [
                browser(),
                "--headless=new",
                "--disable-gpu",
                "--no-first-run",
                "--disable-extensions",
                "--disable-background-networking",
                "--hide-scrollbars",
                f"--remote-debugging-port={debug}",
                f"--user-data-dir={profile}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            address = f"http://localhost:{app}"
            wait_for(
                lambda: urllib.request.urlopen(f"{address}/_stcore/health", timeout=5).status == 200, "the server", 180
            )
            with connect(wait_for(lambda: page_address(debug), "the browser"), max_size=None) as ws:
                p = Page(ws)
                start(p, address)
                p.upload("Raw light curves", DEMO / "E_survey_lightcurves.csv")
                p.wait("From light curves to distances")
                p.idle()
                build(p)
                pictures_salt(p)
                p.tab("1 ·")
                p.click("Direct (the distance", "label")
                build(p)
                pictures_direct(p)
                start(p, address)
                open_sample(p)
                build(p)
                pictures_matrix2(p)
                p.call("Browser.close")
        finally:
            window.terminate()
            server.terminate()


if __name__ == "__main__":
    main()
