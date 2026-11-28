"""Record the images of the README: two screenshots and a short GIF of one product.

The browser is scripted and every frame is a screenshot, so the recording does not depend on the
speed of the machine. Start the app, then run this (Playwright and Pillow stay out of the
project's dependencies; it drives the Edge installed on the machine):

    uv run streamlit run streamlit_app.py
    uv run --with playwright --with pillow python scripts/record_demo.py
"""

from __future__ import annotations

import argparse
import io
import math
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image
from playwright.sync_api import Locator, Page, sync_playwright

WIDTH, HEIGHT = 1280, 860
GIF_WIDTH = 880
COLOURS = 64
FRAME_MS = 90
DOCS = Path(__file__).resolve().parent.parent / "docs"
MAIN = '[data-testid="stMain"]'

# A drawn pointer: headless browsers show none.
CURSOR = """
window.addEventListener('DOMContentLoaded', () => {
  const c = document.createElement('div');
  c.innerHTML = '<svg width="26" height="26" viewBox="0 0 24 24"><path d="M5 2l14 13h-8l-4 7z" '
    + 'fill="#111" stroke="#fff" stroke-width="1.5"/></svg>';
  c.style.cssText = 'position:fixed;left:0;top:0;z-index:99999;pointer-events:none;';
  document.documentElement.appendChild(c);
  window.demoCursor = (x, y, down) => {
    c.style.transform = `translate(${x - 5}px, ${y - 2}px) scale(${down ? 0.8 : 1})`;
  };
});
"""


def ease(t: float) -> float:
    """Slow at both ends."""
    return (1 - math.cos(math.pi * t)) / 2


@dataclass
class Recorder:
    """The browser page, the pointer and the frames taken so far."""

    page: Page
    x: float = WIDTH * 0.7
    y: float = HEIGHT * 0.35
    frames: list[tuple[Image.Image, int]] = field(default_factory=list)

    def snap(self, ms: int = FRAME_MS) -> None:
        """Take one frame, shown for ``ms``."""
        png = self.page.screenshot(type="png")
        self.frames.append((Image.open(io.BytesIO(png)).convert("RGB"), ms))

    def pointer(self, down: bool = False) -> None:
        """Draw the pointer where it is."""
        self.page.evaluate("([x, y, d]) => window.demoCursor(x, y, d)", [self.x, self.y, down])

    def move_to(self, x: float, y: float, steps: int = 7) -> None:
        """Glide the pointer to a point."""
        x0, y0 = self.x, self.y
        for i in range(1, steps + 1):
            t = ease(i / steps)
            self.x, self.y = x0 + (x - x0) * t, y0 + (y - y0) * t
            self.pointer()
            self.snap()

    def scroll_to(self, top: float, steps: int = 10) -> None:
        """Scroll the page (Streamlit scrolls its main block, not the window)."""
        start = self.page.evaluate(f"document.querySelector('{MAIN}').scrollTop")
        for i in range(1, steps + 1):
            y = start + (top - start) * ease(i / steps)
            self.page.evaluate(f"y => document.querySelector('{MAIN}').scrollTo(0, y)", y)
            self.snap()

    def click(self, target: Locator, hold: int = 200) -> None:
        """Glide to ``target`` and click it."""
        target.wait_for(state="visible")
        box = target.bounding_box()
        assert box is not None
        self.move_to(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        self.pointer(down=True)
        self.snap(120)
        target.click()
        self.pointer()
        self.snap(hold)


def settle(page: Page, ms: int = 1500) -> None:
    """Let Streamlit finish running and drawing."""
    page.wait_for_timeout(300)
    page.locator('[data-testid="stStatusWidget"]').wait_for(state="hidden", timeout=120_000)
    page.wait_for_timeout(ms)


def screenshots(page: Page, url: str) -> None:
    """The home page, and a product priced with its payoff."""
    page.goto(url, wait_until="networkidle")
    settle(page)
    page.screenshot(path=str(DOCS / "home.png"))
    page.goto(f"{url}bonus-note", wait_until="networkidle")
    settle(page)
    page.get_by_role("button", name="Price").click()
    settle(page, 2500)
    page.evaluate(f"document.querySelector('{MAIN}').scrollTo(0, 120)")
    page.wait_for_timeout(600)
    page.screenshot(path=str(DOCS / "product.png"))


def tour(rec: Recorder, url: str) -> None:
    """One product: the terms, the Price button, then each tab."""
    page = rec.page
    page.goto(f"{url}bonus-note", wait_until="networkidle")
    settle(page)
    rec.pointer()
    rec.snap(1500)
    rec.click(page.get_by_role("button", name="Price"))
    settle(page, 1200)
    rec.snap(1200)
    rec.scroll_to(120)
    rec.snap(2500)
    for name, hold in (("Decomposition", 1500), ("Greeks", 2500), ("Hedging", 2500)):
        rec.click(page.locator('[data-testid="stTab"]', has_text=name))
        page.wait_for_timeout(700)
        rec.snap(hold)
        if name == "Decomposition":  # the bricks under the payoff
            rec.scroll_to(560)
            rec.snap(3000)
            rec.scroll_to(120)
    rec.click(page.locator('[data-testid="stTab"]', has_text="Payoff"))
    page.wait_for_timeout(700)
    rec.snap(1500)


def save_gif(frames: list[tuple[Image.Image, int]], path: Path) -> None:
    """Write the frames with one shared palette, identical neighbours merged."""
    merged: list[tuple[Image.Image, int]] = []
    for image, ms in frames:
        if merged and merged[-1][0].tobytes() == image.tobytes():
            merged[-1] = (merged[-1][0], merged[-1][1] + ms)
        else:
            merged.append((image, ms))
    height = round(HEIGHT * GIF_WIDTH / WIDTH)
    small = [i.resize((GIF_WIDTH, height), Image.Resampling.LANCZOS) for i, _ in merged]
    sample = small[:: max(1, len(small) // 24)]
    sheet = Image.new("RGB", (GIF_WIDTH, height * len(sample)))
    for k, image in enumerate(sample):
        sheet.paste(image, (0, k * height))
    palette = sheet.quantize(COLOURS, method=Image.Quantize.MEDIANCUT)
    indexed = [i.quantize(palette=palette, dither=Image.Dither.NONE) for i in small]
    indexed[0].save(
        path,
        save_all=True,
        append_images=indexed[1:],
        duration=[ms for _, ms in merged],
        loop=0,
        disposal=1,
    )
    seconds = sum(ms for _, ms in merged) / 1000
    print(f"{path}: {len(merged)} frames, {seconds:.0f} s, {path.stat().st_size / 1e6:.1f} MB")


def main() -> None:
    """Take the screenshots, record the walk and write the GIF."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8501/")
    parser.add_argument("--channel", default="msedge", help="installed browser to drive")
    args = parser.parse_args()
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=args.channel)
        screenshots(browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}), args.url)
        page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT})
        page.add_init_script(CURSOR)
        rec = Recorder(page)
        tour(rec, args.url)
        browser.close()
    save_gif(rec.frames, DOCS / "demo.gif")


if __name__ == "__main__":
    main()
