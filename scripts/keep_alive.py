"""Open the online app in a real browser, so Streamlit Community Cloud does not put it to sleep.

The Cloud counts only real visits (a browser that opens the app), not a plain request of the URL.
If the app is already asleep, the wake-up button is clicked. Run by
.github/workflows/keep_alive.yml; locally, pass an installed browser (``--channel msedge``).

    uv run --with playwright python scripts/keep_alive.py
"""

from __future__ import annotations

import argparse
import sys

from playwright.sync_api import Page, sync_playwright

URL = "https://spricer.streamlit.app/"
TITLE = "Structured Products Pricer"
WAKE_UP = "get this app back up"
TIMEOUT_S = 300


def app_shown(page: Page) -> bool:
    """Whether the home page of the app is drawn (the app runs in a frame of the Cloud page)."""
    return any(TITLE in (frame.content() or "") for frame in page.frames if frame.url)


def main() -> int:
    """Visit the app, wake it up if needed, and wait until it is drawn."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", default=None, help="installed browser to drive")
    channel = parser.parse_args().channel
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=channel)
        page = browser.new_page()
        page.goto(URL, wait_until="domcontentloaded", timeout=120_000)
        woken = False
        for second in range(TIMEOUT_S):
            button = page.get_by_role("button", name=WAKE_UP, exact=False)
            if not woken and button.count():
                button.first.click()
                woken = True
                print("The app was asleep: wake-up button clicked.")
            if app_shown(page):
                page.wait_for_timeout(15_000)  # stay a little, like a visitor
                print(f"The app is up ({second} s).")
                browser.close()
                return 0
            page.wait_for_timeout(1_000)
        page.screenshot(path="keep_alive.png", full_page=True)
        browser.close()
    print("The app did not show up in time.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
