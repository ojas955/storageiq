#!/usr/bin/env python3
"""Record the StorageIQ demo to a video file.

One browser context, one page, three destinations: the generated terminal
playback, the live dashboard served by the Linux container, and a closing card.
Playwright records the context continuously across navigations, so the result is
a single take rather than clips stitched together.

The dashboard section is genuinely driven - checkboxes are ticked, a question is
typed - rather than screenshotted, because the thing worth showing is the
forecast deadline moving when a cleanup is selected.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

W, H = 1280, 720


def smooth_scroll(page, to: int, ms: int = 900) -> None:
    """Scroll with easing. A jump cut in a screen recording reads as a glitch."""
    page.evaluate(
        """([to, ms]) => new Promise(res => {
            const start = window.scrollY, delta = to - start, t0 = performance.now();
            const ease = t => t < .5 ? 2*t*t : -1 + (4 - 2*t)*t;
            function step(now) {
                const t = Math.min(1, (now - t0) / ms);
                window.scrollTo(0, start + delta * ease(t));
                if (t < 1) requestAnimationFrame(step); else res();
            }
            requestAnimationFrame(step);
        })""",
        [to, ms],
    )
    page.wait_for_timeout(ms + 120)


def type_slowly(page, selector: str, text: str, delay: int = 55) -> None:
    page.click(selector)
    page.type(selector, text, delay=delay)


def record(pages_dir: Path, dashboard: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = out_dir / "raw"
    if raw.exists():
        shutil.rmtree(raw)
    raw.mkdir(parents=True)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--force-color-profile=srgb",
                                           "--font-render-hinting=none"])
        context = browser.new_context(
            viewport={"width": W, "height": H},
            record_video_dir=str(raw),
            record_video_size={"width": W, "height": H},
            device_scale_factor=1,
        )
        page = context.new_page()

        # --- part 1: title card + terminal chapters ----------------------
        page.goto((pages_dir / "demo.html").as_uri())
        page.wait_for_function("window.__demoDone === true", timeout=300_000)
        page.wait_for_timeout(600)

        # --- part 2: the live dashboard ----------------------------------
        page.goto(dashboard, wait_until="networkidle")
        page.wait_for_selector("#app:not([hidden])", timeout=60_000)
        page.wait_for_timeout(2200)          # let the gauge and chart settle

        smooth_scroll(page, 330)             # forecast + projection chart
        page.wait_for_timeout(2400)

        smooth_scroll(page, 760)             # recommendations
        page.wait_for_timeout(1600)

        # Tick the first actionable recommendation and let the simulation land.
        boxes = page.query_selector_all(".rec input[type=checkbox]:not([disabled])")
        if boxes:
            boxes[0].check()
            page.wait_for_timeout(1800)
            if len(boxes) > 1:
                boxes[1].check()
                page.wait_for_timeout(1800)

        # Back up far enough that the forecast card's "buys you N days" line is
        # on screen together with the chart. At 240 the sentence sits just above
        # the viewport and the most important claim in the demo is invisible.
        smooth_scroll(page, 130, 1100)
        try:
            page.wait_for_selector("#sim-result:not([hidden])", timeout=8000)
        except Exception:
            pass
        page.wait_for_timeout(4200)
        smooth_scroll(page, 330, 800)
        page.wait_for_timeout(2600)

        smooth_scroll(page, 1180)            # categories + growth
        page.wait_for_timeout(2200)

        # --- natural-language query --------------------------------------
        ask = page.query_selector("#question")
        if ask:
            ask.scroll_into_view_if_needed()
            page.wait_for_timeout(400)
            # Put the ask box near the top of the viewport, so the interpretation
            # line and the result rows below it are both visible without another
            # scroll once the answer lands.
            smooth_scroll(page, page.evaluate("window.scrollY - 180"), 600)
            type_slowly(page, "#question", "big duplicate documents in Downloads")
            page.wait_for_timeout(600)
            page.click("#askform button[type=submit]")
            # Wait for the answer itself rather than a fixed delay, or the demo
            # films the "thinking..." placeholder and then scrolls away.
            try:
                page.wait_for_selector("#ask-results table", timeout=15000)
            except Exception:
                pass
            page.wait_for_timeout(900)
            smooth_scroll(page, page.evaluate("window.scrollY + 150"), 700)
            page.wait_for_timeout(4200)

        # --- duplicates + OS caches panels -------------------------------
        caches = page.query_selector("#caches")
        if caches:
            caches.scroll_into_view_if_needed()
            page.wait_for_timeout(3000)

        # --- part 3: closing card ----------------------------------------
        page.goto((pages_dir / "outro.html").as_uri())
        page.wait_for_timeout(5200)

        context.close()
        browser.close()

    videos = sorted(raw.glob("*.webm"))
    if not videos:
        raise RuntimeError("playwright produced no video")
    return videos[0]


def encode(source: Path, target: Path) -> Path:
    """Transcode to H.264 MP4 so it plays anywhere and uploads cleanly."""
    import imageio_ffmpeg

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    target.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-i", str(source),
        "-c:v", "libx264", "-preset", "slow", "-crf", "22",
        # yuv420p and even dimensions are what make this play in QuickTime,
        # PowerPoint and the YouTube preview rather than only in a browser.
        "-pix_fmt", "yuv420p",
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,fps=30",
        "-movflags", "+faststart",
        "-an",
        str(target),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return target


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", required=True)
    parser.add_argument("--dashboard", default="http://127.0.0.1:8765")
    parser.add_argument("--out", default="docs/storageiq-demo.mp4")
    parser.add_argument("--workdir", default="/tmp/storageiq-video")
    args = parser.parse_args()

    started = time.time()
    print("recording ...")
    webm = record(Path(args.pages), args.dashboard, Path(args.workdir))
    print(f"  raw: {webm} ({webm.stat().st_size/1024/1024:.1f} MB)")
    print("encoding ...")
    mp4 = encode(webm, Path(args.out))
    size = mp4.stat().st_size / 1024 / 1024
    print(f"  done in {time.time()-started:.0f}s -> {mp4} ({size:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
