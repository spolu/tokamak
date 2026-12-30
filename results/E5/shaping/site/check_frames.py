"""Playwright smoke test against an explicit precompressed website directory or HTTPS URL."""

import argparse
import gzip
import re
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright


def intercept(route, folder):
    url = urlsplit(route.request.url)
    if url.netloc != "atlas.test" or not re.fullmatch(
        r"/shaping/(?:index\.html|frames/v1/(?:d\d{4}|\d{5})-\d{3,4}\.bin)", url.path
    ):
        return route.abort()
    body = gzip.decompress((folder / url.path[1:]).read_bytes())
    mime = "text/html; charset=utf-8" if url.path.endswith("html") else "application/octet-stream"
    route.fulfill(body=body, content_type=mime)


def ready(page, keys):
    page.locator("#frames[data-ready], #frameRetry:visible").first.wait_for(timeout=52000)
    assert page.locator("#frames").get_attribute("data-ready") == keys, page.locator(
        "#frameLoad"
    ).text_content()
    assert page.locator("#frameMaps canvas").count() == (3 if "," in keys else 1)
    assert page.evaluate(
        "frames => frames.scrollWidth<=frames.clientWidth", page.locator("#frames").element_handle()
    )
    assert page.locator("#frameMaps canvas").first.evaluate(
        'c=>new Set(c.getContext("2d").getImageData(0,0,c.width,c.height).data).size>10'
    )


def check_defaults(page):
    assert page.locator("#frameView").input_value() == "full"
    assert page.locator("#frameSampling").input_value() == "native"
    assert page.locator("#frameMaps canvas").evaluate_all(
        "maps => maps.every(c => c.width === 36 && c.height === 24)"
    )


def close(page, sid):
    page.keyboard.press("Escape")
    page.locator("#frames").wait_for(state="hidden")
    assert page.locator("#run").input_value() == sid
    assert page.locator(".tile.on").get_attribute("data-id") == sid


def check(target, shots=None):
    local = not target.startswith("https://")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        errors = []

        def visit(width):
            phone = width < 600
            page = browser.new_page(
                viewport={"width": width, "height": 860},
                has_touch=phone,
                is_mobile=phone,
                reduced_motion="reduce",
            )
            page.on("pageerror", lambda e: errors.append(str(e)))
            requests = []
            page.on("request", lambda r: requests.append(r.url) if ".bin" in r.url else None)
            if local:
                page.route("**/*", lambda r: intercept(r, Path(target)))
            page.goto("https://atlas.test/shaping/index.html" if local else target, timeout=60000)
            assert page.locator("#maps button").count() == 1020 and not requests
            return page

        def shot(page, name):
            if shots:
                shots.mkdir(exist_ok=True, parents=True)
                page.locator("#frames").screenshot(path=shots / (name + ".png"))

        page = visit(1310)
        assert page.locator("#comparison").input_value() == "none"
        # A short training trajectory, one reaching 2 ms, and a new coordinate.
        for sid in ("d0000", "d0008", "d0004"):
            page.locator(f"[data-id={sid}]").hover()
            assert page.locator("#run").input_value() == sid
            assert "1802–2000 µs" in page.locator("#detail").text_content()
            assert page.locator("#cards .alt, #cards .resid, .tile.paired").count() == 0
        page.locator("[data-id=d0008]").dblclick()
        ready(page, "d0008-1000")
        close(page, "d0008")
        page.locator("#comparison").select_option("pair")
        assert page.locator("#cards .alt").count() == 6
        page.locator("#comparison").select_option("none")
        page.locator("[data-id=d0004]").click()
        assert not page.locator("#frames").is_visible()
        page.locator("[data-id=d0004]").dblclick()
        ready(page, "d0004-1000")
        assert "G901" in page.locator("#frameTime").text_content()
        check_defaults(page)
        shot(page, "single")
        page.locator("#framePlay").click()
        page.locator("#framePlay").filter(has_text="Pause").wait_for()
        page.locator("#frameIndex").filter(has_text=re.compile(r"^[2-9] / 100")).wait_for()
        page.locator("#framePlay").click()
        assert int(page.locator("#frameSeek").input_value()) > 1
        close(page, "d0004")
        page.locator("[data-mode=matched]").click()
        page.locator("[data-value=diff]").click()
        page.locator('[data-id="00000"]').dblclick()
        ready(page, "00000-949,d0000-949")
        assert "1700–1898 µs" in page.locator("#detail").text_content()
        assert page.locator("#cards .alt").count() == 6
        assert "1700 µs" in page.locator("#frameTime").text_content()
        page.locator("#frameSeek").press("End")
        assert "1898 µs" in page.locator("#frameTime").text_content()
        page.locator("#framePrev").click()
        assert page.locator("#frameSeek").input_value() == "99"
        page.locator("#frameTrace").click()
        page.locator("#frameMaps canvas").first.hover()
        assert all(page.locator("#frameMaps figcaption span").all_text_contents())
        shot(page, "pair")
        for f in range(9):
            page.locator("#frameField").select_option(str(f))
            assert "ρ" in page.locator("#frameScores").text_content()
        page.locator("#frameView").select_option("fluct")
        page.locator("#frameSampling").select_option("smooth")
        page.locator("#frameLines").check()
        assert page.locator("#frameMaps canvas").first.get_attribute("width") == "288"
        assert page.locator("#frameMaps .lines").first.get_attribute("d")
        close(page, "00000")
        page.locator("[data-mode=archive]").click()
        assert page.locator("#comparison").input_value() == "none"
        assert not page.locator("#cards .alt").count()
        page.locator('[data-id="00000"]').dblclick()
        ready(page, "00000-949")
        close(page, "00000")
        page.locator('[data-id="00004"]').dblclick()
        ready(page, "00004-1014")
        assert "Gkeyll only" in page.locator("#frameSource").text_content()
        close(page, "00004")
        page.locator("[data-mode=fixed]").click()
        page.locator('[data-id="00000"]').dblclick()
        ready(page, "d0000-1000")
        close(page, "00000")
        page.locator('[data-id="00004"]').dblclick()
        ready(page, "d0008-1000")
        close(page, "00004")
        assert not page.locator("#cards .alt").count()
        page.locator("[data-value=ref]").click()
        page.locator('[data-id="00004"]').dblclick()
        ready(page, "00004-1000")
        close(page, "00004")
        page.locator("[data-value=model]").click()
        if local:
            page.route("**/d0000-1000.bin", lambda r: r.fulfill(body=bytes(3110400)), times=1)
            page.locator('[data-id="00000"]').dblclick()
            page.locator("#frameRetry").wait_for()
            assert not page.locator("#frameMaps canvas").count()
            page.locator("#frameRetry").click()
            ready(page, "d0000-1000")
        page.close()
        page = visit(390)
        page.locator("[data-id=d0000]").tap()
        assert page.locator("#comparison").input_value() == "none"
        assert "1802–2000 µs" in page.locator("#detail").text_content()
        assert not page.locator("#cards .alt").count()
        page.locator("[data-mode=matched]").tap()
        page.locator('[data-id="00000"]').tap()
        assert not page.locator("#frames").is_visible()
        page.locator("#openFrames").tap()
        ready(page, "00000-949,d0000-949")
        check_defaults(page)
        shot(page, "phone")
        page.locator("#frameClose").tap()
        assert page.locator("#run").input_value() == "00000"
        assert not errors, errors
        browser.close()
        print("Four modes, 9 fields, same-frame and unpaired playback, desktop and touch passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target")
    parser.add_argument("--shots", type=Path)
    args = parser.parse_args()
    check(args.target, args.shots)
