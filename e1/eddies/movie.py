"""Optional offline MP4 of the actual viewer. Requires Playwright Chromium and imageio-ffmpeg."""

import argparse
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

if __package__:
    from .profiles import PRIVATE, PROFILES
else:
    from profiles import PRIVATE, PROFILES
SIZE = {"width": 1600, "height": 900}
# Use the same viewer data and color scale for every frame of a clip.
STYLE = """
main{max-width:none;padding:26px 52px}
#selectors,.timeline,.keys,.status,#probe,#outlines,details,.tabs,#explanation{display:none}
header{align-items:center;margin-bottom:12px;padding-bottom:19px;border-bottom:1px solid var(--line)}
header>div:last-child{text-align:right;font-size:19px;color:var(--sub)}
#stamp{font-size:38px;color:var(--text);font-weight:600;letter-spacing:-.03em}
#stamp span{font-size:19px;color:var(--sub);letter-spacing:0}
.kicker{font-size:15px} h1{font-size:38px}
#brief{margin:2px 0 25px;display:flex;justify-content:space-between;font-size:18px;color:var(--sub)}
.map-title{font-size:24px;margin-bottom:12px}
.map-title small{font-size:18px;color:var(--sub)}
#outlineKey{font-size:16px}
.map:nth-child(2) small{color:var(--a)} .map:nth-child(3) small{color:var(--b)}
.tics,.ylabels{font-size:14px}.ylabels{width:46px;left:-51px}
.legend,.legend .sub,.caption,.caption b{font-size:17px}
.legend{margin:21px 0}
#trace{height:115px}
#guide{margin:18px 0 0;font-size:17px;color:var(--text);display:flex;justify-content:space-between}
footer{font-size:15px;margin-top:12px}
"""


def select(page, sid):
    # The movie layout hides the form; use its regular slice-loading path.
    page.evaluate("sid => { $('case').value = sid; loadSlice(); }", sid)
    page.locator(f'body[data-ready="{sid}-elc_M0-8"]:not(.loading)').wait_for(timeout=6000)


def layout(page, profile, right):
    if page.evaluate("[primary.label, H]") != [profile.label, profile.history]:
        raise ValueError("Viewer and movie model differ")
    if right == "model" and not page.evaluate("Boolean(baseline)"):
        raise ValueError("Render with --compare first")
    page.add_style_tag(content=STYLE)
    page.select_option("#third", right)
    page.evaluate(
        """rightMap => {
      const compare=rightMap==='model', outlines=rightMap==='outlines';
      document.querySelector('h1').textContent='Electron density fluctuations';
      document.querySelector('header>div:last-child').insertAdjacentHTML('beforeend','<div id="stamp"></div><div id="run"></div>');
      const brief=document.createElement('div');brief.id='brief';
      const modelTitle = compare ? 'FAFT zero-shift · Free rollouts' : 'FAFT zero-shift ' + primary.label + ' targets';
      brief.innerHTML=`<span>${modelTitle} · ${H} input frames · 2 µs per step</span><span>Plane 9 / 16 · 36 × 24 cells · Bilinear display</span>`;
      $('maps').before(brief);
      document.querySelector('footer').insertAdjacentHTML('beforebegin',`<div id="guide"><span>Free rollout: seed once, then use predictions. &nbsp; One-step reset: use the last ${H} solver frames at every step.</span><span>First 16 µs shown at ¼ speed</span></div>`);
      if (outlines) $('guide').firstElementChild.textContent='White: Gkeyll.  Dashed lime: free rollout.  Same levels: ±1.5 × Gkeyll fluctuation RMS over this clip.';
      if (compare) {
        const training = m => `${m.depth} blocks, ${m.loss}, B${m.batch}`;
        const details = primary.depth !== baseline.depth ?
          ` ${training(primary)} vs ${training(baseline)}.` :
          primary.trainingRuns !== baseline.trainingRuns ? ` Training: ${primary.trainingRuns} vs ${baseline.trainingRuns} runs.` : '';
        $('guide').firstElementChild.textContent=`Same ${H} Gkeyll inputs, then predictions only.`+details;
      }
      $('forecastName').textContent=compare ? primary.label+' targets' : 'Free rollout';
      $('third').style.display='none';
      $('third').before(compare ? baseline.label+' targets' : outlines ? 'Outlines' : 'One-step reset');
      window.movieFrame = k => {
        jump(k);
        const run=current.run;
        $('stamp').innerHTML=`${sign(2*k)} µs <span> / 200 µs &nbsp; · &nbsp; Frame ${config.start+k}</span>`;
        $('run').textContent=`Run ${run.id}   ·   κ ${run.k.toFixed(1)}   ·   δ ${sign(run.d)}`;
        labels[0].textContent=k>0?'Solver reference':'Last input';
        labels[1].textContent=k>0?'r = '+current.scores.free[k].cor.toFixed(3):'Initial condition';
        const right=compare ? current.baseline.free : current.scores.reset;
        labels[2].textContent=k>0?'r = '+right[k].cor.toFixed(3):'Initial condition';
      };
      window.movieFrame(0);
    }""",
        right,
    )
    if page.evaluate(
        "document.documentElement.scrollHeight > innerHeight || document.body.scrollWidth > innerWidth"
    ):
        raise ValueError("Unexpected viewport overflow")


def frame(page, lead):
    page.evaluate("(k)=>window.movieFrame(k)", lead)
    return page.screenshot(type="jpeg", quality=97, animations="disabled")


def film(page, folder, runs, errors, destination):
    dest = folder / destination.name
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-framerate",
        "8",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-threads",
        "4",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as stream:
        for sid in runs:
            select(page, sid)
            for k in range(101):
                if any(
                    os.path.lexists(p / "HOLD")
                    for p in (destination.parent, PRIVATE, *PRIVATE.parents[:3])
                ):
                    raise RuntimeError("HOLD")
                jpeg = frame(page, k)
                if errors:
                    raise RuntimeError("Viewer failed")
                # Hold the last input, slow down the first 16 µs, then play all steps at 8 fps.
                repeats = 8 if k in (0, 100) else (4 if k <= 8 else 1)
                stream.stdin.write(jpeg * repeats)
            print("rendered", sid, flush=True)
        stream.stdin.close()
        if stream.wait(timeout=45):
            raise RuntimeError("Movie encoder failed")
    os.replace(dest, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chromium", type=str, help="Optional local Chromium executable")
    parser.add_argument(
        "--preview", action="store_true", help="Render one still, without encoding a movie"
    )
    parser.add_argument("--model", choices=PROFILES, default="m-200k")
    views = parser.add_mutually_exclusive_group()
    views.add_argument("--compare-models", action="store_true", help="Compare two free rollouts")
    views.add_argument("--outlines", action="store_true", help="Compare solver and free contours")
    args = parser.parse_args()
    os.umask(0o077)
    profile = PROFILES[args.model]
    root = profile.folder
    viewer = root / "viewer/index.html"
    if not viewer.is_file():
        raise FileNotFoundError(viewer)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, executable_path=args.chromium, args=["--disable-background-networking"]
        )
        try:
            page = browser.new_page(viewport=SIZE, device_scale_factor=1)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.route(
                "**/*",
                lambda route: (
                    route.continue_()
                    if route.request.url.startswith(viewer.parent.as_uri() + "/")
                    else route.abort()
                ),
            )
            page.goto(viewer.as_uri())
            page.locator("body[data-ready]").wait_for(timeout=6000)
            runs = page.eval_on_selector_all("#case option", "options => options.map(o=>o.value)")
            right = "model" if args.compare_models else "outlines" if args.outlines else "other"
            stem = {"model": "comparison", "outlines": "outlines", "other": "eddies"}[right]
            layout(page, profile, right)
            with TemporaryDirectory(dir=root) as folder:
                frame(page, 4)
                png = Path(folder) / ("preview.png" if right == "other" else f"{stem}.png")
                page.screenshot(path=png)
                if errors:
                    raise RuntimeError("Page error")
                os.replace(png, root / png.name)
                if not args.preview:
                    dest = root / f"{stem}.mp4"
                    film(page, Path(folder), runs, errors, dest)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
