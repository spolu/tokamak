"""Exercise the complete radial slider on a populated local atlas. Requires Playwright and Chrome."""

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

SWEEP = """([target,source,i])=>{
 const click=s=>document.querySelector(s).click();
 if(data.pilot)click(`[data-mode=${target}]`);
 if(source)click(`[data-value=${source}]`);
 click(`[data-i="${i}"]`);
 const slider=document.getElementById('radius');
 const first=document.querySelector('[data-id]');
 const legend=()=>['low','high','ramp'].map(id=>{
   const el=document.getElementById(id);return el.textContent+el.style.background;
 }).join('|');
 const expected=legend();
 const axes=()=>Array.from(document.querySelectorAll('#cards svg'),svg=>
   Array.from(svg.querySelectorAll('text[text-anchor=end]'),t=>t.textContent).join('|')).join(';');
 window.fixedAxes??=axes();
 const palette=new Set();
 for(let x=1;x<=34;x++){
   slider.value=x;slider.dispatchEvent(new Event('input',{bubbles:true}));
   if(cell!==x || !first.isConnected || legend()!==expected)throw Error(`Scale or layout changed at ${x}`);
   if(axes()!==window.fixedAxes)throw Error(`Profile axes changed at ${x}`);
   palette.add(Array.from(document.querySelectorAll('[data-id]'),b=>b.style.backgroundColor).join('|'));
 }
 if(palette.size<2)throw Error('Maps did not update');
 return expected;
}"""


def check_ion_axes(page):
    """Regression: a single negative temperature in the previous window flattened both plots."""
    page.locator("[data-mode=dense]").click()
    page.locator("#run").select_option("d1015")
    page.locator("#comparison").select_option("A")
    page.locator("#radius").evaluate(
        "el=>{el.value=32;el.dispatchEvent(new Event('input',{bubbles:true}))}"
    )
    for index, direction in ((2, "↓"), (5, "↑")):
        plot = page.locator(f'svg[data-metric="{index}"]')
        marker = plot.locator("text.outlier")
        if marker.count() != 1 or marker.text_content() != direction:
            raise ValueError(f"Missing off-scale marker: {index}")
        raw = page.evaluate("i=>fmt(read(selected,'A',32,i)[0])", index)
        if raw not in page.locator(".card").nth(index).inner_text():
            raise ValueError("Raw previous-window value not shown")
    if page.evaluate(
        "profileLimits[ionT][0]<0 || profileLimits[ionT][1]>600 || profileLimits[ionQ][1]>100"
    ):
        raise ValueError("Unphysical prediction expanded the shared ion axes")
    for index, direction in ((2, "↓"), (5, "↑")):
        page.locator(f'[data-i="{index}"]').click()
        if page.locator('[data-id="d0821"]').inner_text() != direction:
            raise ValueError("Missing off-scale tile")
    page.locator("#comparison").select_option("none")
    page.locator("#run").select_option("d0002")
    span = page.locator('svg[data-metric="2"] circle').evaluate_all(
        "dots=>{const y=dots.map(d=>+d.getAttribute('cy'));return Math.max(...y)-Math.min(...y)}"
    )
    if span < 10:
        raise ValueError("Ordinary ion temperature profile is flat")


def check(path):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route("https://**", lambda route: route.abort())
        page.route("http://**", lambda route: route.abort())
        page.goto(path.resolve().as_uri())
        modes = ["archive"]
        if page.evaluate("data.pilot"):
            modes.extend(["matched", "fixed"])
        if page.evaluate("!!data.dense"):
            modes.append("dense")
        legends = {}
        for mode in modes:
            layers = ["ref", "model", "diff"] if mode in ("matched", "fixed") else [None]
            for i in range(6):
                scales = [page.evaluate(SWEEP, [mode, layer, i]) for layer in layers]
                for layer, scale in zip(layers, scales, strict=True):
                    key = (i, layer == "diff")
                    if scale != legends.setdefault(key, scale):
                        raise ValueError(f"Different scales: {mode}, {layer}, metric {i}")
            print(mode, len(layers) * 6 * 34, "slider positions verified")
        if page.evaluate("data.dense?.cases.every(c=>c.valid===1000)"):
            check_ion_axes(page)
        if errors:
            raise ValueError(errors)
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    check(parser.parse_args().path)
