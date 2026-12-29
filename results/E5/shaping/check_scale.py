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
        if errors:
            raise ValueError(errors)
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    check(parser.parse_args().path)
