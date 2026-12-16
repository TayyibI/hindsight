"""Capture real footage of the running app as JPEG frames plus coordinates.

    ANTHROPIC_API_KEY=cached-only uvicorn hindsight.app:app --port 8011 &
    cd video && python capture.py && python render.py land master hindsight.mp4
"""
import asyncio, json, sys
from pathlib import Path
from playwright.async_api import async_playwright
RULE = "Flag dates 7 to 45 days out that are already over 85% on the books."
REC = Path(__file__).resolve().parents[1] / "reports" / "recording"; REC.mkdir(parents=True, exist_ok=True)

async def shoot(p):
    b = await p.chromium.launch(); pg = await b.new_page(viewport={"width": 1280, "height": 760}, device_scale_factor=2)
    errs = []; pg.on("pageerror", lambda e: errs.append(str(e)))
    resp = {}
    async def grab(r):
        for k in ("compile", "replay", "drill_real"):
            if r.url.endswith("/api/" + k): resp[k] = await r.json()
    pg.on("response", lambda r: asyncio.ensure_future(grab(r)))
    gate = asyncio.Event()
    async def hold(route):
        await gate.wait(); await route.continue_()
    await pg.route("**/api/replay", hold)
    await pg.goto("http://127.0.0.1:8011/"); await pg.wait_for_timeout(1500)
    await pg.evaluate("document.fonts.ready")
    SIZES = {"desk": (1280, 760), "mob": (540, 900)}
    for n in SIZES: (Path("footage") / n).mkdir(parents=True, exist_ok=True)
    async def snap(fname, full=True):
        for n, (w, h) in SIZES.items():
            await pg.set_viewport_size({"width": w, "height": h}); await pg.wait_for_timeout(120)
            await pg.screenshot(path=f"footage/{n}/{fname}", type="jpeg", quality=92, full_page=full)
    async def box(sel):
        return await pg.evaluate(f"(()=>{{const r=document.querySelector('{sel}').getBoundingClientRect();return [r.x+scrollX,r.y+scrollY,r.width,r.height]}})()")
    async def meta_all(extra):
        out = {}
        for n, (w, h) in SIZES.items():
            await pg.set_viewport_size({"width": w, "height": h}); await pg.wait_for_timeout(150)
            m = {"vw": w, "vh": h, "dsf": 2, "page_h": await pg.evaluate("document.documentElement.scrollHeight")}
            for k in ("#sentence", "#run", "#p-rule", "#p-receipt", "#p-strip", "#p-drill", "#p-gate", "#p-tight"):
                m[k.strip("#")] = await box(k)
            m["cells"] = await pg.evaluate("[...document.querySelectorAll('#drill .cell, #gate .cell, #receipt .col')].map(e=>{const r=e.getBoundingClientRect();return [e.closest('section').id,r.x+scrollX,r.y+scrollY,r.width,r.height]})")
            m["dot"] = await pg.evaluate(f"""(()=>{{const r=document.querySelector('circle.dot[data-i="{extra}"]').getBoundingClientRect();return [r.x+r.width/2+scrollX,r.y+r.height/2+scrollY]}})()""")
            out[n] = m
        return out
    for k in range(len(RULE) + 1):
        await pg.fill("#sentence", RULE[:k])
        await snap(f"type_{k:03d}.jpg", full=False)
    await pg.set_viewport_size({"width": 1280, "height": 760})
    await pg.click("#run"); await pg.wait_for_selector("#p-rule:not([hidden])"); await pg.wait_for_timeout(300)
    await snap("compiled.jpg")
    gate.set(); await pg.wait_for_selector("circle.dot"); await pg.wait_for_timeout(600)
    await snap("replayed.jpg")
    i = await pg.evaluate("""()=>[...document.querySelectorAll('circle.dot')].find(c=>c.querySelector('title').textContent.startsWith('2016-11-05')).dataset.i""")
    await pg.dispatch_event(f'circle.dot[data-i="{i}"]', "click"); await pg.wait_for_selector(".night"); await pg.wait_for_timeout(500)
    await snap("drilled.jpg")
    M = await meta_all(i)
    for n in SIZES: (Path("footage") / n / "meta.json").write_text(json.dumps(M[n], indent=1))
    r = dict(resp["replay"]); r.pop("episodes", None); r.pop("timeline", None)
    for k, v in (("compile", resp["compile"]), ("replay", r), ("drill_real", resp["drill_real"])):
        (REC / f"{k}.json").write_text(json.dumps(v, indent=1, default=str))
    print("errors", errs, "ms", r["replay_ms"], {n: M[n]["page_h"] for n in M}, {n: M[n]["dot"] for n in M})
    await b.close()

async def main():
    async with async_playwright() as p:
        await shoot(p)
asyncio.run(main())
