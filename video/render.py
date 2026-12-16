"""python render.py FMT CUT out.mp4            -> video   (FMT land|port, CUT master|open|end|thumb; EMAIL=... for the end card)
   python render.py FMT CUT stills t1 t2 ...    -> still_FMT_t.jpg"""
import asyncio, subprocess, sys, os
from pathlib import Path
from playwright.async_api import async_playwright
HERE = Path(__file__).resolve().parent
FPS = 30
SIZE = {"land": (1920, 1080), "port": (1080, 1350), "thumb": (1280, 720)}

async def main():
    fmt, cut = sys.argv[1], sys.argv[2]
    w, h = SIZE["thumb" if cut == "thumb" else fmt]
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(viewport={"width": w, "height": h})
        errs = []; pg.on("pageerror", lambda e: errs.append(str(e)))
        await pg.goto((HERE / "video.html").as_uri() + f"?fmt={fmt}&cut={cut}&email={os.environ.get('EMAIL', '')}")
        await pg.wait_for_function("window.READY === true", timeout=60000)
        if sys.argv[3] == "stills":
            for t in sys.argv[4:]:
                await pg.evaluate(f"render({t})")
                await pg.screenshot(path=str(HERE / f"still_{fmt}_{t}.jpg"), type="jpeg", quality=90)
        elif sys.argv[3].endswith(".png"):
            await pg.evaluate("render(0.9)"); await pg.screenshot(path=sys.argv[3])
        else:
            n = round(await pg.evaluate("window.DURATION") * FPS)
            out = Path(sys.argv[3]); tmp = out.with_name(out.stem + ".part.mp4")
            ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg",
                                   "-i", "-", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-shortest",
                                   "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "veryfast", "-r", str(FPS),
                                   "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE)
            for i in range(n):
                await pg.evaluate(f"render({i / FPS})")
                ff.stdin.write(await pg.screenshot(type="jpeg", quality=92))
            ff.stdin.close()
            if ff.wait() == 0: os.replace(tmp, out); print("wrote", out, n, "frames")
        print("errors", errs)
        await b.close()
asyncio.run(main())
