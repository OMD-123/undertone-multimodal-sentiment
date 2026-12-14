"""
Records the product demo video (web/media/demo.mp4 and a poster image) from the
running app. A scripted "director" in the page draws a cursor, moves it smoothly,
types a caption, drags in an image and a voice clip, presses Analyse and zooms the
camera on each area, while Chrome's screencast captures high-resolution frames.
Everything shown is the real app producing a real result.

    python app.py                 # in another terminal, wait for "Models ready"
    python tools/record_demo.py
"""

import asyncio
import base64
import os
import shutil
import subprocess
import tempfile
import time

import imageio_ffmpeg
from playwright.async_api import async_playwright

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = "http://127.0.0.1:5000/"
W, H, DSF = 1280, 800, 1.5
OUT_MP4 = os.path.join(HERE, "web", "media", "demo.mp4")
OUT_POSTER = os.path.join(HERE, "web", "media", "demo-poster.jpg")
OUT_GIF = os.path.join(HERE, "web", "media", "demo.gif")
CAPTION = "Oh great, another delay. Just what I needed."
FF = 6   # waiting while the models run is shown sped up, with an on-screen badge
NO_GRAIN = False
SPEED = 1.6   # whole video plays this much faster than real time
END_HOLD = 2.0   # seconds the final frame stays on screen

DIRECTOR_JS = r"""
(() => {
  const ease = 'cubic-bezier(.22,.61,.36,1)';
  const body = document.body, html = document.documentElement;
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  html.style.scrollBehavior = 'auto';
  body.style.transformOrigin = '0 0';
  body.style.transform = 'translate(0px, 0px) scale(1)';
  const st = { s: 1, tx: 0, ty: 0, x: innerWidth * 0.66, y: innerHeight * 0.62 };

  const cur = document.createElement('div');
  cur.innerHTML = '<svg width="26" height="30" viewBox="0 0 26 30"><path d="M3 2 L3 24 L9 18.5 L13.2 27.5 L17 25.8 L12.9 17 L21 17 Z" fill="#fff" stroke="#111" stroke-width="1.6" stroke-linejoin="round"/></svg>';
  Object.assign(cur.style, { position: 'fixed', left: '-3px', top: '-2px', zIndex: 2147483647, pointerEvents: 'none',
    filter: 'drop-shadow(0 3px 6px rgba(0,0,0,.5))', transform: `translate(${st.x}px, ${st.y}px)` });
  html.appendChild(cur);
  const ring = document.createElement('div');
  Object.assign(ring.style, { position: 'fixed', left: '-17px', top: '-17px', width: '34px', height: '34px', borderRadius: '50%',
    border: '2px solid rgba(246,92,79,.95)', background: 'rgba(246,92,79,.2)', zIndex: 2147483646, pointerEvents: 'none', opacity: 0 });
  html.appendChild(ring);
  const chip = document.createElement('div');
  Object.assign(chip.style, { position: 'fixed', left: 0, top: 0, zIndex: 2147483645, pointerEvents: 'none', display: 'none',
    padding: '7px 12px 7px 7px', borderRadius: '8px', background: '#2b2725', border: '1px solid #4d4642', color: '#eee',
    font: '12px ui-monospace, Consolas, monospace', boxShadow: '0 12px 30px rgba(0,0,0,.55)', alignItems: 'center', gap: '10px' });
  html.appendChild(chip);

  function apply(ms) {
    body.style.transition = `transform ${ms}ms ${ease}`;
    body.style.transform = `translate(${st.tx}px, ${st.ty}px) scale(${st.s})`;
  }
  function el(sel) { return typeof sel === 'string' ? document.querySelector(sel) : sel; }
  function docRect(e) {          // element rectangle in unzoomed page coordinates
    const r = e.getBoundingClientRect(), b = body.getBoundingClientRect();
    return { x: (r.left - b.left) / st.s, y: (r.top - b.top) / st.s, w: r.width / st.s, h: r.height / st.s };
  }
  async function zoomTo(sel, scale, ms = 1000, fx = .5, fy = .5) {
    const d = docRect(el(sel)), b = body.getBoundingClientRect();
    const ox = b.left - st.tx, oy = b.top - st.ty;                  // body origin with no transform
    const cx = d.x + d.w * fx, cy = d.y + d.h * fy;
    let tx = innerWidth / 2 - ox - scale * cx, ty = innerHeight / 2 - oy - scale * cy;
    tx = Math.min(-ox, Math.max(tx, innerWidth - ox - scale * body.offsetWidth));
    ty = Math.min(-oy, Math.max(ty, innerHeight - oy - scale * body.offsetHeight));
    Object.assign(st, { s: scale, tx, ty }); apply(ms); await sleep(ms + 60);
  }
  async function zoomOut(ms = 900) { Object.assign(st, { s: 1, tx: 0, ty: 0 }); apply(ms); await sleep(ms + 60); }
  function chipTo(ms) {
    chip.style.transition = `transform ${ms}ms ${ease}, opacity .25s`;
    chip.style.transform = `translate(${st.x + 16}px, ${st.y + 20}px)`;
  }
  async function moveTo(x, y, ms = 900) {
    cur.style.transition = `transform ${ms}ms ${ease}`;
    cur.style.transform = `translate(${x}px, ${y}px)`;
    st.x = x; st.y = y;
    if (chip.style.display !== 'none') chipTo(ms);
    await sleep(ms + 40);
  }
  async function moveToEl(sel, fx = .5, fy = .5, ms = 900) {
    const r = el(sel).getBoundingClientRect();
    await moveTo(r.left + r.width * fx, r.top + r.height * fy, ms);
  }
  async function click() {
    ring.style.transition = 'none'; ring.style.opacity = 1;
    ring.style.transform = `translate(${st.x}px, ${st.y}px) scale(.35)`;
    void ring.offsetWidth;
    ring.style.transition = 'transform .5s ease-out, opacity .5s ease-out';
    ring.style.transform = `translate(${st.x}px, ${st.y}px) scale(1.6)`; ring.style.opacity = 0;
    cur.style.transition = 'transform 90ms ease-out';
    cur.style.transform = `translate(${st.x}px, ${st.y}px) scale(.86)`;
    await sleep(110);
    cur.style.transform = `translate(${st.x}px, ${st.y}px) scale(1)`;
    await sleep(160);
  }
  function easeInOut(k) { return k < .5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2; }
  function animate(from, to, ms, set) {
    const t0 = performance.now();
    return new Promise(res => { (function f(t) { const k = Math.min(1, (t - t0) / ms); set(from + (to - from) * easeInOut(k)); k < 1 ? requestAnimationFrame(f) : res(); })(t0); });
  }
  async function scrollToEl(sel, offset = 62, ms = 1200) {
    const y = el(sel).getBoundingClientRect().top + scrollY - offset;
    await animate(scrollY, y, ms, v => window.scrollTo(0, v));
  }
  async function scrollCardTo(cardSel, targetText, offset = 46, ms = 1300) {
    const card = el(cardSel);
    const target = [...card.querySelectorAll('.sect')].find(s => s.textContent.trim().startsWith(targetText));
    const to = target ? card.scrollTop + (target.getBoundingClientRect().top - card.getBoundingClientRect().top) / st.s - offset : 0;
    await animate(card.scrollTop, to, ms, v => { card.scrollTop = v; });
  }
  async function scrollCardTop(cardSel, ms = 900) { const card = el(cardSel); await animate(card.scrollTop, 0, ms, v => { card.scrollTop = v; }); }
  async function dragFile(name, mime, label, thumb) {
    const blob = await (await fetch('/samples/' + name)).blob();
    const file = new File([blob], label, { type: mime });
    chip.innerHTML = '';
    if (thumb) { const im = new Image(); im.src = thumb; im.style.cssText = 'width:34px;height:34px;object-fit:cover;border-radius:4px;display:block'; chip.appendChild(im); }
    else { const ic = document.createElement('div'); ic.innerHTML = '<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#f65c4f" stroke-width="1.8"><path d="M12 3v18M8 7v10M4 10v4M16 7v10M20 10v4"/></svg>'; chip.appendChild(ic); }
    const t = document.createElement('span'); t.textContent = label; chip.appendChild(t);
    await moveTo(innerWidth - 70, innerHeight - 70, 650);
    chip.style.display = 'flex'; chip.style.opacity = 0; chip.style.transition = 'none';
    chip.style.transform = `translate(${st.x + 16}px, ${st.y + 20}px)`;
    void chip.offsetWidth; chip.style.transition = 'opacity .25s'; chip.style.opacity = 1;
    await sleep(320);
    body.classList.add('dragging'); document.getElementById('drop').classList.add('over');
    await moveToEl('#drop', .42, .5, 1250);
    await sleep(260);
    const dt = new DataTransfer(); dt.items.add(file);
    document.dispatchEvent(new DragEvent('drop', { dataTransfer: dt, bubbles: true, cancelable: true }));
    chip.style.opacity = 0; await sleep(260); chip.style.display = 'none';
    body.classList.remove('dragging'); document.getElementById('drop').classList.remove('over');
  }
  const ff = document.createElement('div');
  ff.textContent = 'FAST-FORWARD \u00d76 \u00b7 the real time is shown in the result';
  Object.assign(ff.style, { position: 'fixed', left: '50%', top: '18px', transform: 'translateX(-50%)', zIndex: 2147483644,
    pointerEvents: 'none', display: 'none', padding: '7px 14px', borderRadius: '99px', background: 'rgba(20,17,16,.92)',
    border: '1px solid rgba(246,92,79,.6)', color: '#ff8a7f', font: '600 12px ui-monospace, Consolas, monospace', letterSpacing: '.08em' });
  html.appendChild(ff);
  function ffOn() { ff.style.display = 'block'; }
  function ffOff() { ff.style.display = 'none'; }
  window.__dir = { ffOn, ffOff, sleep, zoomTo, zoomOut, moveTo, moveToEl, click, scrollToEl, scrollCardTo, scrollCardTop, dragFile };
})();
"""


ff_window = []


async def record():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        ctx = await browser.new_context(viewport={"width": W, "height": H}, device_scale_factor=DSF)
        page = await ctx.new_page()
        await page.goto(URL)
        await page.wait_for_function("document.getElementById('status').className.includes('ready')", timeout=180000)
        await page.add_style_tag(content="html{scrollbar-width:none} html::-webkit-scrollbar{display:none}")
        if NO_GRAIN:   # the grain texture makes GIFs huge; the page itself keeps it
            await page.add_style_tag(content="body::before, body::after { display: none !important; }")
        await page.evaluate(DIRECTOR_JS)
        await page.wait_for_timeout(700)

        cdp = await ctx.new_cdp_session(page)
        frames = []
        ff_window.clear()

        def on_frame(prm):
            frames.append((prm["metadata"]["timestamp"], prm["data"]))
            asyncio.ensure_future(cdp.send("Page.screencastFrameAck", {"sessionId": prm["sessionId"]}))

        cdp.on("Page.screencastFrame", on_frame)
        await cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92,
                                                "maxWidth": int(W * DSF), "maxHeight": int(H * DSF)})
        d = page.evaluate

        await page.wait_for_timeout(2200)                                    # hero run animating
        await d("__dir.moveToEl('.hero .btn', .5, .5, 1000)")
        await d("__dir.click()")
        await d("__dir.scrollToEl('#workbench', 62, 1300)")
        await page.wait_for_timeout(250)
        await d("__dir.zoomTo('#form', 1.55, 1100, .5, .26)")
        await d("__dir.moveToEl('#text', .25, .5, 800)")
        await d("__dir.click()")
        await d("document.getElementById('text').focus()")
        await page.keyboard.type(CAPTION, delay=45)
        await page.wait_for_timeout(450)
        await d("__dir.zoomTo('#form', 1.55, 900, .5, .62)")
        await d("__dir.dragFile('sad.png', 'image/png', 'gloomy-photo.png', '/samples/sad.png')")
        await page.wait_for_timeout(450)
        await d("__dir.dragFile('speech_sarcastic.wav', 'audio/wav', 'voice-clip.wav', null)")
        await page.wait_for_timeout(800)
        await d("__dir.zoomOut(1000)")
        await d("__dir.moveToEl('#go', .5, .5, 850)")
        await d("__dir.click()")
        await d("document.getElementById('form').requestSubmit()")
        await page.wait_for_timeout(200)
        await d("__dir.zoomTo('#result', 1.45, 1000, .34, .2)")
        await d("__dir.moveTo(innerWidth * .84, innerHeight * .8, 900)")
        done = "!document.getElementById('go').disabled && !!document.querySelector('#result .word')"
        try:
            await page.wait_for_function(done, timeout=2500)
        except Exception:
            await d("__dir.ffOn()")
            ff_window.append(time.time())
            await page.wait_for_function(done, timeout=420000)
            ff_window.append(time.time())
            await d("__dir.ffOff()")
        await page.wait_for_timeout(1500)
        await d("__dir.moveToEl('#result .badge', .5, .5, 1000)")
        await page.wait_for_timeout(1500)
        for tab, hold in (("Readers", 1600), ("Trace", 1900), ("Summary", 900)):
            find = f"[...document.querySelectorAll('#result .tab')].find(t => t.textContent.trim() === '{tab}')"
            await d(f"__dir.moveToEl({find}, .5, .5, 750)")
            await d("__dir.click()")
            await d(f"{find}.click()")
            await page.wait_for_timeout(hold)
        await d("__dir.zoomOut(1000)")
        await d("__dir.moveTo(innerWidth * .97, innerHeight * .95, 900)")
        await page.wait_for_timeout(1800)

        await cdp.send("Page.stopScreencast")
        await page.wait_for_timeout(300)
        await browser.close()
    return frames


def make_gif(mp4, gif):
    """800 px, 10 fps, 128-colour palette: readable and about 15 MB for a 30 s run."""
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-i", mp4, "-vf",
                    "fps=10,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];"
                    "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle", "-loop", "0", gif], check=True)


def encode(frames):
    frames.sort(key=lambda f: f[0])
    tmp = tempfile.mkdtemp()
    lines = ["ffconcat version 1.0"]
    for i, (ts, data) in enumerate(frames):
        name = f"f{i:05d}.jpg"
        with open(os.path.join(tmp, name), "wb") as fh:
            fh.write(base64.b64decode(data))
        if i + 1 < len(frames):
            dur = (frames[i + 1][0] - ts) / SPEED
            if len(ff_window) == 2 and ff_window[0] <= ts < ff_window[1]:
                dur /= FF
        else:
            dur = END_HOLD
        lines += [f"file '{name}'", f"duration {max(dur, 0.001):.4f}"]
    lines.append(f"file 'f{len(frames) - 1:05d}.jpg'")
    listing = os.path.join(tmp, "frames.txt")
    with open(listing, "w") as fh:
        fh.write("\n".join(lines))
    os.makedirs(os.path.dirname(OUT_MP4), exist_ok=True)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", listing,
                    "-vf", "fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p",
                    "-c:v", "libx264", "-preset", "slow", "-crf", "21", "-movflags", "+faststart", "-an", OUT_MP4],
                   check=True)
    shutil.copy(os.path.join(tmp, f"f{len(frames) - 1:05d}.jpg"), OUT_POSTER)
    span = sum(float(l.split()[1]) for l in lines if l.startswith("duration"))
    shutil.rmtree(tmp, ignore_errors=True)
    return span


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Record the Undertone demo")
    ap.add_argument("--no-grain", action="store_true", help="hide the grain texture (for a much smaller GIF)")
    ap.add_argument("--out", default=OUT_MP4)
    ap.add_argument("--poster", default=OUT_POSTER)
    ap.add_argument("--gif", default=OUT_GIF, help="also write the GIF shown on the page ('' to skip)")
    a = ap.parse_args()
    NO_GRAIN, OUT_MP4, OUT_POSTER = a.no_grain, a.out, a.poster
    captured = asyncio.run(record())
    seconds = encode(captured)
    size = os.path.getsize(OUT_MP4) / 1e6
    print(f"{len(captured)} frames, {seconds:.1f} s -> {OUT_MP4} ({size:.1f} MB)")
    if a.gif:
        make_gif(OUT_MP4, a.gif)
        print(f"gif -> {a.gif} ({os.path.getsize(a.gif) / 1e6:.1f} MB)")
