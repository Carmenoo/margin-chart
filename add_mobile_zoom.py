"""
Adds two-finger pinch zoom to the PHONE view of the generated chart pages.

Run this AFTER margin_cycle_pipeline.py. It does not change that file; it only
edits the HTML files that it produced (safe to run more than once).
"""
import os

FILES = [
    "margin_cycles_1997_2026.html",
    "margin_cycles_2025_2026_zoom.html",
]
MARK = "<!-- mobile-zoom-addon -->"

JS = r"""
(function () {
  try {
    if (typeof chartDiv === 'undefined' || typeof baseTraces === 'undefined') return;

    // ---- touch behaviour: one finger scrolls page (Scroll mode) or drags chart (Pan mode) ----
    var st = document.createElement('style');
    st.textContent = '@media (max-width:700px){' +
      '#chart.zs,#chart.zs *{touch-action:pan-y !important}' +
      '#chart.zd,#chart.zd *{touch-action:none !important}}';
    document.head.appendChild(st);

    function applyMode() {
      chartDiv.classList.remove('zs', 'zd');
      if (isMobile) chartDiv.classList.add(panMode ? 'zd' : 'zs');
    }
    function lockY() {  // dragging then only moves along time; Y is re-fitted automatically
      if (!isMobile) return;
      Plotly.relayout(chartDiv, { 'yaxis.fixedrange': true, 'yaxis2.fixedrange': true, 'yaxis3.fixedrange': true });
    }

    // ---- time helpers ----
    function toMs(v) {
      if (typeof v === 'number') return v;
      var t = String(v).replace(' ', 'T');
      if (t.length === 10) t += 'T00:00:00';
      if (!/[zZ]|[+-]\d\d:?\d\d$/.test(t)) t += 'Z';
      return Date.parse(t);
    }
    function iso(ms) { return new Date(ms).toISOString().replace('T', ' ').slice(0, 19); }

    // ---- data used to re-fit the Y axes to the zoomed window ----
    function mkSeries(name) {
      var tr = baseTraces.filter(function (t) { return t.name === name; })[0];
      return tr ? { t: tr.x.map(toMs), v: tr.y } : null;
    }
    var S1 = mkSeries('Market Index (Close)');
    var S2 = mkSeries('Margin Debt YoY (%)');
    var S3 = mkSeries('Daily Volume Z-Score');
    if (!S1) return;
    var DATA_MIN = S1.t[0], DATA_MAX = S1.t[S1.t.length - 1];
    var FULL_SPAN = DATA_MAX - DATA_MIN, MIN_SPAN = 20 * 86400000;

    function rangeOf(sr, a, b) {
      if (!sr) return null;
      var lo = Infinity, hi = -Infinity;
      for (var i = 0; i < sr.t.length; i++) {
        var t = sr.t[i];
        if (t < a || t > b) continue;
        var v = sr.v[i];
        if (v === null || v === undefined || isNaN(v)) continue;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      return lo <= hi ? [lo, hi] : null;
    }
    function padded(r, include) {
      var lo = r[0], hi = r[1];
      include.forEach(function (v) { lo = Math.min(lo, v); hi = Math.max(hi, v); });
      var pad = (hi - lo || 1) * 0.08;
      return [lo - pad, hi + pad];
    }
    function fitUpdate(a, b) {
      var u = {};
      var r1 = rangeOf(S1, a, b);
      if (r1 && r1[0] > 0) u['yaxis.range'] = [Math.log10(r1[0] / 1.03), Math.log10(r1[1] * 1.03)];
      var r2 = rangeOf(S2, a, b);
      if (r2) u['yaxis2.range'] = padded(r2, [-20, 40]);
      var r3 = rangeOf(S3, a, b);
      if (r3) u['yaxis3.range'] = padded(r3, [0, 2]);
      return u;
    }

    // after a one-finger drag (Pan mode) re-fit Y to what is visible
    chartDiv.on('plotly_relayout', function (ev) {
      if (!isMobile) return;
      var keys = Object.keys(ev);
      var hasX = keys.some(function (k) { return k.indexOf('xaxis.range') === 0; });
      var hasY = keys.some(function (k) { return k.indexOf('yaxis') === 0; });
      if (hasX && !hasY) {
        var xa = chartDiv._fullLayout && chartDiv._fullLayout.xaxis;
        if (xa) Plotly.relayout(chartDiv, fitUpdate(toMs(xa.range[0]), toMs(xa.range[1])));
      }
    });

    // ---- two-finger pinch zoom ----
    var pinch = null, pending = null, raf = 0;
    function dist(t) { return Math.hypot(t[0].clientX - t[1].clientX, t[0].clientY - t[1].clientY); }
    function clamp01(v) { return Math.min(1, Math.max(0, v)); }
    function applyPinch() {
      raf = 0;
      if (!pending) return;
      var u = fitUpdate(pending.a, pending.b);
      u['xaxis.range'] = [iso(pending.a), iso(pending.b)];
      Plotly.relayout(chartDiv, u);
    }
    chartDiv.addEventListener('touchstart', function (e) {
      if (!isMobile || e.touches.length !== 2) { pinch = null; return; }
      var xa = chartDiv._fullLayout && chartDiv._fullLayout.xaxis;
      if (!xa) return;
      e.stopPropagation();
      if (e.cancelable) e.preventDefault();
      var a = toMs(xa.range[0]), b = toMs(xa.range[1]);
      var left = chartDiv.getBoundingClientRect().left + xa._offset;
      var mx = (e.touches[0].clientX + e.touches[1].clientX) / 2;
      var frac = clamp01((mx - left) / xa._length);
      pinch = { d0: dist(e.touches), span: b - a, center: a + frac * (b - a), left: left, len: xa._length };
    }, { capture: true, passive: false });
    chartDiv.addEventListener('touchmove', function (e) {
      if (!pinch || e.touches.length !== 2) return;
      e.stopPropagation();
      if (e.cancelable) e.preventDefault();
      var d = dist(e.touches);
      if (d < 10) return;
      var mx = (e.touches[0].clientX + e.touches[1].clientX) / 2;
      var frac = clamp01((mx - pinch.left) / pinch.len);
      var span = Math.min(Math.max(pinch.span * pinch.d0 / d, MIN_SPAN), FULL_SPAN);
      var a = pinch.center - frac * span, b = a + span;
      if (a < DATA_MIN) { a = DATA_MIN; b = a + span; }
      if (b > DATA_MAX) { b = DATA_MAX; a = b - span; }
      pending = { a: a, b: b };
      if (!raf) raf = requestAnimationFrame(applyPinch);
    }, { capture: true, passive: false });
    function endPinch(e) { if (pinch && e.touches.length < 2) pinch = null; }
    chartDiv.addEventListener('touchend', endPinch, { capture: true });
    chartDiv.addEventListener('touchcancel', endPinch, { capture: true });

    // ---- hook the existing Mode button, rotate/resize, and first load ----
    if (typeof modeBtn !== 'undefined' && modeBtn.onclick) {
      var oldClick = modeBtn.onclick;
      modeBtn.onclick = function () { oldClick.apply(this, arguments); applyMode(); };
    }
    var timer = 0;
    window.addEventListener('resize', function () {
      clearTimeout(timer);
      timer = setTimeout(function () { applyMode(); lockY(); }, 200);
    });
    applyMode();
    lockY();
    if (isMobile && typeof info !== 'undefined' && info.textContent.indexOf('Pinch') < 0) {
      info.textContent = 'Pinch with 2 fingers to zoom the chart. ' + info.textContent;
    }
  } catch (err) {
    console.error('mobile zoom add-on failed:', err);
  }
})();
"""

ADDON = "\n" + MARK + "\n<script>" + JS + "</script>\n"


def main():
    for name in FILES:
        if not os.path.exists(name):
            print(f"SKIP (not found): {name}")
            continue
        with open(name, encoding="utf-8") as f:
            html = f.read()
        if MARK in html:
            print(f"Already added: {name}")
            continue
        i = html.rfind("</body>")
        if i < 0:
            print(f"WARNING: no </body> in {name}, skipped")
            continue
        html = html[:i] + ADDON + html[i:]
        with open(name, "w", encoding="utf-8") as f:
            f.write(html)
        print(f"Added mobile zoom to: {name}")


if __name__ == "__main__":
    main()
