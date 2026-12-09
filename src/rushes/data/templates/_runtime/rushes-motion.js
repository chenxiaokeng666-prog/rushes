// Rushes motion runtime (Apache-2.0). Copied next to every graphics template when it renders.
//
// Reads window.RUSHES_VARS (vars.js, written by the graphics engine): the template's parameters, its motion block
// from params.json, duration, fps, scale (frame height / 1080) and colours. Fills [data-var] elements, then moves
// every [data-part] element as a function of time only (HyperFrames seeks each frame on its own, "hf-seek"):
//
//   arrival  waterfall entry (cut-the-curve 6): binary visibility, each part starts overlap_frames before the
//            previous one settles, travels from below by its weight's share of the frame, eased power4.out, its blur
//            falling from the peak (10 px text, up to 20 px surfaces) to 0.
//   exit     the mirror, on the shared wrapper ([data-exit]) so the parts leave as one group: every part settled,
//            the wrapper moves the heavy travel onward in the same direction with power4.in over exit.duration, its
//            blur rising to the text peak. The clip's last frame is mid-exit (near peak velocity); the cut to the
//            picture after it is the end of the clip. No opacity tween: blur and opacity on one element break
//            headless compositing.
(function () {
  "use strict";
  var V = window.RUSHES_VARS || {};
  var M = V.motion || {};
  var EASES = {
    "power4.out": function (x) { return 1 - Math.pow(1 - x, 4); },
    "power4.in": function (x) { return x * x * x * x; },
    "expo.out": function (x) { return x >= 1 ? 1 : 1 - Math.pow(2, -10 * x); },
  };
  var clamp = function (x) { return x < 0 ? 0 : x > 1 ? 1 : x; };
  var root = document.documentElement;
  var scale = Number(V.scale) || 1;
  root.style.setProperty("--s", String(scale));
  ["text", "surface", "accent"].forEach(function (k) {
    if (V.colors && V.colors[k]) root.style.setProperty("--" + k, V.colors[k]);
  });

  Array.prototype.forEach.call(document.querySelectorAll("[data-var]"), function (el) {
    var v = V[el.getAttribute("data-var")];
    var s = v === undefined || v === null ? "" : String(v);
    el.textContent = s;
    if (!s) el.setAttribute("data-empty", "1");
  });

  var fps = Number(V.fps) || 30;
  var duration = Number(V.duration) || 1;
  var arrive = M.arrive || {};
  var exit = M.exit || {};
  var weights = M.weights || {};
  var blur = M.blur || {};
  var unit = 1080 * scale; // travel is a share of the frame height
  var dir = arrive.from === "above" ? -1 : 1; // from below: starts lower (+y) and moves up
  var easeIn = EASES[arrive.ease] || EASES["power4.out"];
  var easeOut = EASES[exit.ease] || EASES["power4.in"];
  var overlap = (Number(arrive.overlap_frames) || 1) / fps;

  var parts = [];
  var t = Number(arrive.delay) || 0;
  Array.prototype.forEach.call(document.querySelectorAll("[data-part]"), function (el) {
    var holder = el.querySelector("[data-var]") || (el.hasAttribute("data-var") ? el : null);
    if (holder && holder.getAttribute("data-empty")) { el.style.visibility = "hidden"; return; }
    var w = weights[el.getAttribute("data-part")] || weights.normal || { travel: 0.04, duration: 0.15 };
    var start = parts.length ? Math.max(0, t - overlap) : t;
    var peak = el.hasAttribute("data-surface") ? Number(blur.surface) || 0 : Number(blur.text) || 0;
    parts.push({ el: el, start: start, dur: Number(w.duration), travel: Number(w.travel) * unit, peak: peak });
    t = start + Number(w.duration);
  });
  var exitDur = Number(exit.duration) || 0.3;
  var exitAt = duration - exitDur;
  var group = document.querySelector("[data-exit]");
  var groupBase = ""; // the wrapper carries no transform of its own (templates centre it with flex)
  var groupTravel = Number((weights.heavy || weights.normal || { travel: 0.065 }).travel) * unit;
  var groupPeak = Number(blur.text) || 0;

  function place(el, base, y, b) {
    el.style.transform = base + "translate3d(0," + y.toFixed(3) + "px,0)";
    el.style.filter = b > 0.01 ? "blur(" + (b * scale).toFixed(3) + "px)" : "none";
  }

  function renderAt(time) {
    var exiting = time >= exitAt;
    var q = exiting ? easeOut(clamp((time - exitAt) / exitDur)) : 0;
    if (group) place(group, groupBase, exiting ? -dir * groupTravel * q : 0, exiting ? groupPeak * q : 0);
    parts.forEach(function (p) {
      if (time < p.start || time >= duration) {
        p.el.style.visibility = "hidden";
        return;
      }
      p.el.style.visibility = "visible";
      if (exiting && group) {
        place(p.el, "", 0, 0); // settled: the wrapper carries the exit
      } else if (exiting) {
        place(p.el, "", -dir * groupTravel * q, p.peak * q);
      } else {
        var e = easeIn(clamp((time - p.start) / p.dur));
        place(p.el, "", dir * p.travel * (1 - e), p.peak * (1 - e));
      }
    });
  }
  window.addEventListener("hf-seek", function (ev) { renderAt(ev.detail.time); });
  window.__rushesRenderAt = renderAt;
  renderAt(0);
})();
