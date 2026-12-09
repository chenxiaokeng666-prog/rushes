// Rushes still runtime for thumbnail templates (Apache-2.0). Copied next to every thumbnail template when it renders.
//
// Reads window.RUSHES_VARS (vars.js): the scene Rushes computed (rushes.thumbs.layout): canvas size, the frame as
// placed (bg.png), the subject cut-out (subject.png, full canvas, or null), the callout card, the scrim panel and every
// word of the headline with its left x, line top y and size. The template supplies the elements (#bg, #panel,
// #callout, #text, #subject) and their look; this file only positions them, so every engine puts each word at the
// same spot. Two frames: t < 1 is the thumbnail; t >= 1 is the mask pass (everything hidden but the letters, each in
// its code colour rgb(255, 16 * (word + 1), 8 * (letter + 1)), no outline), read back by the scorecard.
(function () {
  "use strict";
  var V = window.RUSHES_VARS || {};
  var C = V.colors || {};
  var root = document.documentElement;
  ["text", "accent", "surface", "stroke"].forEach(function (k) {
    if (C[k]) root.style.setProperty("--" + k, C[k]);
  });
  function byId(id) { return document.getElementById(id); }
  function px(el, x, y, w, h) {
    el.style.position = "absolute";
    el.style.left = x + "px"; el.style.top = y + "px";
    if (w !== undefined) el.style.width = w + "px";
    if (h !== undefined) el.style.height = h + "px";
  }
  var W = Number(V.width) || 1280, H = Number(V.height) || 720;
  var bg = byId("bg"), panel = byId("panel"), callout = byId("callout"), text = byId("text"), subject = byId("subject");
  if (bg) { bg.setAttribute("src", V.background || "bg.png"); px(bg, 0, 0, W, H); }
  if (subject) {
    if (V.subject) { subject.setAttribute("src", V.subject); px(subject, 0, 0, W, H); }
    else subject.style.display = "none";
    subject.style.zIndex = V.depth === "behind" ? "5" : "3";
  }
  if (text) { px(text, 0, 0, W, H); text.style.zIndex = "4"; }
  if (panel) {
    var p = V.panel;
    if (!p) panel.style.display = "none";
    else {
      px(panel, 0, 0, W, H);
      var dir = { top: "to bottom", bottom: "to top", left: "to right", right: "to left" }[p.side] || "to right";
      var a = (Number(p.from) * 100).toFixed(2) + "%", b = (Number(p.to) * 100).toFixed(2) + "%";
      panel.style.background = "linear-gradient(" + dir + ", var(--surface) " + a + ", transparent " + b + ")";
    }
  }
  if (callout) {
    var c = V.callout;
    if (!c) callout.style.display = "none";
    else {
      px(callout, c.x, c.y, c.w, c.h);
      var img = callout.querySelector("img");
      if (img) { img.setAttribute("src", c.src); img.style.width = "100%"; img.style.height = "100%"; img.style.display = "block"; }
    }
  }
  var letters = [];
  if (text) {
    var wi = 0;
    (V.lines || []).forEach(function (line) {
      (line.words || []).forEach(function (w) {
        var span = document.createElement("span");
        span.className = "word" + (w.accent ? " accent" : "");
        px(span, w.x, line.y);
        span.style.fontSize = line.size + "px";
        span.style.setProperty("--stroke-w", (2 * (Number(V.stroke) || 0.05) * line.size).toFixed(2) + "px");
        Array.prototype.forEach.call(String(w.text), function (ch, li) {
          var l = document.createElement("span");
          l.textContent = ch;
          l.setAttribute("data-code", "rgb(255," + 16 * (Math.min(wi, 14) + 1) + "," + 8 * (Math.min(li, 30) + 1) + ")");
          span.appendChild(l);
          letters.push(l);
        });
        text.appendChild(span);
        wi += 1;
      });
    });
  }
  function renderAt(time) {
    var mask = time >= 1;
    [bg, panel, callout, subject].forEach(function (el) { if (el) el.style.visibility = mask ? "hidden" : "visible"; });
    root.classList.toggle("rushes-mask", mask);
    letters.forEach(function (l) { l.style.color = mask ? l.getAttribute("data-code") : ""; });
  }
  window.addEventListener("hf-seek", function (ev) { renderAt(ev.detail.time); });
  window.__rushesRenderAt = renderAt;
  renderAt(0);
})();
