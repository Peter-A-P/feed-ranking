/* The page's charts, drawn from data.json and nothing else. `lede site build` writes that file
 * from the result files the README's tables come from. SVG by the DOM API: no library, no inline
 * style, and colours only in style.css so that one palette follows the page into dark mode.
 * Nothing measured is computed here.
 */
"use strict";

(function () {
  var NS = "http://www.w3.org/2000/svg";

  function byId(id) { return document.getElementById(id); }
  function clear(node) { while (node.firstChild) { node.removeChild(node.firstChild); } return node; }
  function set(node, attrs, text) {
    for (var key in attrs || {}) { node.setAttribute(key, String(attrs[key])); }
    if (text !== undefined) { node.textContent = String(text); }
    return node;
  }
  function el(tag, attrs, text) { return set(document.createElement(tag), attrs, text); }
  function svg(tag, attrs, text) { return set(document.createElementNS(NS, tag), attrs, text); }
  function pct(v) { return Math.round(v * 100) + "%"; }
  function fixed(n) { return function (v) { return v.toFixed(n); }; }

  function scale(domain, range, log) {
    var t = log ? Math.log : Number;
    return function (v) {
      return range[0] + (t(v) - t(domain[0])) / (t(domain[1]) - t(domain[0])) * (range[1] - range[0]);
    };
  }
  /* A chart is drawn at the width it is given, so its words keep their size on a phone. Under 620
     pixels a row's name goes above its marks rather than beside them. */
  function room(target) { return Math.max(300, Math.min(880, byId(target).clientWidth || 880)); }
  function narrow(target) { return room(target) < 620; }
  function frame(target, height, title) {
    var root = svg("svg", { viewBox: "0 0 " + room(target) + " " + height, role: "group", "aria-label": title });
    clear(byId(target)).appendChild(root);
    return root;
  }
  function line(root, x1, y1, x2, y2, cls) { root.appendChild(svg("line", { x1: x1, y1: y1, x2: x2, y2: y2, "class": cls })); }
  function text(root, x, y, value, cls, anchor) {
    root.appendChild(svg("text", { x: x, y: y, "text-anchor": anchor || "start", "class": cls }, value));
  }
  function legend(target, items) {
    var node = clear(byId(target));
    items.forEach(function (item) {
      var entry = el("span", { "class": "legend-item" });
      entry.appendChild(el("span", { "class": "swatch " + item[0], "aria-hidden": "true" }));
      entry.appendChild(document.createTextNode(item[1]));
      node.appendChild(entry);
    });
  }
  /* Every mark a reader can ask about answers to the pointer, a tap and the keyboard. */
  function ask(mark, readout, sentence) {
    set(mark, { tabindex: "0", role: "img", "aria-label": sentence });
    ["mouseenter", "focus", "click"].forEach(function (event) {
      mark.addEventListener(event, function () { byId(readout).textContent = sentence; });
    });
  }
  function hint(readout) { byId(readout).textContent = "Point at, tap or tab to a mark for its value."; }
  function range(format, lo, hi) { return " (95% interval " + format(lo) + " to " + format(hi) + ")"; }

  /* The loop -------------------------------------------------------------------- */

  function squares(target, share, cls, label) {
    var root = svg("svg", { viewBox: "0 0 218 218", role: "img", "aria-label": label });
    var on = Math.round(share * 100);
    for (var i = 0; i < 100; i++) {
      root.appendChild(svg("rect", {
        x: (i % 10) * 22, y: Math.floor(i / 10) * 22, width: 20, height: 20, rx: 3,
        "class": "cell" + (i < on ? " " + cls : "")
      }));
    }
    clear(byId(target)).appendChild(root);
  }

  /* One measure over the rounds for the baseline and the chosen feed, with their bands. */
  function rounds(target, feeds, measure, top, ticks, format, round, title) {
    var small = narrow(target), left = 42, right = room(target) - (small ? 12 : 200), height = 230, bottom = height - 30;
    var x = scale([0, 30], [left, right]), y = scale([0, top], [bottom, 14]);
    var root = frame(target, height, title);
    ticks.forEach(function (v) {
      line(root, left, y(v), right, y(v), "gridline");
      text(root, left - 8, y(v) + 4, format(v), "tick", "end");
    });
    [0, 5, 10, 15, 20, 25, 30].forEach(function (r) { text(root, x(r), height - 10, r === 0 ? "start" : r, "tick", "middle"); });
    line(root, x(round), 14, x(round), bottom, "cursor");
    var ends = feeds.map(function (f) { return y(f.series[measure][30][0]); });
    if (ends.length === 2 && Math.abs(ends[0] - ends[1]) < 16) {
      var mid = (ends[0] + ends[1]) / 2, sign = ends[0] <= ends[1] ? -1 : 1;
      ends = [mid + sign * 8, mid - sign * 8];
    }
    feeds.forEach(function (f, k) {
      var s = f.series[measure];
      var upper = s.map(function (p, r) { return x(r) + "," + y(Math.min(p[2], top)); });
      var lower = s.map(function (p, r) { return x(r) + "," + y(p[1]); }).reverse();
      root.appendChild(svg("polygon", { points: upper.concat(lower).join(" "), "class": "band " + f.cls }));
      root.appendChild(svg("polyline", { points: s.map(function (p, r) { return x(r) + "," + y(p[0]); }).join(" "), "class": "series " + f.cls }));
      root.appendChild(svg("circle", { cx: x(round), cy: y(s[round][0]), r: 5, "class": "dot " + f.cls }));
      if (!small) { text(root, right + 10, Math.min(ends[k], bottom - 2) + 4, f.label, "direct"); }
    });
    /* Clicking a round moves the slider; the slider itself is the keyboard's way in. */
    for (var r = 0; r <= 30; r++) {
      var hit = svg("rect", { x: x(r - 0.5), y: 14, width: x(1) - x(0), height: bottom - 14, "class": "reach" });
      hit.addEventListener("click", pick.bind(null, r));
      root.appendChild(hit);
    }
  }
  function pick(round) {
    byId("round").value = round;
    byId("round").dispatchEvent(new Event("input"));
  }

  function loop(sim) {
    var names = {};
    sim.fixes.forEach(function (f) {
      names[f[0]] = f[1];
      if (f[0] !== "naive") { byId("fix").appendChild(el("option", { value: f[0] }, f[1])); }
    });
    byId("fix").value = "frozen";

    function draw() {
      var fix = byId("fix").value, round = Number(byId("round").value);
      var where = "|" + byId("eta").value + "|" + byId("alpha").value;
      var feeds = [
        { label: names.naive, cls: "base", series: sim.feeds["naive" + where] },
        { label: names[fix], cls: "s0", series: sim.feeds[fix + where] }
      ];
      var share = feeds.map(function (f) { return f.series.coverage[round]; });
      byId("round-out").textContent = round;
      byId("grid-naive-title").textContent = names.naive;
      byId("grid-fix-title").textContent = names[fix];
      squares("grid-naive", share[0][0], "on-naive", names.naive + ": " + pct(share[0][0]) + " of the day's stories");
      squares("grid-fix", share[1][0], "on-fix", names[fix] + ": " + pct(share[1][0]) + " of the day's stories");
      byId("grid-naive-value").textContent = pct(share[0][0]) + " of the day's stories";
      byId("grid-fix-value").textContent = pct(share[1][0]) + " of the day's stories";
      rounds("coverage-chart", feeds, "coverage", 1, [0, 0.25, 0.5, 0.75, 1], pct, round, "Share of the day's stories in the model's own picks, by round");
      rounds("entropy-chart", feeds, "entropy", 2, [0, 0.5, 1, 1.5, 2], fixed(1), round, "Topic entropy of each reader's list, by round");
      byId("loop-readout").textContent = "Round " + round + ". " + feeds.map(function (f) {
        var c = f.series.coverage[round];
        return f.label + ": " + pct(c[0]) + " of stories" + range(pct, c[1], c[2]) + ", topic variety " + f.series.entropy[round][0].toFixed(2);
      }).join(". ") + ".";
      legend("loop-legend", [["dashed sw-base", names.naive], ["sw-s0", names[fix]]]);
    }
    ["fix", "eta", "alpha", "round"].forEach(function (id) { byId(id).addEventListener("input", draw); });

    /* Play walks the slider from the start; touching the slider, or the button again, stops it. */
    var playing = null;
    function stop() {
      clearInterval(playing);
      playing = null;
      byId("play").textContent = "Play from the start";
    }
    byId("play").addEventListener("click", function () {
      if (playing) { stop(); return; }
      byId("play").textContent = "Pause";
      byId("round").value = 0;
      draw();
      playing = setInterval(function () {
        byId("round").value = Number(byId("round").value) + 1;
        draw();
        if (byId("round").value === "30") { stop(); }
      }, 220);
    });
    byId("round").addEventListener("input", function () { if (playing) { stop(); } });
    return draw;
  }

  /* What each remedy leaves of the day's news after the last round, for the middle kind of reader. */
  function fixes(sim) {
    var rows = sim.fixes.map(function (f) {
      var c = sim.feeds[f[0] + "|1|0.05"].coverage[30];
      return { label: f[1], p: c[0], lo: c[1], hi: c[2], cls: f[0] === "frozen" ? "own-model" : "base",
        sentence: f[1] + ": " + pct(c[0]) + " of the day's stories" + range(pct, c[1], c[2]) };
    });
    bars("fixes-chart", "fixes-readout", rows, 1, [0, 0.25, 0.5, 0.75, 1], pct, pct, "Share of the day's stories each feed still picks after thirty rounds");
  }

  /* The guess: five systems with the score the usual test gave them; choosing one shows them all
     in the fair test. */
  var SYSTEMS = {
    popularity: ["Play the hits", "Show everyone the videos that get the most clicks."],
    mf: ["People like you", "Show what people with similar clicks enjoyed."],
    twotower: ["Matchmaker", "Put people and videos on one map and pick the nearest."],
    twotower_ipw: ["Matchmaker, adjusted", "The same, discounting videos the app pushed hard."],
    gbdt: ["Detail hunter", "Learn from many small facts about the person and the video."]
  };
  var PLACES = ["best", "second", "third", "fourth", "last"];

  function meter(value, cls) {
    var root = svg("svg", { viewBox: "0 0 100 8", preserveAspectRatio: "none", "aria-hidden": "true", "class": "meter" });
    root.appendChild(svg("rect", { x: 0, y: 0, width: 100, height: 8, "class": "meter-back" }));
    root.appendChild(svg("rect", { x: 0, y: 0, width: 100 * value / 0.8, height: 8, "class": "bar " + cls }));
    return root;
  }
  function score(name, value, cls) {
    var row = el("span", { "class": "guess-score" });
    row.appendChild(el("span", {}, name));
    row.appendChild(meter(value.p, cls));
    row.appendChild(el("span", { "class": "guess-number" }, value.p.toFixed(2)));
    return row;
  }
  function guess(rows) {
    var box = byId("guess");
    rows.slice().sort(function (a, b) { return b.estimates.naive.p - a.estimates.naive.p; }).forEach(function (r) {
      var button = el("button", { type: "button", "class": "guess-card", "aria-pressed": "false" });
      button.appendChild(el("strong", {}, SYSTEMS[r.key][0]));
      button.appendChild(el("span", { "class": "guess-what" }, SYSTEMS[r.key][1]));
      button.appendChild(score("Test on old clicks", r.estimates.naive, "base"));
      var truth = score("Fair test", r.truth, "own-model");
      truth.hidden = true;
      button.appendChild(truth);
      button.addEventListener("click", function () { choose(r, button); });
      box.appendChild(button);
    });
    function choose(r, button) {
      box.querySelectorAll(".guess-card").forEach(function (b) { b.setAttribute("aria-pressed", String(b === button)); });
      box.querySelectorAll(".guess-score").forEach(function (s) { s.hidden = false; });
      var place = rows.indexOf(r), t = r.truth;
      byId("guess-answer").textContent = (place === 0
        ? "Good call, and the test on old clicks would have talked you out of it. \"" + SYSTEMS[r.key][0] + "\" is the best of the five"
        : "\"" + SYSTEMS[r.key][0] + "\" turns out to be " + PLACES[place] + " of the five") +
        ". In the fair test it scores " + t.p.toFixed(3) + range(fixed(3), t.lo, t.hi) +
        (place === 0 ? "." : ", behind \"" + SYSTEMS[rows[0].key][0] + "\" at " + rows[0].truth.p.toFixed(3) + range(fixed(3), rows[0].truth.lo, rows[0].truth.hi) + ".");
    }
  }

  /* Rows of dots with whiskers --------------------------------------------------- */

  var LOOK = { "0.5": "Reads far down", "1": "Reads the top half", "1.5": "Reads the first few" };
  var TASTE = { "0": "tastes never change", "0.05": "tastes drift slowly", "0.2": "tastes drift quickly" };

  function dots(target, readout, rows, axis, title) {
    var small = narrow(target), left = small ? 14 : 280, right = room(target) - (small ? 18 : 30), rowH = small ? 48 : 34, top = 14, bottom = top + rows.length * rowH;
    var x = scale(axis.domain, [left, right]);
    var root = frame(target, bottom + 44, title);
    axis.ticks.forEach(function (v) {
      line(root, x(v), top, x(v), bottom, "gridline");
      text(root, x(v), bottom + 16, axis.format(v), "tick", "middle");
    });
    text(root, (left + right) / 2, bottom + 36, axis.label, "row-note", "middle");
    rows.forEach(function (row, i) {
      var y = top + i * rowH + (small ? 34 : rowH / 2);
      if (small) { text(root, 2, y - 15, row.label, "row-label halo"); } else { text(root, left - 14, y + 4, row.label, "row-label", "end"); }
      if (row.marks.length === 2) { line(root, x(row.marks[0].p), y, x(row.marks[1].p), y, "link"); }
      row.marks.forEach(function (m) {
        line(root, x(m.lo), y, x(m.hi), y, "whisker");
        var shape = m.diamond
          ? svg("path", { d: "M" + x(m.p) + " " + (y - 8) + "l8 8l-8 8l-8 -8z", "class": "dot " + m.cls })
          : svg("circle", { cx: x(m.p), cy: y, r: 6, "class": "dot " + m.cls });
        ask(shape, readout, row.label + ", " + m.name + ": " + axis.format(m.p, true) + range(function (v) { return axis.format(v, true); }, m.lo, m.hi));
        root.appendChild(shape);
      });
    });
    hint(readout);
  }

  function nine(sim) {
    var rows = sim.variants.map(function (v) {
      function mark(feed, name, cls, diamond) {
        var p = sim.feeds[feed + "|" + v[0] + "|" + v[1]].coverage[30];
        return { p: p[0], lo: p[1], hi: p[2], name: name, cls: cls, diamond: diamond };
      }
      return { label: LOOK[v[0]] + ", " + TASTE[v[1]], marks: [mark("naive", "learns from its clicks", "base"), mark("frozen", "never learns again", "s0", true)] };
    });
    dots("nine-chart", "nine-readout", rows, { domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], format: pct, label: "Share of the day's stories still picked after thirty rounds" },
      "Share of stories picked after thirty rounds, for nine kinds of reader");
    legend("nine-legend", [["solid sw-base", "Learns from its clicks (circle)"], ["solid sw-s0", "Never learns again (diamond)"]]);
  }

  function sealed(data) {
    data.estimators.forEach(function (e) { byId("estimator").appendChild(el("option", { value: e[0] }, e[1])); });
    function draw() {
      var key = byId("estimator").value;
      var name = data.estimators.filter(function (e) { return e[0] === key; })[0][1];
      var rows = data.rows.map(function (r) {
        var e = r.estimates[key];
        return { label: r.label, marks: [
          { p: r.truth.p, lo: r.truth.lo, hi: r.truth.hi, name: "truth", cls: "s0" },
          { p: e.p, lo: e.lo, hi: e.hi, name: "estimate, " + name.toLowerCase(), cls: "s2", diamond: true }
        ] };
      });
      dots("sealed-chart", "sealed-readout", rows, { domain: [0, 0.8], ticks: [0, 0.2, 0.4, 0.6, 0.8], format: function (v, long) { return v.toFixed(long ? 3 : 1); }, label: "Click rate of the model's first ten, weighted towards the top" },
        "True and estimated value of five models");
      legend("sealed-legend", [["solid sw-s0", "Truth, from random views (circle)"], ["solid sw-s2", "Offline estimate (diamond)"]]);
    }
    byId("estimator").addEventListener("input", draw);
    return draw;
  }

  /* Bars -------------------------------------------------------------------------- */

  function bars(target, readout, rows, max, ticks, tick, value, title) {
    var small = narrow(target), left = small ? 10 : 260, right = room(target) - (small ? 52 : 80), rowH = small ? 46 : 30, top = 10, y = top;
    var height = top + rows.length * rowH + rows.filter(function (r) { return r.gap; }).length * 12 + 28;
    var x = scale([0, max], [left, right]);
    var root = frame(target, height, title);
    ticks.forEach(function (v) {
      line(root, x(v), top, x(v), height - 24, "gridline");
      text(root, x(v), height - 8, tick(v), "tick", "middle");
    });
    rows.forEach(function (r) {
      if (r.gap) { y += 12; }
      if (small) { y += 16; }
      text(root, small ? left : left - 14, small ? y : y + 18, r.label, "row-label halo" + (r.faint ? " faint" : ""), small ? "start" : "end");
      var w = x(r.p) - left;
      var bar = svg("path", { d: "M" + left + " " + (y + 5) + "h" + (w - 4) + "q4 0 4 4v10q0 4 -4 4h" + (4 - w) + "z", "class": "bar " + r.cls });
      ask(bar, readout, r.sentence);
      root.appendChild(bar);
      if (r.hi > r.lo) { line(root, x(r.lo), y + 14, x(r.hi), y + 14, "whisker"); }
      text(root, x(Math.max(r.p, r.hi)) + 8, y + 18, value(r.p), "bar-value");
      y += small ? rowH - 16 : rowH;
    });
    hint(readout);
  }

  function ranking(rows) {
    var three = fixed(3);
    var made = rows.map(function (r) {
      var own = r.key === "twotower" || r.key === "reranker";
      var label = { popularity: "Most clicked stories", recency: "Most clicked lately", category: "Reader's favourite topics",
        nrms: "NRMS, a model from 2019", twotower: "This feed, first step only", reranker: "This feed, both steps" }[r.key];
      return { label: label,
        p: r.p, lo: r.lo, hi: r.hi, cls: own ? "own-model" : r.key === "nrms" ? "anchor" : "base", faint: !own,
        sentence: label + ": " + r.p.toFixed(4) + range(fixed(4), r.lo, r.hi) };
    }).sort(function (a, b) { return a.p - b.p; });
    bars("ranking-chart", "ranking-readout", made, 0.45, [0, 0.1, 0.2, 0.3, 0.4], fixed(1), three, "Ranking score of six models");
    legend("ranking-legend", [["solid sw-base", "Simple baselines"], ["solid sw-s0", "This project"], ["solid sw-anchor", "Published model"]]);
  }

  function engines(rows) {
    var made = rows.map(function (r, i) {
      var s = r.seconds, millions = Math.round(r.rows / 1e6).toLocaleString("en-CA");
      return { label: r.engine + ", " + millions + " million rows", gap: i > 0 && i % 2 === 0, p: s.p, lo: s.lo, hi: s.hi,
        cls: r.engine === "DuckDB" ? "own-model" : "base",
        sentence: r.engine + ", " + millions + " million rows: " + s.p.toFixed(1) + " seconds" + (r.runs > 1 ? " (" + s.lo.toFixed(1) + " to " + s.hi.toFixed(1) + " over " + r.runs + " runs)" : ", one run") + ", peak memory " + r.gb.toFixed(1) + " GB" };
    });
    bars("engines-chart", "engines-readout", made, 300, [0, 100, 200, 300], fixed(0), function (v) { return v.toFixed(0) + " s"; }, "Seconds to prepare the data");
    legend("engines-legend", [["solid sw-s0", "DuckDB"], ["solid sw-base", "Spark on one machine"]]);
  }

  /* Curves ------------------------------------------------------------------------ */

  function curve(target, readout, series, xAxis, yAxis, title) {
    var left = 46, right = room(target) - (narrow(target) ? 12 : 30), height = 330, bottom = height - 50, top = 16;
    var x = scale(xAxis.domain, [left, right], xAxis.log), y = scale(yAxis.domain, [bottom, top]);
    var root = frame(target, height, title);
    yAxis.ticks.forEach(function (v) {
      line(root, left, y(v), right, y(v), "gridline");
      text(root, left - 8, y(v) + 4, yAxis.format(v), "tick", "end");
    });
    xAxis.ticks.forEach(function (v) { text(root, x(v), bottom + 18, xAxis.format(v), "tick", "middle"); });
    text(root, (left + right) / 2, height - 8, xAxis.label, "row-note", "middle");
    series.forEach(function (s) {
      root.appendChild(svg("polyline", { points: s.points.map(function (p) { return x(p.x) + "," + y(p.y); }).join(" "), "class": "series " + s.cls }));
      s.points.forEach(function (p) {
        line(root, x(p.x), y(p.lo), x(p.x), y(p.hi), "whisker");
        var dot = svg("circle", { cx: x(p.x), cy: y(p.y), r: 5, "class": "dot " + s.cls });
        ask(dot, readout, p.sentence);
        root.appendChild(dot);
        if (p.note) { text(root, x(p.x) + (p.end ? -10 : 10), y(p.y) + (p.end ? 4 : -8), p.note, "direct", p.end ? "end" : "start"); }
      });
    });
    hint(readout);
  }

  function variety(rows) {
    var points = rows.map(function (r, i) {
      return { x: r.diversity.p, y: r.ndcg.p, lo: r.ndcg.lo, hi: r.ndcg.hi, end: i === 10,
        note: { 0: "Best guess only", 5: "Halfway", 10: "Variety only" }[i],
        sentence: "Dial at " + r.weight.toFixed(1) + ": score " + r.ndcg.p.toFixed(4) + range(fixed(4), r.ndcg.lo, r.ndcg.hi) + ", " + r.categories.p.toFixed(2) + " topics in a list of ten" };
    });
    curve("variety-chart", "variety-readout", [{ cls: "s0", points: points }],
      { domain: [0.908, 0.976], ticks: [0.91, 0.93, 0.95, 0.97], format: fixed(2), label: "How different the ten stories are from each other" },
      { domain: [0.32, 0.42], ticks: [0.32, 0.34, 0.36, 0.38, 0.4, 0.42], format: fixed(2) }, "Score against variety, eleven settings");
  }

  function index(rows) {
    var cls = { "scratch": "s0", "faiss-hnsw-1": "base", "faiss-ivfpq": "s2" };
    var names = { "scratch": "HNSW written from scratch", "faiss-hnsw-1": "FAISS HNSW", "faiss-ivfpq": "FAISS IVF-PQ, compressed" };
    var series = rows.map(function (r) {
      return { cls: cls[r.key], points: r.points.map(function (p) {
        return { x: p.ms, y: p.recall, lo: p.lo, hi: p.hi, sentence: names[r.key] + ": finds " + (100 * p.recall).toFixed(1) + "% of the true ten" + range(function (v) { return (100 * v).toFixed(1) + "%"; }, p.lo, p.hi) + " in " + p.ms.toFixed(2) + " ms" };
      }) };
    });
    var all = [].concat.apply([], series.map(function (s) { return s.points.map(function (p) { return p.x; }); }));
    curve("index-chart", "index-readout", series,
      { domain: [Math.min.apply(null, all) * 0.85, Math.max.apply(null, all) * 1.15], log: true, ticks: [0.05, 0.1, 0.2, 0.5, 1, 2].filter(function (t) { return t < Math.max.apply(null, all) * 1.15; }), format: String, label: "Milliseconds for a typical search, log scale" },
      { domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], format: pct }, "Search quality against time for three indexes");
    legend("index-legend", [["sw-s0", names.scratch], ["dashed sw-base", names["faiss-hnsw-1"]], ["sw-s2", names["faiss-ivfpq"]]]);
  }

  fetch("data.json", { cache: "no-cache" })
    .then(function (response) {
      if (!response.ok) { throw new Error("data.json: HTTP " + response.status); }
      return response.json();
    })
    .then(function (data) {
      var charts = [
        loop(data.simulator), fixes.bind(null, data.simulator), nine.bind(null, data.simulator), sealed(data.sealed), ranking.bind(null, data.ranking),
        variety.bind(null, data.variety), index.bind(null, data.index), engines.bind(null, data.engines)
      ];
      function drawAll() { charts.forEach(function (draw) { draw(); }); }
      var width = window.innerWidth, waiting;
      window.addEventListener("resize", function () {
        if (window.innerWidth === width) { return; }
        width = window.innerWidth;
        clearTimeout(waiting);
        waiting = setTimeout(drawAll, 150);
      });
      /* A chart in a closed box has no width to draw to, so it is drawn again when the box opens. */
      document.querySelectorAll("details").forEach(function (box) { box.addEventListener("toggle", function () { if (box.open) { drawAll(); } }); });
      guess(data.sealed.rows);
      drawAll();
    })
    .catch(function (error) {
      var box = byId("failure");
      box.textContent = "The charts could not load (" + error.message + "). The main results are also in the repository's README.";
      box.hidden = false;
    });
})();
