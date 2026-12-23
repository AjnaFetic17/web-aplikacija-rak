// Komponente dizajn sistema „Ajna Fetić“, prenesene iz project/components/bundle.js (ista logika i klase).
// Izmjene praviti u dizajn sistemu, pa ovaj fajl ponovo prenijeti.
/* eslint-disable */
import React from "react";

  var h = React.createElement;
  function cx() { return Array.prototype.filter.call(arguments, Boolean).join(" "); }
  function fmt(v, d) { return v == null ? "" : Number(v).toFixed(d == null ? 2 : d).replace(".", ","); }
  var LEVELS = {
    low: { label: "Niska sumnja", icon: "circle" },
    mid: { label: "Neodređeno", icon: "diamond" },
    high: { label: "Visoka sumnja", icon: "triangle" }
  };
  var DOMAINS = { dojka: "Dojka · mamografija", pluca: "Pluća · CT" };

  function Button(p) {
    var variant = p.variant || "primary";
    return h("button", {
      type: p.type || "button",
      className: cx("af-btn", "af-btn--" + variant, p.size === "sm" && "af-btn--sm", p.domain === "dojka" && "af-btn--pink", p.className),
      onClick: p.onClick, disabled: p.disabled, "aria-label": p.ariaLabel
    }, p.children);
  }

  function SegmentedControl(p) {
    var opts = p.options || [];
    return h("div", { className: "af-seg", role: "radiogroup", "aria-label": p.label },
      opts.map(function (o) {
        var on = o.value === p.value;
        return h("button", {
          key: o.value, type: "button", role: "radio", "aria-checked": on,
          className: cx("af-seg__opt", on && "af-seg__opt--on", o.disabled && "af-seg__opt--off"),
          disabled: o.disabled || undefined, title: o.title,
          onClick: function () { if (p.onChange && !o.disabled) p.onChange(o.value); }
        }, o.label);
      }));
  }

  function UploadZone(p) {
    var ref = React.useRef(null);
    var st = React.useState(false), over = st[0], setOver = st[1];
    function take(files) { if (p.onFiles && files && files.length) p.onFiles(Array.prototype.slice.call(files)); }
    return h("div", {
      className: cx("af-upload", over && "af-upload--over", p.disabled && "af-upload--disabled"),
      tabIndex: p.disabled ? -1 : 0, role: "button", "aria-disabled": p.disabled || undefined,
      onClick: function () { if (!p.disabled && ref.current) ref.current.click(); },
      onKeyDown: function (e) { if ((e.key === "Enter" || e.key === " ") && ref.current) { e.preventDefault(); ref.current.click(); } },
      onDragOver: function (e) { e.preventDefault(); setOver(true); },
      onDragLeave: function () { setOver(false); },
      onDrop: function (e) { e.preventDefault(); setOver(false); take(e.dataTransfer.files); }
    },
      h("svg", { className: "af-upload__icon", viewBox: "0 0 24 24", "aria-hidden": true },
        h("path", { d: "M12 16V4m0 0-5 5m5-5 5 5M4 20h16", fill: "none", stroke: "currentColor", strokeWidth: 1.8, strokeLinecap: "round", strokeLinejoin: "round" })),
      h("div", { className: "af-upload__title" }, p.title || "Učitajte snimak"),
      h("div", { className: "af-upload__hint" }, p.hint || "Prevucite fajl ovdje ili kliknite · DICOM, PNG"),
      h("input", { ref: ref, type: "file", accept: p.accept, multiple: p.multiple, hidden: true, onChange: function (e) { take(e.target.files); } }));
  }

  function LevelIcon(p) {
    var s = p.shape;
    return h("svg", { className: "af-badge__icon", viewBox: "0 0 12 12", "aria-hidden": true },
      s === "circle" ? h("circle", { cx: 6, cy: 6, r: 4.5 }) :
      s === "diamond" ? h("path", { d: "M6 1 11 6 6 11 1 6Z" }) :
      h("path", { d: "M6 1.2 11 10.5H1Z" }));
  }

  function StatusBadge(p) {
    var key = LEVELS[p.level] ? p.level : "mid";
    var lv = LEVELS[key];
    return h("span", { className: cx("af-badge", "af-badge--" + key) },
      h(LevelIcon, { shape: lv.icon }), p.children || lv.label);
  }

  function ProbabilityMeter(p) {
    var v = Math.max(0, Math.min(1, p.value || 0));
    var ci = p.ci, th = p.thresholds || [];
    function pc(x) { return (Math.max(0, Math.min(1, x)) * 100) + "%"; }
    var label = p.label || "Vjerovatnoća maligniteta";
    return h("div", { className: "af-meter" },
      h("div", { className: "af-meter__head" },
        h("span", { className: "af-meter__label" }, label),
        h("span", { className: "af-meter__value" }, fmt(v),
          ci ? h("span", { className: "af-meter__ci" }, " [" + fmt(ci[0]) + "; " + fmt(ci[1]) + "]") : null)),
      h("div", { className: "af-meter__track", role: "meter", "aria-valuemin": 0, "aria-valuemax": 1, "aria-valuenow": v, "aria-label": label },
        th.map(function (t, i) { return h("span", { key: i, className: "af-meter__tick", style: { left: pc(t) } }); }),
        ci ? h("span", { className: "af-meter__whisker", style: { left: pc(ci[0]), width: "calc(" + pc(ci[1]) + " - " + pc(ci[0]) + ")" } }) : null,
        h("span", { className: cx("af-meter__dot", p.domain === "dojka" && "af-meter__dot--pink"), style: { left: pc(v) } })),
      h("div", { className: "af-meter__scale" }, h("span", null, "0"),
        th.length ? h("span", null, (th.length === 1 ? "prag sa validacije: " : "pragovi sa validacije: ") + th.map(function (t) { return fmt(t); }).join(" · ")) : h("span", null),
        h("span", null, "1")));
  }

  function Corners() {
    return h("span", { className: "af-viewer__corners", "aria-hidden": true },
      h("i", { className: "tl" }), h("i", { className: "tr" }), h("i", { className: "bl" }), h("i", { className: "br" }));
  }

  function LesionViewer(p) {
    var st = React.useState(p.showOverlay !== false), show = st[0], setShow = st[1];
    var w = p.width || 512, hh = p.height || 512, contours = p.contours || [], markers = p.markers || [];
    var n = contours.length + markers.length;
    return h("figure", { className: cx("af-viewer", "af-viewer--" + (p.domain || "pluca"), p.className) },
      h("div", { className: "af-viewer__frame", style: { aspectRatio: w + " / " + hh } },
        p.src ? h("img", { src: p.src, alt: p.alt || "Medicinski snimak", className: "af-viewer__img" }) : null,
        show ? h("svg", { className: "af-viewer__overlay", viewBox: "0 0 " + w + " " + hh, "aria-hidden": true },
          contours.map(function (c, i) {
            var pts = Array.isArray(c) ? c : c.points, kind = Array.isArray(c) ? "masa" : (c.type || "masa");
            return h("polygon", { key: "c" + i, className: "af-viewer__c--" + kind, points: pts.map(function (q) { return q[0] + "," + q[1]; }).join(" ") });
          }),
          markers.map(function (m, i) {
            var r = m.r || 14;
            return h("g", { key: "m" + i, className: cx("af-viewer__mark", m.active && "af-viewer__mark--on") },
              h("circle", { cx: m.x, cy: m.y, r: r }),
              m.label ? h("text", { x: m.x + r + 4, y: m.y - r + 2 }, m.label) : null);
          })) : null,
        p.tag ? h("span", { className: "af-viewer__tag" }, p.tag) : null,
        h(Corners)),
      h("figcaption", { className: "af-viewer__bar" },
        h("span", { className: "af-viewer__meta" }, p.caption || (n + (n === 1 ? " ocrtana lezija" : " ocrtane lezije"))),
        h("button", { type: "button", className: "af-btn af-btn--ghost af-btn--sm", onClick: function () { setShow(!show); }, "aria-pressed": show },
          show ? "Sakrij konturu" : "Prikaži konturu")));
  }

  function ResultCard(p) {
    var meta = p.meta || [];
    return h("article", { className: cx("af-card", "af-result", "af-result--" + (p.domain || "pluca")) },
      h("header", { className: "af-result__head" },
        h("div", null,
          h("div", { className: "af-result__domain" }, DOMAINS[p.domain] || DOMAINS.pluca),
          h("h3", { className: "af-result__title" }, p.title || "Nalaz")),
        h(StatusBadge, { level: p.level })),
      p.imageSrc || p.contours || p.markers ? h(LesionViewer, { src: p.imageSrc, contours: p.contours, markers: p.markers, width: p.imageWidth, height: p.imageHeight, domain: p.domain, alt: p.imageAlt }) : null,
      p.probability != null ? h(ProbabilityMeter, { value: p.probability, ci: p.ci, thresholds: p.thresholds, domain: p.domain }) : null,
      meta.length ? h("dl", { className: "af-result__meta" }, meta.map(function (m, i) {
        return h("div", { key: i }, h("dt", null, m.label), h("dd", null, m.value));
      })) : null,
      h("p", { className: "af-result__note" }, p.note || "Istraživački alat — rezultat nije klinička dijagnoza i ne zamjenjuje radiologa."));
  }

  function Slide(p) {
    var outer = React.useRef(null);
    var st = React.useState(0.3), scale = st[0], setScale = st[1];
    React.useEffect(function () {
      var el = outer.current; if (!el) return undefined;
      function fit() { if (el.clientWidth) setScale(el.clientWidth / 1920); }
      fit();
      if (window.ResizeObserver) { var ro = new ResizeObserver(fit); ro.observe(el); return function () { ro.disconnect(); }; }
      return undefined;
    }, []);
    var v = p.variant || "content";
    var body = p.body;
    return h("div", { ref: outer, className: "af-slide-outer" },
      h("section", { className: cx("af-slide", "af-slide--" + v, "af-slide--" + (p.domain || "pluca")), style: { transform: "scale(" + scale + ")" } },
        h("div", { className: "af-slide__band" }),
        p.kicker ? h("div", { className: "af-slide__kicker" }, p.kicker) : null,
        v === "number" ? h("div", { className: "af-slide__hero" }, p.hero) : null,
        h(v === "title" ? "h1" : "h2", { className: "af-slide__title" }, p.title),
        Array.isArray(body) ? h("ul", { className: "af-slide__list" }, body.map(function (b, i) { return h("li", { key: i }, b); }))
          : body ? h("div", { className: "af-slide__body" }, body) : null,
        p.caption ? h("div", { className: "af-slide__caption" }, p.caption) : null,
        p.page != null ? h("div", { className: "af-slide__page" }, p.page) : null));
  }

  function Kicker(p) {
    return h("div", { className: cx("af-kicker", p.domain && "af-kicker--" + p.domain, p.className) }, "// ", p.children);
  }

  function StatusDot(p) {
    var lab = { ok: "spreman", loading: "učitava modele", offline: "nedostupan" }[p.state] || "";
    return h("span", { className: cx("af-apistat", "af-apistat--" + (p.state || "ok")) },
      h("span", { className: "af-apistat__dot", "aria-hidden": true }),
      "API · " + (p.device || "CPU") + " · " + lab);
  }

  function AppHeader(p) {
    var tabs = [{ value: "dojka", label: "Dojka · mamografija" }, { value: "pluca", label: "Pluća · CT" }];
    return h("header", { className: "af-header" },
      h("div", { className: "af-header__brand" },
        h("span", { className: "af-header__name" }, p.name || "Ajna Fetić"),
        h("span", { className: "af-header__sub" }, p.sub || "unet · dojka_i_pluca(2026)")),
      h("nav", { className: "af-header__nav", role: "tablist", "aria-label": "Vrsta snimka" },
        tabs.map(function (t) {
          var on = t.value === p.domain;
          return h("button", { key: t.value, type: "button", role: "tab", "aria-selected": on,
            className: cx("af-header__tab", "af-header__tab--" + t.value, on && "af-header__tab--on"),
            onClick: function () { if (p.onDomain) p.onDomain(t.value); } }, t.label);
        })),
      h("div", { className: "af-header__end" }, h(StatusDot, { state: p.apiState, device: p.device })));
  }

  var NOTICE_ICON = {
    info: "M12 8v.01M11 11h1v6h1M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18Z",
    warn: "M12 4 21.5 20h-19ZM12 10v4.5M12 17.2v.01",
    pending: "M7 3h10M7 21h10M8 3c0 5 8 5 8 9s-8 4-8 9M16 3c0 5-8 5-8 9s8 4 8 9"
  };
  function Notice(p) {
    var kind = NOTICE_ICON[p.kind] ? p.kind : "info";
    return h("div", { className: cx("af-notice", "af-notice--" + kind), role: kind === "warn" ? "alert" : "note" },
      h("svg", { className: "af-notice__icon", viewBox: "0 0 24 24", "aria-hidden": true },
        h("path", { d: NOTICE_ICON[kind], fill: "none", stroke: "currentColor", strokeWidth: 1.8, strokeLinecap: "round", strokeLinejoin: "round" })),
      h("div", null,
        p.title ? h("div", { className: "af-notice__title" }, p.title) : null,
        p.children ? h("div", { className: "af-notice__body" }, p.children) : null));
  }

  function Stat(p) {
    return h("div", { className: cx("af-stat", p.domain && "af-stat--" + p.domain) },
      h("div", { className: "af-stat__label" }, p.label),
      h("div", { className: "af-stat__value" }, p.value),
      p.sub ? h("div", { className: "af-stat__sub" }, p.sub) : null);
  }

  function mmss(s) { s = Math.max(0, Math.round(s || 0)); var m = Math.floor(s / 60), r = s % 60; return m + ":" + (r < 10 ? "0" : "") + r; }

  function AnalysisProgress(p) {
    var steps = p.steps || [], cur = p.current || 0;
    var frac = p.estimate ? Math.min(0.96, (p.elapsed || 0) / p.estimate) : 0;
    return h("section", { className: cx("af-card", "af-progress", "af-progress--" + (p.domain || "pluca")), "aria-live": "polite" },
      h("div", { className: "af-progress__head" },
        h("div", null,
          h(Kicker, { domain: p.domain }, p.kicker || "analiza u toku"),
          h("h3", { className: "af-progress__title" }, p.title || "Analiza snimka")),
        h("div", { className: "af-progress__time" }, mmss(p.elapsed),
          p.estimate ? h("span", null, " / ~" + mmss(p.estimate)) : null)),
      // bez procjene trajanja (npr. Apple GPU, gdje trajanje nije izmjereno): traka koja se krece, bez procenta
      p.estimate
        ? h("div", { className: "af-progress__track", role: "progressbar", "aria-valuemin": 0, "aria-valuemax": 100, "aria-valuenow": Math.round(frac * 100) },
            h("span", { style: { width: (frac * 100) + "%" } }))
        : h("div", { className: "af-progress__track af-progress__track--neodr", role: "progressbar", "aria-label": "analiza u toku" },
            h("span", null)),
      h("ol", { className: "af-progress__steps" }, steps.map(function (s, i) {
        var state = i < cur ? "done" : i === cur ? "now" : "todo";
        return h("li", { key: i, className: "af-progress__step af-progress__step--" + state },
          h("span", { className: "af-progress__mark", "aria-hidden": true }, state === "done" ? "\u2713" : ""),
          h("span", null, h("span", { className: "af-progress__label" }, s.label),
            s.detail ? h("span", { className: "af-progress__detail" }, s.detail) : null),
          h("span", { className: "af-progress__state" }, state === "done" ? "gotovo" : state === "now" ? "u toku" : ""));
      })),
      p.log && p.log.length ? h("pre", { className: "af-progress__log" }, p.log.map(function (l) { return ">>> " + l; }).join("\n")) : null,
      p.note ? h("p", { className: "af-progress__note" }, p.note) : null);
  }

  function NoduleTable(p) {
    var rows = p.rows || [];
    var mal = rows.some(function (r) { return r.malig != null; });   // kolona malignosti samo kad je API posalje
    function pick(r) { if (p.onSelect) p.onSelect(r.id); }
    return h("div", { className: "af-table-wrap" },
      h("table", { className: "af-table" },
        h("caption", { className: "af-table__cap" }, p.caption || (rows.length + " prijavljenih nodula · sortirano po vjerovatnoći")),
        h("thead", null, h("tr", null,
          h("th", { scope: "col" }, "#"), h("th", { scope: "col" }, "Vjerovatnoća nodula"),
          mal ? h("th", { scope: "col", className: "num" }, "Malignost") : null,
          h("th", { scope: "col", className: "num" }, "Promjer ≈"), h("th", { scope: "col", className: "num" }, "Presjek"))),
        h("tbody", null, rows.map(function (r) {
          var on = r.id === p.selected;
          return h("tr", { key: r.id, className: cx(on && "is-on"), tabIndex: 0, "aria-selected": on,
              onClick: function () { pick(r); },
              onKeyDown: function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(r); } } },
            h("td", { className: "af-table__id" }, "#" + r.id),
            h("td", null, h("span", { className: "af-table__prob" },
              h("span", { className: "af-table__bar" }, h("span", { style: { width: (r.prob * 100) + "%" } })),
              h("span", { className: "af-table__pv" }, fmt(r.prob)))),
            mal ? h("td", { className: "num" }, r.malig == null ? "—" : fmt(r.malig),
              r.maligSus ? h("span", { className: "af-table__flag" }, " sumnjivo") : null) : null,
            h("td", { className: "num" }, fmt(r.diameter, 1) + " mm"),
            h("td", { className: "num" }, r.slice + (p.totalSlices ? " / " + p.totalSlices : "")));
        }))));
  }

  function BreastSummary(p) {
    var views = p.views || [], sus = !!p.suspicious;
    var side = p.side === "lijeva" ? "Lijeva dojka" : "Desna dojka";
    return h("article", { className: cx("af-card", "af-breast") },
      h("header", { className: "af-result__head" },
        h("div", null,
          h("h3", { className: "af-result__title" }, p.title || side),
          h("div", { className: "af-result__sub" }, views.length + (views.length === 1 ? " snimak" : " snimka"))),
        h(StatusBadge, { level: sus ? "high" : "low" }, sus ? "Sumnjivo" : "Bez sumnjivog nalaza")),
      h(ProbabilityMeter, { value: p.score, thresholds: p.threshold != null ? [p.threshold] : [], domain: "dojka", label: p.label || "Skor malignosti (prosjek faza 1 i 2)" }),
      views.length ? h("table", { className: "af-table af-table--compact" },
        h("thead", null, h("tr", null, h("th", { scope: "col" }, "Pogled"), h("th", { scope: "col", className: "num" }, "Regija"),
          h("th", { scope: "col", className: "num" }, "Površina ≈"), h("th", { scope: "col", className: "num" }, "Pouzdanost faze 2"), h("th", { scope: "col", className: "num" }, "Skor"))),
        h("tbody", null, views.map(function (v, i) {
          return h("tr", { key: i }, h("td", null, v.name), h("td", { className: "num" }, v.regions),
            h("td", { className: "num" }, v.area != null ? fmt(v.area, 1) + " mm²" : "—"),
            h("td", { className: "num" }, fmt(v.confidence, 3)), h("td", { className: "num" }, fmt(v.score)));
        }))) : null,
      p.reference ? h("p", { className: "af-result__note" }, p.reference) : null);
  }

  
export { Button, SegmentedControl, UploadZone, StatusBadge, ProbabilityMeter, LesionViewer, ResultCard, Slide, Kicker, AppHeader, Notice, Stat, AnalysisProgress, NoduleTable, BreastSummary, fmt as formatBroj };
