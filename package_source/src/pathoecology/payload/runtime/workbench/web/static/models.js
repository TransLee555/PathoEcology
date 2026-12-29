"use strict";
const el = (id) => document.getElementById(id);
const fmt = (value) => value.toFixed(3);
const metric = (item) => fmt(item.mean) + " ± " + fmt(item.sd);
const signed = (value) => (value > 0 ? "+" : "") + fmt(value);
const title = (item) => item.organ + " · " + item.label + (item.id === "pCR" ? " (pCR)" : "");
let entries = [],
  selected,
  slide,
  limit = 25,
  associations,
  sequence = 0;
function node(tag, text, css) {
  const n = document.createElement(tag);
  if (text != null) n.textContent = text;
  if (css) n.className = css;
  return n;
}
function table(headers, rows) {
  const wrapper = node("article"),
    t = node("table");
  const h = t.createTHead().insertRow(),
    body = t.createTBody();
  headers.forEach((label) => h.append(node("th", label)));
  for (const values of rows) {
    const tr = body.insertRow();
    values.forEach((value) => tr.insertCell().append(value));
  }
  wrapper.append(t);
  return wrapper;
}
async function get(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok)
    throw Error(typeof data.detail === "string" ? data.detail : "Unable to load results.");
  return data;
}
function showError(error) {
  el("message").textContent = error.message;
}
function tabs(models) {
  el("overview").hidden = !models || !!selected;
  el("detail").hidden = !models || !selected;
  el("assoc").hidden = models;
  el("modelsTab").setAttribute("aria-pressed", models);
  el("assocTab").setAttribute("aria-pressed", !models);
  el("message").textContent = "";
  if (!models && !associations) associations = loadAssociations().catch(showError);
}
el("modelsTab").onclick = () => tabs(true);
el("assocTab").onclick = () => tabs(false);
function overview() {
  const q = el("search").value.toLowerCase().trim();
  const tissue = el("organ").value;
  const body = el("overviewRows");
  body.replaceChildren();
  for (const item of entries) {
    const first = item.ranking[0];
    if (tissue && tissue !== item.organ) continue;
    if (![title(item), item.id, first.name, first.id].join(" ").toLowerCase().includes(q)) continue;
    const row = body.insertRow();
    const button = node("button", title(item).split(" · ")[1], "open");
    row.onclick = () => detail(item.id).catch(showError);
    const leading = node("span", first.name);
    leading.title = first.id;
    [item.organ, button, item.n, item.events, leading, metric(item)].forEach((v) =>
      row.insertCell().append(v),
    );
  }
  el("total").textContent = body.rows.length + " of " + entries.length;
}
function ranking() {
  const q = el("find").value.toLowerCase().trim(),
    family = el("block").value;
  const hits = selected.ranking
    .map((x, i) => ({ ...x, rank: i + 1 }))
    .filter(
      (x) => (!family || family === x.family) && (x.id + " " + x.name).toLowerCase().includes(q),
    );
  el("ranking").replaceChildren(
    table(
      ["Rank", "Feature", "Type", "Folds", "Relative magnitude", "Direction"],
      hits.slice(0, limit).map((x) => {
        const label = node("div", x.name);
        if (x.name !== x.id) label.append(node("small", x.id));
        const direction =
          x.direction > 0
            ? node("b", "Positive", "pos")
            : x.direction < 0
              ? node("b", "Negative", "neg")
              : "—";
        return [
          x.retained ? x.rank : "—",
          label,
          x.family,
          x.retained + "/5",
          x.retained ? fmt(x.magnitude) : "—",
          direction,
        ];
      }),
    ),
  );
  el("more").hidden = hits.length <= limit;
  el("found").textContent = hits.length + " matches";
}
async function detail(id) {
  const token = ++sequence;
  const item = await get("/api/models/" + encodeURIComponent(id));
  if (sequence !== token) return;
  selected = item;
  tabs(true);
  el("choose").value = id;
  el("summary").replaceChildren(
    node("h2", title(item)),
    node("strong", item.metric + "  " + metric(item)),
    node(
      "p",
      item.n +
        " observations · " +
        item.events +
        (item.inputs.length ? " events" : " positive cases") +
        " · Leading image feature: " +
        item.ranking[0].name,
    ),
  );
  el("foldTable").replaceChildren(
    table(
      ["Fold", "Held out", "Features", "Penalty", "Image weight", item.metric],
      item.folds.map((f) => [f.fold, f.n, f.features, f.penalty, f.image_weight, fmt(f.metric)]),
    ),
  );
  el("find").value = el("block").value = "";
  limit = 25;
  ranking();
  form();
  window.scrollTo(0, 0);
}
const inputs = {
  stage: ["Stage", ["I", "II", "III", "IV"]],
  T: ["Pathologic T", 4],
  N: ["Pathologic N", 3],
  M: ["Pathologic M", 1],
  ER: ["ER positive"],
  PR: ["PR positive"],
  HER2: ["HER2 positive"],
  lymphatic: ["Lymphatic invasion"],
  perineural: ["Perineural invasion"],
};
function form() {
  const fields = el("fields");
  fields.replaceChildren();
  el("results").replaceChildren();
  let note = "Open Clinical models from a completed slide in the workbench to compare scores.";
  const compatible = slide?.slide && slide.tissue === selected.organ;
  if (selected.organ === "Liver") {
    note =
      "Import precomputed liver features from a local JSON file. Use raw scores for 696 pathways, eight programs and 330 spatial features. Enter all clinical fields for the combined score or leave all null for the image score. See CLINICAL_MODELS.md for units and codes.";
    const link = node("a", "Download blank template");
    link.href = "/api/models/RFS/template";
    link.download = "liver-features.json";
    const label = node("label", "Liver features"),
      file = node("input");
    file.type = "file";
    file.accept = ".json";
    file.required = true;
    label.append(file);
    fields.append(link, label, node("button", "Calculate scores", "primary"));
  } else if (compatible) {
    note = selected.inputs.length
      ? "Enter all clinical fields for the combined Cox score. Leave all blank to view only the standardized image score. No clinical values are inferred."
      : "Compare this slide with group means from held-out cases. The slide uses the training-average intercept. Scores are descriptive, not response probabilities.";
    for (const key of selected.inputs) {
      const [caption, options] = inputs[key];
      const label = node("label", caption),
        control = node("select");
      control.name = key;
      control.add(new Option("Unspecified", ""));
      const labels = Array.isArray(options)
        ? options
        : options === undefined
          ? ["No", "Yes"]
          : Array.from({ length: options + 1 }, (_, i) => key + i);
      labels.forEach((s, i) => control.add(new Option(s, key === "stage" ? i + 1 : i)));
      label.append(control);
      fields.append(label);
    }
    fields.append(node("button", "Calculate slide scores", "primary"));
  } else if (slide?.slide && slide.tissue)
    note = "Select a " + slide.tissue.toLowerCase() + " endpoint to compare the current slide.";
  el("caseNote").textContent = note;
}
el("fields").oninput = () => {
  ++sequence;
  el("results").replaceChildren();
};
el("fields").onsubmit = async (event) => {
  event.preventDefault();
  const token = ++sequence;
  const fields = Object.fromEntries(
    [...new FormData(el("fields"))].filter(([, v]) => v !== "").map(([k, v]) => [k, Number(v)]),
  );
  if (Object.keys(fields).length && Object.keys(fields).length !== selected.inputs.length) {
    el("results").textContent =
      "Complete every field or clear all fields to see only the image score.";
    return;
  }
  el("results").textContent = "Calculating…";
  try {
    if (selected.organ === "Liver") {
      const file = el("fields").querySelector("input").files[0];
      if (!file || file.size > 1048576)
        throw Error("Choose a liver panel in JSON format up to 1 MB.");
      let panel;
      try {
        panel = JSON.parse(await file.text());
      } catch {
        throw Error("Please check the JSON format against the blank template.");
      }
      if (sequence !== token) return;
      const data = await get("/api/models/RFS/precomputed", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(panel),
      });
      if (sequence === token) compare(data);
      return;
    }
    const data = await get("/api/models/" + encodeURIComponent(selected.id), {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-PathoEco-Session": slide.session },
      body: JSON.stringify({ slide: slide.slide, clinical: fields }),
    });
    if (sequence === token) compare(data);
  } catch (error) {
    if (sequence === token) el("results").textContent = error.message;
  }
};
function compare(data) {
  const results = el("results"),
    fold = node("select"),
    body = node("div");
  const values = data.folds.map((f) => (data.image_only ? f.image : f.score));
  const pcr = selected.id === "pCR",
    binary = !selected.inputs.length;
  const label = pcr
    ? "pCR score"
    : binary
      ? "Model score"
      : data.image_only
        ? "Image score only"
        : "Combined Cox score";
  const winner = selected.folds.reduce((a, b) => (a.metric >= b.metric ? a : b));
  fold.setAttribute("aria-label", "Fold");
  selected.folds.forEach((f) =>
    fold.add(new Option("Fold " + f.fold + " · " + selected.metric + " " + fmt(f.metric), f.fold)),
  );
  fold.value = winner.fold;
  const nav = node("nav");
  nav.append(
    fold,
    node("span", "Initially showing the highest held-out " + selected.metric + ".", "note"),
  );
  const show = () => {
    const i = Number(fold.value) - 1,
      f = selected.folds[i],
      r = data.folds[i];
    const card = node("div", null, "score");
    card.append(
      node("strong", label + "  " + fmt(values[i])),
      node(
        "div",
        "Five-fold score range  " + fmt(Math.min(...values)) + " to " + fmt(Math.max(...values)),
      ),
    );
    if (binary) {
      const [low, high] = f.groups;
      const names = pcr ? ["Non-pCR", "pCR"] : ["Negative", "Positive"];
      card.append(
        node(
          "div",
          names[0] +
            " mean " +
            fmt(low.mean) +
            " (n = " +
            low.count +
            ")  ·  " +
            names[1] +
            " mean " +
            fmt(high.mean) +
            " (n = " +
            high.count +
            ")",
        ),
      );
    }
    const list = node("ol");
    for (const d of r.drivers) {
      const li = node("li", d.name + "  " + signed(d.delta));
      li.title = d.id;
      list.append(li);
    }
    body.replaceChildren(
      card,
      node("h3", pcr ? "Largest increases in the non-pCR score" : "Largest image contributions"),
      list,
      node(
        "p",
        "Changes are measured by resetting each feature to its training center. " +
          (pcr
            ? "The non-pCR score is 1 minus the pCR score. "
            : binary
              ? ""
              : "Changes refer to the image term of the combined model. ") +
          r.imputed +
          " selected inputs used training medians in this fold.",
        "note",
      ),
    );
  };
  fold.onchange = show;
  results.replaceChildren(nav, body);
  show();
}
window.addEventListener("message", (event) => {
  if (
    event.origin !== location.origin ||
    event.source !== parent ||
    event.data?.type !== "local-slide"
  )
    return;
  ++sequence;
  slide = event.data;
  if (selected) form();
});
el("back").onclick = () => {
  ++sequence;
  selected = null;
  tabs(true);
  window.scrollTo(0, 0);
};
el("choose").onchange = () => detail(el("choose").value).catch(showError);
el("search").oninput = el("organ").onchange = overview;
el("find").oninput = el("block").onchange = () => {
  limit = 25;
  ranking();
};
el("more").onclick = () => {
  limit += 50;
  ranking();
};
get("/api/models")
  .then((data) => {
    entries = data;
    new Set(entries.map((x) => x.organ)).forEach((x) => el("organ").add(new Option(x, x)));
    entries.forEach((x) => el("choose").add(new Option(title(x), x.id)));
    overview();
  })
  .catch(showError);
