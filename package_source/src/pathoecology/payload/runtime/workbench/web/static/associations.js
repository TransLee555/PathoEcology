async function loadAssociations() {
  const { names, all } = await (await fetch("/static/associations.json")).json();
  const $ = (id) => document.getElementById(id),
    fmt = (n) =>
      n == null
        ? "—"
        : n === 0
          ? "0"
          : Math.abs(n) < 0.001 || Math.abs(n) > 999
            ? n.toExponential(2)
            : n.toFixed(3);
  function row(el, arr, hl) {
    let r = $(el).insertRow();
    arr.forEach((s, i) => {
      let c = r.insertCell();
      c.textContent = s;
      if (hl && i === arr.length - 1) {
        c.style.color = "#3e547e";
        c.style.fontWeight = "bold";
      }
    });
  }
  for (let [k, v] of Object.entries(names)) $("ep").add(new Option(v, k));
  let page = 0;
  function render() {
    const q = $("query").value.toLowerCase().trim().split(/\s+/),
      ep = $("ep").value,
      f = $("family").value,
      s = $("filter").value;
    const test = (k, x) => q.every((w) => (names[k] + " " + k + " " + x).toLowerCase().includes(w));
    const a = all.filter(
      ([k, x, c, n, e, b, l, h, p, z]) =>
        (!ep || ep === k) &&
        (!f || f === c) &&
        (!s || (s === "sig" ? z != null && z < 0.05 : z == null)) &&
        test(k, x),
    );

    $("rows").textContent = "";
    $("count").textContent =
      a.length.toLocaleString() +
      " matches · Page " +
      (page + 1) +
      " of " +
      Math.max(1, Math.ceil(a.length / 40)) +
      " · Sorted by q value";
    $("prev").disabled = !page;
    $("next").disabled = (page + 1) * 40 >= a.length;
    for (const [k, x, c, n, e, b, l, h, p, z, m, reason] of a.slice(page * 40, page * 40 + 40))
      row(
        "rows",
        [
          names[k],
          x,
          n,
          e,
          b == null
            ? "Not estimable · " + reason
            : m + " " + fmt(b) + " (" + fmt(l) + "–" + fmt(h) + ")",
          fmt(p),
          fmt(z),
        ],
        z != null && z < 0.05,
      );
  }
  for (const id of ["query", "ep", "family", "filter"])
    $(id).oninput = () => {
      page = 0;
      render();
    };
  $("prev").onclick = () => {
    page--;
    render();
  };
  $("next").onclick = () => {
    page++;
    render();
  };
  $("reset").onclick = () => {
    for (const id of ["query", "ep", "family", "filter"]) $(id).value = "";
    page = 0;
    render();
  };
  render();
}
