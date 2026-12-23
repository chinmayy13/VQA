// Small helpers. Text always goes in as text, never as HTML, so nothing the model or a
// visitor writes can run as code.

export const $ = (selector, root = document) => root.querySelector(selector);

export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key in node) node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}

export const moves = () => document.documentElement.classList.contains("anim");

/** A row of choices. Returns a function that selects one without calling `onPick`. */
export function choices(root, names, onPick) {
  const marker = $(".ind", root);
  const buttons = names.map((name, i) =>
    el("button", { type: "button", textContent: name, onclick: () => (select(i), onPick(i)) }),
  );
  root.append(...buttons);
  const slide = () => {
    const on = buttons.find((b) => b.getAttribute("aria-pressed") === "true");
    if (!on?.offsetWidth) return;
    marker.style.transform = `translateX(${on.offsetLeft}px)`;
    marker.style.width = `${on.offsetWidth}px`;
  };
  const select = (index) => {
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", String(i === index)));
    slide();
    const on = buttons[index];
    if (on) root.scrollTo({ left: on.offsetLeft - 40, behavior: "smooth" });
  };
  // Fade the edge while there are more choices past it.
  const fade = () =>
    root.classList.toggle("more", root.scrollLeft + root.clientWidth < root.scrollWidth - 8);
  root.addEventListener("scroll", fade, { passive: true });
  new ResizeObserver(() => (slide(), fade())).observe(root);
  document.fonts.ready.then(slide);
  return select;
}

export const percent = (p) => `${Math.round(p * 100)}%`;

const SHAPES = {
  // An open eye, a half-closed one, and a closed one.
  grounded: "M1.5 10S5 4 10 4s8.500 6 8.500 6-3.500 6-8.500 6-8.500-6-8.500-6Z|M10 7a3 3 0 1 0 0 6 3 3 0 0 0 0-6Z",
  shaky: "M1.500 10S5 4 10 4s8.500 6 8.500 6-3.500 6-8.500 6-8.500-6-8.500-6Z|M7 10h6a3 3 0 0 1-6 0Z",
  guess: "M1.500 8.500S5 13.500 10 13.500s8.500-5 8.500-5M4.500 12 3 14.500M10 13.500v3M15.500 12l1.500 2.500|",
};

export function eye(verdict) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 20 20");
  svg.setAttribute("aria-hidden", "true");
  SHAPES[verdict].split("|").forEach((d, i) => {
    const path = document.createElementNS(svg.namespaceURI, "path");
    path.setAttribute("d", d);
    path.setAttribute("fill", i ? "currentColor" : "none");
    if (!i) {
      path.setAttribute("stroke", "currentColor");
      path.setAttribute("stroke-width", "1.700");
      path.setAttribute("stroke-linecap", "round");
      path.setAttribute("stroke-linejoin", "round");
    }
    svg.append(path);
  });
  return svg;
}
