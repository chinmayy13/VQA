// One photo on the stage, with the evidence scan drawn on top of it.
import { el } from "./dom.js";

const GRID = 7;
const points = (p) => Math.max(0, Math.round(p * 100));

export class Frame {
  constructor(photo, onRemove) {
    this.photo = photo;
    this.base = el("img", { className: "base", alt: "The photo you are asking about" });
    this.lit = el("img", { className: "lit", alt: "" });
    // The browser may not know a format that the server can read, such as HEIC.
    this.base.onerror = () => {
      this.base.onerror = null;
      this.base.src = this.lit.src = `/api/photos/${photo.id}`;
    };
    this.base.src = this.lit.src = photo.src;
    this.dots = el("div", { className: "dots" });
    for (let i = 0; i < GRID * GRID; i++) this.dots.append(el("i"));
    this.cover = el("div", { className: "cover" });
    this.pins = el("div");
    this.frame = el(
      "div",
      { className: "frame" },
      this.base,
      this.lit,
      this.dots,
      el("div", { className: "crop" }, this.cover),
      this.pins,
    );
    this.frame.style.setProperty("--ratio", photo.width / photo.height);
    this.caption = el("p", { className: "caption" });
    this.name = el("span");
    this.node = el(
      "div",
      { className: "slot" },
      el(
        "div",
        { className: "slot-head" },
        this.name,
        el("button", { type: "button", className: "plain", textContent: "Remove", onclick: onRemove }),
      ),
      el("div", { className: "slot-photo" }, this.frame, this.caption),
    );
  }

  clear() {
    clearInterval(this.timer);
    this.frame.dataset.view = "";
    this.pins.replaceChildren();
    this.caption.replaceChildren();
  }

  startScan() {
    this.clear();
    this.tested = 0;
    for (const dot of this.dots.children)
      for (const name of ["style", "data-seen", "data-hit"]) dot.removeAttribute(name);
    this.frame.dataset.view = "scan";
    this.caption.textContent = "Covering one area at a time to see which one matters";
    this.rowStarted = performance.now();
    this.sweep(0, 900);
  }

  /** Move the cover along the row that the model is working on right now. */
  sweep(row, duration) {
    clearInterval(this.timer);
    let column = 0;
    const move = () => {
      this.cover.style.left = `${((column - 1) * 100) / GRID}%`;
      this.cover.style.top = `${((row - 1) * 100) / GRID}%`;
      column = Math.min(column + 1, GRID - 1);
    };
    move();
    this.timer = setInterval(move, duration / GRID);
  }

  step(drops) {
    for (const drop of drops) {
      const dot = this.dots.children[this.tested++];
      dot.dataset.seen = "";
      if (drop >= 0.03) {
        dot.dataset.hit = "";
        dot.style.width = `${Math.min(80, 16 + drop * 130)}%`;
      }
    }
    const now = performance.now();
    const row = this.tested / GRID;
    if (row < GRID) this.sweep(row, now - this.rowStarted);
    this.rowStarted = now;
  }

  /** Show a finished scan. Also used to bring an earlier one back. */
  show(evidence, number) {
    this.clear();
    if (!evidence.localized) {
      this.caption.textContent =
        `No single area decided it. Covering any one of them lowers “${evidence.answer}” ` +
        `by ${points(evidence.max_drop)} points at most.`;
      return;
    }
    const mask = `url(${maskFrom(evidence.focus)})`;
    this.lit.style.maskImage = mask;
    this.lit.style.webkitMaskImage = mask;
    this.frame.dataset.view = "found";
    const pin = el("div", { className: "pin" }, el("span", { className: "marker", textContent: number }));
    pin.classList.toggle("left", evidence.peak[0] > 0.75);
    pin.style.left = `${evidence.peak[0] * 100}%`;
    pin.style.top = `${evidence.peak[1] * 100}%`;
    this.pins.append(pin);
    this.caption.append(
      "Covering this area lowers “",
      evidence.answer,
      "” by ",
      el("strong", { textContent: `${points(evidence.max_drop)} points` }),
    );
  }
}

/** Turn the 7x7 importance grid into a soft picture that can be used as a mask. */
function maskFrom(focus) {
  const small = el("canvas", { width: GRID, height: GRID });
  const pixels = new ImageData(GRID, GRID);
  focus.forEach((value, i) => (pixels.data[i * 4 + 3] = value * 255));
  small.getContext("2d").putImageData(pixels, 0, 0);
  const large = el("canvas", { width: 210, height: 210 });
  const context = large.getContext("2d");
  context.imageSmoothingQuality = "high";
  context.drawImage(small, 0, 0, 210, 210);
  return large.toDataURL();
}
