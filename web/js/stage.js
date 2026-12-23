// One photo in the workspace, with the evidence drawn on top of it.
import { photoFile } from "./api.js";
import { el } from "./dom.js";
import { say } from "./ring.js";

export const GRID = 7;
export const points = (p) => Math.max(0, Math.round(p * 100));

/** Put a cover, three squares wide, on the middle of one grid square. */
export function putCover(cover, row, col) {
  cover.style.left = `${((col - 1) * 100) / GRID}%`;
  cover.style.top = `${((row - 1) * 100) / GRID}%`;
}

/** The grid square under the pointer, as [row, column]. */
export function squareAt(node, event) {
  const box = node.getBoundingClientRect();
  const at = (part) => Math.min(GRID - 1, Math.max(0, Math.floor(part * GRID)));
  return [at((event.clientY - box.top) / box.height), at((event.clientX - box.left) / box.width)];
}

export class Frame {
  constructor(photo, onRemove) {
    this.photo = photo;
    this.base = el("img", { className: "base", alt: "The photo you are asking about" });
    this.lit = el("img", { className: "lit", alt: "" });
    // The browser may not know a format that the server can read, such as HEIC.
    this.base.onerror = async () => {
      this.base.onerror = null;
      this.base.src = this.lit.src = URL.createObjectURL(await photoFile(photo));
    };
    this.base.src = this.lit.src = photo.src;
    this.numbers = el("div", { className: "numbers" });
    for (let i = 0; i < GRID * GRID; i++) this.numbers.append(el("i"));
    this.cover = el("div", { className: "patch" });
    this.pins = el("div");
    this.frame = el(
      "div",
      { className: "frame" },
      this.base,
      this.lit,
      this.numbers,
      el("div", { className: "crop" }, this.cover),
      this.pins,
    );
    this.frame.style.setProperty("--ratio", photo.width / photo.height);
    this.frame.onpointermove = (event) => this.probe(event);
    this.frame.onpointerdown = (event) => this.probe(event);
    this.frame.onpointerleave = () => this.stopProbe();
    this.caption = el("p", { className: "caption" });
    this.name = el("span");
    this.node = el(
      "div",
      { className: "slot" },
      el(
        "div",
        { className: "slot-head" },
        this.name,
        el("button", { type: "button", className: "text", textContent: "Remove", onclick: onRemove }),
      ),
      el("div", { className: "slot-photo" }, this.frame, this.caption),
    );
  }

  clear() {
    clearInterval(this.timer);
    this.stopProbe();
    this.evidence = null;
    this.frame.dataset.view = "";
    this.pins.replaceChildren();
    this.caption.replaceChildren();
  }

  startScan() {
    this.clear();
    this.tested = 0;
    for (const square of this.numbers.children) {
      square.textContent = "";
      square.style.setProperty("--v", 0);
    }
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
      putCover(this.cover, row, column);
      column = Math.min(column + 1, GRID - 1);
    };
    move();
    this.timer = setInterval(move, duration / GRID);
  }

  step(drops) {
    for (const drop of drops) this.write(this.tested++, drop);
    const now = performance.now();
    const row = this.tested / GRID;
    if (drops.length < GRID) {
      // Slow computers report each square, so the cover can show the real one.
      clearInterval(this.timer);
      if (row < GRID) putCover(this.cover, Math.floor(row), this.tested % GRID);
      this.caption.textContent = `Covering one area at a time: ${this.tested} of ${GRID * GRID}`;
      return;
    }
    if (row < GRID) this.sweep(row, now - this.rowStarted);
    this.rowStarted = now;
  }

  write(index, drop) {
    const square = this.numbers.children[index];
    square.textContent = points(drop) || "";
    square.style.setProperty("--v", Math.min(0.85, Math.max(0, drop) * 1.4).toFixed(2));
  }

  /** Show a finished scan. Also used to bring an earlier one back. */
  show(evidence, number) {
    this.clear();
    this.evidence = evidence;
    evidence.drops.forEach((drop, i) => this.write(i, drop));
    if (evidence.localized) {
      const mask = `url(${maskFrom(evidence.focus)})`;
      this.lit.style.maskImage = mask;
      this.lit.style.webkitMaskImage = mask;
      const pin = el("div", { className: "pin" }, el("span", { className: "marker", textContent: number }));
      pin.classList.toggle("left", evidence.peak[0] > 0.72);
      pin.style.left = `${evidence.peak[0] * 100}%`;
      pin.style.top = `${evidence.peak[1] * 100}%`;
      this.pins.append(pin);
    }
    this.view(evidence.localized ? "found" : "numbers");
  }

  /** "" is the plain photo, "found" the evidence, "numbers" the effect of every position. */
  view(name) {
    this.frame.dataset.view = name;
    this.summary();
  }

  summary() {
    const { evidence } = this;
    if (!evidence) return this.caption.replaceChildren();
    if (!this.frame.dataset.view)
      return this.caption.replaceChildren(
        `Point at any spot to see what covering it does to “${evidence.answer}”.`,
      );
    const worst = el("strong", { textContent: `${points(evidence.max_drop)} points` });
    if (this.frame.dataset.view === "numbers")
      this.caption.replaceChildren(
        `Each number is how many points “${evidence.answer}” loses when that area is covered.`,
        evidence.localized ? "" : " No single area decided it.",
      );
    else if (evidence.localized)
      this.caption.replaceChildren(`Covering this area lowers “${evidence.answer}” by `, worst);
    else
      this.caption.replaceChildren(
        `No single area decided it. Covering any one of them lowers “${evidence.answer}” by `,
        worst,
        " at most.",
      );
  }

  /** Once the evidence is known, pointing at any spot shows what covering it did. */
  probe(event) {
    if (!this.evidence) return;
    const [row, col] = squareAt(this.frame, event);
    putCover(this.cover, row, col);
    this.frame.classList.add("probing");
    const drop = points(this.evidence.drops[row * GRID + col]);
    const text = drop ? `Covered: “${this.evidence.answer}” loses ${drop} points` : "Covered: no change";
    if (event.pointerType === "mouse") say(text);
    else this.caption.textContent = text;
  }

  stopProbe() {
    if (!this.frame.classList.contains("probing")) return;
    this.frame.classList.remove("probing");
    say(null);
    this.summary();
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
