// Prepares photos the way Pillow and the model's own image processor do in Python.

export const SIDE = 384; // the model sees 384 x 384 pixels
const LARGEST = 1024; // like MAX_SIDE in vqa/images.py
const MOST_PIXELS = 50_000_000;
const MEAN = [0.48145466, 0.4578275, 0.40821073];
const SPREAD = [0.26862954, 0.26130258, 0.27577711];

/** Decode a photo. The browser turns it upright; see-through parts become white. */
export async function decode(blob) {
  let picture;
  try {
    picture = await createImageBitmap(blob);
  } catch {
    throw new Error("This browser cannot read that file. Try a JPEG or PNG.");
  }
  if (picture.width * picture.height > MOST_PIXELS)
    throw new Error(`The image has more than ${MOST_PIXELS / 1e6} million pixels.`);
  const scale = Math.min(1, LARGEST / Math.max(picture.width, picture.height));
  const width = Math.max(1, Math.round(picture.width * scale));
  const height = Math.max(1, Math.round(picture.height * scale));
  const context = new OffscreenCanvas(width, height).getContext("2d", { willReadFrequently: true });
  context.fillStyle = "white";
  context.fillRect(0, 0, width, height);
  context.imageSmoothingQuality = "high";
  context.drawImage(picture, 0, 0, width, height);
  picture.close();
  return context.getImageData(0, 0, width, height);
}

export function plain(color, width = SIDE, height = SIDE) {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < data.length; i += 4) data.set([...color, 255], i);
  return { data, width, height };
}

/** A copy with a rectangle painted over. */
export function cover({ data, width, height }, color, [left, top, right, bottom]) {
  const copy = data.slice();
  for (let y = top; y < bottom; y++)
    for (let x = left; x < right; x++) {
      const i = (y * width + x) * 4;
      copy[i] = color[0];
      copy[i + 1] = color[1];
      copy[i + 2] = color[2];
    }
  return { data: copy, width, height };
}

const cubic = (x) => {
  const a = Math.abs(x);
  if (a < 1) return (1.5 * a - 2.5) * a * a + 1;
  return a < 2 ? ((-0.5 * a + 2.5) * a - 4) * a + 2 : 0;
};

/** For each new pixel: the first old pixel it uses, and the weights from there on. */
function weights(from, to) {
  const scale = from / to;
  const stretch = Math.max(scale, 1); // when shrinking, every old pixel has to count
  const reach = 2 * stretch;
  return Array.from({ length: to }, (_, i) => {
    const center = (i + 0.5) * scale;
    const first = Math.max(0, Math.trunc(center - reach + 0.5));
    const last = Math.min(from, Math.trunc(center + reach + 0.5));
    const row = Array.from({ length: last - first }, (_, k) => cubic((first + k - center + 0.5) / stretch));
    const sum = row.reduce((a, b) => a + b, 0);
    return [first, row.map((w) => w / sum)];
  });
}

/** Bicubic, first across and then down, rounded after each step, as Pillow does it. */
export function resize({ data, width, height }, side = SIDE) {
  const across = new Uint8ClampedArray(side * height * 3);
  const columns = weights(width, side);
  for (let y = 0; y < height; y++)
    for (let x = 0; x < side; x++) {
      const [first, row] = columns[x];
      let r = 0, g = 0, b = 0;
      for (let k = 0, i = (y * width + first) * 4; k < row.length; k++, i += 4) {
        r += data[i] * row[k];
        g += data[i + 1] * row[k];
        b += data[i + 2] * row[k];
      }
      across.set([r, g, b], (y * side + x) * 3);
    }
  const result = new Uint8ClampedArray(side * side * 3);
  weights(height, side).forEach(([first, row], y) => {
    for (let i = 0; i < side * 3; i++) {
      let sum = 0;
      for (let k = 0; k < row.length; k++) sum += across[(first + k) * side * 3 + i] * row[k];
      result[y * side * 3 + i] = sum;
    }
  });
  return result;
}

/** Several photos as one block of numbers: photo, color, row, column. */
export function toInput(images) {
  const size = SIDE * SIDE;
  const input = new Float32Array(images.length * 3 * size);
  images.forEach((image, n) => {
    const small = resize(image);
    for (let c = 0; c < 3; c++)
      for (let i = 0; i < size; i++)
        input[(n * 3 + c) * size + i] = (small[i * 3 + c] / 255 - MEAN[c]) / SPREAD[c];
  });
  return input;
}
