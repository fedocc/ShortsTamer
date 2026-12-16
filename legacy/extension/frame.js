function validVideo(view, key) {
  if (!view?.visible || view.videoKey !== key || !view.rect || !view.viewport) return false;
  const { x, y, width, height } = view.rect;
  const viewport = view.viewport;
  return [x, y, width, height, viewport.width, viewport.height].every(Number.isFinite)
    && x >= 0 && y >= 0 && width >= 80 && height >= 80
    && x + width <= viewport.width + 2 && y + height <= viewport.height + 2;
}

function closeRects(first, second) {
  return first.viewport.width === second.viewport.width && first.viewport.height === second.viewport.height
    && ["x", "y", "width", "height"].every(side => Math.abs(first.rect[side] - second.rect[side]) < 8);
}

async function cropFrame(screenshot, view) {
  const image = await createImageBitmap(await (await fetch(screenshot)).blob());
  try {
    const { x, y, width, height } = view.rect;
    const scaleX = image.width / view.viewport.width;
    const scaleY = image.height / view.viewport.height;
    const factor = Math.min(1, 480 / Math.max(width * scaleX, height * scaleY));
    const canvas = new OffscreenCanvas(Math.round(width * scaleX * factor), Math.round(height * scaleY * factor));
    const context = canvas.getContext("2d");
    context.drawImage(image, x * scaleX, y * scaleY, width * scaleX, height * scaleY, 0, 0, canvas.width, canvas.height);

    const preview = new OffscreenCanvas(16, 16).getContext("2d", { willReadFrequently: true });
    preview.drawImage(canvas, 0, 0, 16, 16);
    const pixels = preview.getImageData(0, 0, 16, 16).data;
    const fingerprint = [];
    for (let i = 0; i < pixels.length; i += 4) {
      fingerprint.push((77 * pixels[i] + 150 * pixels[i + 1] + 29 * pixels[i + 2]) >> 8);
    }
    const range = Math.max(...fingerprint) - Math.min(...fingerprint);
    if (range < 24) return null;

    const jpeg = await canvas.convertToBlob({ type: "image/jpeg", quality: 0.72 });
    const bytes = new Uint8Array(await jpeg.arrayBuffer());
    if (bytes.length > 200 * 1024) return null;
    let text = "";
    for (let i = 0; i < bytes.length; i += 8192) text += String.fromCharCode(...bytes.subarray(i, i + 8192));
    return { signature: fingerprint, image: btoa(text) };
  } finally {
    image.close();
  }
}

function similarFrames(a, b) {
  return a.reduce((sum, value, i) => sum + Math.abs(value - b[i]), 0) < a.length * 9;
}
