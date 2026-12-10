import { useEffect, useRef } from "react";

const COLOR = "#22c55e";

/** Draws the uploaded image with the predicted box and a "Car 97%" label. */
export default function ResultCanvas({ imageUrl, result }) {
  const canvas = useRef(null);

  useEffect(() => {
    const img = new Image();
    img.onload = () => {
      const c = canvas.current;
      if (!c) return;
      c.width = img.naturalWidth;
      c.height = img.naturalHeight;
      const ctx = c.getContext("2d");
      ctx.drawImage(img, 0, 0);
      if (!result?.box) return;

      // The backend returns pixel coordinates of the image it decoded; scale in case they differ.
      const sx = img.naturalWidth / result.image_size.width;
      const sy = img.naturalHeight / result.image_size.height;
      const { x1, y1, x2, y2 } = result.box;
      const unit = Math.max(2, Math.round(Math.max(c.width, c.height) / 250));

      ctx.lineWidth = unit;
      ctx.strokeStyle = COLOR;
      ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);

      const label = `Car ${Math.round(result.confidence * 100)}%`;
      ctx.font = `600 ${unit * 7}px system-ui, sans-serif`;
      const pad = unit * 2;
      const tw = ctx.measureText(label).width + pad * 2;
      const th = unit * 7 + pad * 2;
      const lx = Math.min(x1 * sx, c.width - tw);
      const ly = y1 * sy - th >= 0 ? y1 * sy - th : y1 * sy;
      ctx.fillStyle = COLOR;
      ctx.fillRect(lx, ly, tw, th);
      ctx.fillStyle = "#04130a";
      ctx.textBaseline = "top";
      ctx.fillText(label, lx + pad, ly + pad);
    };
    img.src = imageUrl;
  }, [imageUrl, result]);

  return <canvas ref={canvas} className="result-canvas" aria-label="Image with detected car" />;
}
