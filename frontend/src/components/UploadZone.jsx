import { useRef, useState } from "react";

const TYPES = ["image/jpeg", "image/png", "image/webp", "image/bmp"];
const MAX_MB = 10;

export default function UploadZone({ onFile }) {
  const input = useRef(null);
  const [dragging, setDragging] = useState(false);
  const [message, setMessage] = useState("");

  function accept(file) {
    if (!file) return;
    if (!TYPES.includes(file.type)) {
      setMessage("Please choose a JPEG, PNG, WebP or BMP image.");
      return;
    }
    if (file.size > MAX_MB * 1024 * 1024) {
      setMessage(`The image is larger than ${MAX_MB} MB.`);
      return;
    }
    setMessage("");
    onFile(file);
  }

  return (
    <div
      className={`upload-zone ${dragging ? "dragging" : ""}`}
      onClick={() => input.current.click()}
      onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current.click()}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        accept(e.dataTransfer.files[0]);
      }}
      role="button"
      tabIndex={0}
    >
      <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
        <path d="M12 16V4m0 0l-4 4m4-4l4 4M4 16v2a2 2 0 002 2h12a2 2 0 002-2v-2" />
      </svg>
      <p className="upload-title">Drop an image here, or click to choose one</p>
      <p className="upload-hint">JPEG, PNG, WebP or BMP · up to {MAX_MB} MB</p>
      {message && <p className="upload-error">{message}</p>}
      <input
        ref={input}
        type="file"
        accept={TYPES.join(",")}
        hidden
        onChange={(e) => {
          accept(e.target.files[0]);
          e.target.value = "";
        }}
      />
    </div>
  );
}
