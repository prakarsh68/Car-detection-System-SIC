import { useEffect, useState } from "react";
import { health, predict } from "./api.js";
import UploadZone from "./components/UploadZone.jsx";
import ResultCanvas from "./components/ResultCanvas.jsx";
import CropView from "./components/CropView.jsx";
import PredictionCard from "./components/PredictionCard.jsx";

// Interface states: idle -> uploading -> result | nocar | error
export default function App() {
  const [status, setStatus] = useState("idle");
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [progress, setProgress] = useState(0);
  const [server, setServer] = useState(null);

  useEffect(() => {
    health()
      .then((h) => setServer(h.model_loaded ? "ready" : "no-model"))
      .catch(() => setServer("offline"));
  }, []);

  useEffect(() => () => previewUrl && URL.revokeObjectURL(previewUrl), [previewUrl]);

  async function handleFile(f) {
    setFile(f);
    setPreviewUrl(URL.createObjectURL(f));
    setResult(null);
    setError("");
    setProgress(0);
    setStatus("uploading");
    try {
      const data = await predict(f, (e) => e.total && setProgress(Math.round((e.loaded / e.total) * 100)));
      setResult(data);
      setStatus(data.car_detected ? "result" : "nocar");
    } catch (err) {
      setError(err.message);
      setStatus("error");
    }
  }

  function reset() {
    setStatus("idle");
    setFile(null);
    setPreviewUrl(null);
    setResult(null);
    setError("");
  }

  return (
    <div className="app">
      <header>
        <h1>Car Detector</h1>
        <p className="subtitle">
          Upload a photo. A MobileNetV2 model trained on Stanford Cars decides whether it shows a car and, if so,
          where it is.
        </p>
        <ServerBadge state={server} />
      </header>

      {status === "idle" && <UploadZone onFile={handleFile} />}

      {status !== "idle" && (
        <main className="workspace">
          <section className="image-panel">
            {status === "result" ? (
              <ResultCanvas imageUrl={previewUrl} result={result} />
            ) : (
              <img className={`preview ${status === "uploading" ? "dim" : ""}`} src={previewUrl} alt="Uploaded" />
            )}
            {status === "uploading" && (
              <div className="overlay">
                <div className="spinner" />
                <span>{progress < 100 ? `Uploading ${progress}%` : "Analysing…"}</span>
              </div>
            )}
          </section>

          <aside className="side-panel">
            <PredictionCard status={status} result={result} error={error} fileName={file?.name} />
            {status === "result" && <CropView crop={result.crop} box={result.box} />}
            {status !== "uploading" && (
              <button className="btn" onClick={reset}>
                Try another image
              </button>
            )}
          </aside>
        </main>
      )}
    </div>
  );
}

function ServerBadge({ state }) {
  const text = {
    ready: "Backend ready",
    "no-model": "Backend running, model not loaded",
    offline: "Backend offline",
  }[state];
  if (!text) return null;
  return <span className={`badge badge-${state}`}>{text}</span>;
}
