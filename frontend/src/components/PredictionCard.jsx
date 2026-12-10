export default function PredictionCard({ status, result, error, fileName }) {
  if (status === "uploading") {
    return (
      <div className="card">
        <h3>Analysing</h3>
        <p className="muted">{fileName}</p>
      </div>
    );
  }
  if (status === "error") {
    return (
      <div className="card card-error">
        <h3>Something went wrong</h3>
        <p>{error}</p>
      </div>
    );
  }
  if (!result) return null;

  const pct = Math.round(result.confidence * 100);
  const found = result.car_detected;
  return (
    <div className={`card ${found ? "card-found" : "card-none"}`}>
      <h3>{found ? "Car detected" : "No car detected"}</h3>
      <div className="confidence">
        <div className="confidence-label">
          <span>Car confidence</span>
          <strong>{pct}%</strong>
        </div>
        <div className="bar">
          <div className={`bar-fill ${found ? "" : "bar-low"}`} style={{ width: `${pct}%` }} />
        </div>
      </div>
      {found ? (
        <table className="coords">
          <tbody>
            <tr>
              <th>Top-left</th>
              <td>
                ({result.box.x1}, {result.box.y1})
              </td>
            </tr>
            <tr>
              <th>Bottom-right</th>
              <td>
                ({result.box.x2}, {result.box.y2})
              </td>
            </tr>
            <tr>
              <th>Image size</th>
              <td>
                {result.image_size.width} × {result.image_size.height}
              </td>
            </tr>
          </tbody>
        </table>
      ) : (
        <p className="muted">The model is not confident that this image contains a car, so no box is drawn.</p>
      )}
    </div>
  );
}
