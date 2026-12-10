export default function CropView({ crop, box }) {
  if (!crop) return null;
  return (
    <div className="card">
      <h3>Cropped car</h3>
      <img className="crop" src={crop} alt="Cropped car" />
      <div className="crop-footer">
        <span>
          {box.x2 - box.x1} × {box.y2 - box.y1} px
        </span>
        <a className="link" href={crop} download="car-crop.png">
          Download
        </a>
      </div>
    </div>
  );
}
