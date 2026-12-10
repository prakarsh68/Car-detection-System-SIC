import axios from "axios";

export const API_URL = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/$/, "");

const client = axios.create({ baseURL: API_URL, timeout: 60000 });

/** Send an image to POST /predict and return the detection JSON. */
export async function predict(file, onUploadProgress) {
  const form = new FormData();
  form.append("file", file);
  try {
    const { data } = await client.post("/predict", form, { onUploadProgress });
    return data;
  } catch (err) {
    throw new Error(describeError(err));
  }
}

export async function health() {
  const { data } = await client.get("/health", { timeout: 5000 });
  return data;
}

function describeError(err) {
  if (err.response) {
    const detail = err.response.data?.detail;
    return typeof detail === "string" ? detail : `Server error (${err.response.status}).`;
  }
  if (err.code === "ECONNABORTED") return "The server took too long to answer.";
  return `Cannot reach the backend at ${API_URL}. Is it running?`;
}
