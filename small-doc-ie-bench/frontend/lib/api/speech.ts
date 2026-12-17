// Speech-to-text through the OpenAI-compatible POST /v1/audio/transcriptions.

import { API_BASE } from "../env";
import { authHeader } from "../apiKey";
import { ApiError, ApiUnavailable, ModelLoading, detailOf, readBody, unauthorizedError } from "./core";

export interface Transcription {
  text: string;
  usage?: { input_tokens?: number; output_tokens?: number; total_tokens?: number };
}

/** The 14 languages Cohere Transcribe 2 lists; "" lets the model detect it. */
export const TRANSCRIPTION_LANGUAGES: [string, string][] = [
  ["", "Auto-detect"],
  ["en", "English"],
  ["fr", "French"],
  ["nl", "Dutch"],
  ["de", "German"],
  ["es", "Spanish"],
  ["it", "Italian"],
  ["pt", "Portuguese"],
  ["pl", "Polish"],
  ["el", "Greek"],
  ["ar", "Arabic"],
  ["ja", "Japanese"],
  ["ko", "Korean"],
  ["vi", "Vietnamese"],
  ["zh", "Chinese"],
];

/** Languages LFM3-Audio speaks (the first of the speech family); "" = English. */
export const SPEECH_LANGUAGES: [string, string][] = [
  ["fr", "French"],
  ["en", "English"],
  ["nl", "Dutch"],
  ["de", "German"],
  ["es", "Spanish"],
  ["it", "Italian"],
  ["pt", "Portuguese"],
  ["pl", "Polish"],
  ["sv", "Swedish"],
  ["da", "Danish"],
  ["fi", "Finnish"],
  ["el", "Greek"],
  ["tr", "Turkish"],
  ["ar", "Arabic"],
  ["he", "Hebrew"],
  ["ja", "Japanese"],
  ["ko", "Korean"],
  ["zh", "Chinese"],
];

/** Text to speech through POST /v1/audio/speech; resolves to a WAV blob. */
export async function speak(
  model: string,
  input: string,
  options: { voice?: string; language?: string } = {},
): Promise<Blob> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}/v1/audio/speech`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeader() },
      body: JSON.stringify({
        model,
        input,
        response_format: "wav",
        ...(options.voice ? { voice: options.voice } : {}),
        ...(options.language ? { language: options.language } : {}),
      }),
    });
  } catch (e) {
    throw new ApiUnavailable(0, e instanceof Error ? e.message : "Network error");
  }
  if (res.ok && res.status !== 202) return res.blob();
  const body = await readBody(res);
  if (res.status === 202 && body && typeof body === "object") {
    const loading = body as { status?: string; deployment?: string; eta_seconds?: number };
    if (loading.status === "loading") {
      throw new ModelLoading(loading.deployment ?? model, loading.eta_seconds ?? 0);
    }
  }
  if (res.status === 401) throw unauthorizedError(body);
  const err =
    body && typeof body === "object" && "error" in body
      ? (body as { error?: { message?: string } }).error
      : undefined;
  throw new ApiError(res.status, err?.message ?? detailOf(body, `Request failed (HTTP ${res.status})`));
}

/** A file name whose suffix matches what the browser recorded. */
export function recordingFilename(mimeType: string): string {
  const type = mimeType.split(";")[0].trim().toLowerCase();
  if (type === "audio/mp4" || type === "audio/aac") return "recording.m4a";
  if (type === "audio/ogg") return "recording.ogg";
  if (type === "audio/wav" || type === "audio/x-wav") return "recording.wav";
  return "recording.webm";
}

export async function transcribe(
  model: string,
  audio: Blob,
  filename: string,
  language?: string,
): Promise<Transcription> {
  const form = new FormData();
  form.append("file", audio, filename);
  form.append("model", model);
  if (language) form.append("language", language);
  let res: Response;
  try {
    res = await fetch(`${API_BASE}/v1/audio/transcriptions`, {
      method: "POST",
      headers: { Accept: "application/json", ...authHeader() },
      body: form,
    });
  } catch (e) {
    throw new ApiUnavailable(0, e instanceof Error ? e.message : "Network error");
  }
  const body = await readBody(res);
  if (res.status === 202 && body && typeof body === "object") {
    const loading = body as { status?: string; deployment?: string; eta_seconds?: number };
    if (loading.status === "loading") {
      throw new ModelLoading(loading.deployment ?? model, loading.eta_seconds ?? 0);
    }
  }
  if (res.ok) return body as Transcription;
  if (res.status === 401) throw unauthorizedError(body);
  const err =
    body && typeof body === "object" && "error" in body
      ? (body as { error?: { message?: string } }).error
      : undefined;
  throw new ApiError(res.status, err?.message ?? detailOf(body, `Request failed (HTTP ${res.status})`));
}
