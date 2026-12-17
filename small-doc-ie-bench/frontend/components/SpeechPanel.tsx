"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  AudioLines,
  Boxes,
  Copy,
  MessageSquare,
  Mic,
  Square,
  Upload,
  X,
} from "lucide-react";
import {
  ApiError,
  ApiUnavailable,
  ModelLoading,
  TRANSCRIPTION_LANGUAGES,
  deploymentServesAny,
  recordingFilename,
  selectableDeployments,
  transcribe,
  type DeploymentRecord,
  type Transcription,
} from "@/lib/api";
import { T, useI18n } from "@/lib/i18n";
import { Alert, Button, Card, Field, Select, Spinner } from "./ui";

type NavigateToDeploy = (id: "deploy", view?: string) => void;

const ACCEPT = ".wav,.mp3,.flac,.m4a,.mp4,.ogg,.oga,.opus,.webm,audio/*";
const MAX_LOAD_RETRIES = 6;

interface Clip {
  blob: Blob;
  filename: string;
  url: string;
  source: "upload" | "recording";
}

interface Result extends Transcription {
  model: string;
  language: string;
  elapsedMs: number;
}

export function SpeechPanel({
  deployments,
  transcriptionNames,
  onNavigate,
  onSendToChat,
  active = true,
}: {
  deployments: DeploymentRecord[];
  transcriptionNames: Set<string>;
  onNavigate?: NavigateToDeploy;
  /** Puts a transcript in the Chat composer. */
  onSendToChat?: (text: string) => void;
  /** False while the panel is hidden: an open microphone is closed then. */
  active?: boolean;
}) {
  const { t } = useI18n();
  const names = useMemo(
    () =>
      selectableDeployments(deployments)
        .filter((d) => deploymentServesAny(d, transcriptionNames))
        .map((d) => d.spec?.name ?? "")
        .filter(Boolean),
    [deployments, transcriptionNames],
  );
  const [model, setModel] = useState("");
  useEffect(() => {
    if (names.length === 0) {
      if (model !== "") setModel("");
      return;
    }
    if (!names.includes(model)) setModel(names[0]);
  }, [names, model]);

  const [language, setLanguage] = useState("");
  const [clip, setClip] = useState<Clip | null>(null);
  const [recording, setRecording] = useState(false);
  const [starting, setStarting] = useState(false);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [results, setResults] = useState<Result[]>([]);
  const recorder = useRef<MediaRecorder | null>(null);
  const fileInput = useRef<HTMLInputElement | null>(null);

  const acquiring = useRef(false);
  const activeRef = useRef(active);
  useEffect(() => {
    activeRef.current = active;
    if (!active) recorder.current?.stop();
  }, [active]);
  useEffect(() => () => recorder.current?.stop(), []);

  useEffect(() => () => {
    if (clip) URL.revokeObjectURL(clip.url);
  }, [clip]);

  function takeClip(blob: Blob, filename: string, source: Clip["source"]) {
    setClip({ blob, filename, url: URL.createObjectURL(blob), source });
    setError(null);
  }

  async function startRecording() {
    if (acquiring.current || recorder.current) return;
    setError(null);
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      setError(t("This browser cannot record audio. Upload a file instead."));
      return;
    }
    acquiring.current = true;
    setStarting(true);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (!activeRef.current) {
        // Hidden while the permission prompt was open: do not start capturing.
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      const rec = new MediaRecorder(stream);
      const chunks: Blob[] = [];
      rec.ondataavailable = (e) => {
        if (e.data.size > 0) chunks.push(e.data);
      };
      rec.onstop = () => {
        stream.getTracks().forEach((track) => track.stop());
        recorder.current = null;
        const type = rec.mimeType || "audio/webm";
        takeClip(new Blob(chunks, { type }), recordingFilename(type), "recording");
        setRecording(false);
      };
      recorder.current = rec;
      rec.start();
      setRecording(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : t("Microphone access was refused."));
    } finally {
      acquiring.current = false;
      setStarting(false);
    }
  }

  function stopRecording() {
    recorder.current?.stop();
  }

  async function run() {
    if (!clip || !model) return;
    setBusy(true);
    setError(null);
    const started = performance.now();
    try {
      for (let attempt = 0; ; attempt++) {
        try {
          const out = await transcribe(model, clip.blob, clip.filename, language || undefined);
          setResults((prev) => [
            { ...out, model, language, elapsedMs: performance.now() - started },
            ...prev,
          ]);
          setStatus(null);
          return;
        } catch (e) {
          if (!(e instanceof ModelLoading) || attempt >= MAX_LOAD_RETRIES) throw e;
          const wait = Math.min(Math.max(e.etaSeconds, 2), 15);
          setStatus(t("Model {name} is starting, retrying in {s}s…", {
            name: e.deployment,
            s: String(Math.ceil(wait)),
          }));
          await new Promise((r) => setTimeout(r, wait * 1000));
        }
      }
    } catch (e) {
      setStatus(null);
      setError(
        e instanceof ApiError || e instanceof ApiUnavailable || e instanceof Error
          ? e.message
          : t("Transcription failed."),
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <Card
      icon={<AudioLines className="h-5 w-5" />}
      title="Speech"
      subtitle="Transcribe a recording or an audio file with a speech-to-text deployment."
    >
      <div className="space-y-4">
        {names.length === 0 ? (
          <div className="space-y-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-3 text-amber-700 dark:text-amber-400">
            <div className="flex items-start gap-2">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <div>
                <p className="text-sm font-medium">
                  <T>No speech model deployed yet.</T>
                </p>
                <p className="mt-0.5 text-xs">
                  <T>
                    Add one from Models: for example ggml-org/cohere-transcribe-2.0-nano-GGUF
                    (family transcription), then deploy it.
                  </T>
                </p>
              </div>
            </div>
            {onNavigate && (
              <Button type="button" size="sm" variant="secondary" onClick={() => onNavigate("deploy", "models")}>
                <Boxes className="h-4 w-4" />
                <T>Add a model</T>
              </Button>
            )}
          </div>
        ) : (
          <div className="grid gap-3 sm:grid-cols-2">
            <Field label="Model" htmlFor="speech-model">
              <Select id="speech-model" value={model} onChange={(e) => setModel(e.target.value)} disabled={busy}>
                {names.map((name) => (
                  <option key={name} value={name}>
                    {name}
                  </option>
                ))}
              </Select>
            </Field>
            <Field label="Language" htmlFor="speech-language" hint="Set it when you know it: detection on short clips can guess wrong.">
              <Select id="speech-language" value={language} onChange={(e) => setLanguage(e.target.value)} disabled={busy}>
                {TRANSCRIPTION_LANGUAGES.map(([code, label]) => (
                  <option key={code || "auto"} value={code}>
                    {t(label)}
                  </option>
                ))}
              </Select>
            </Field>
          </div>
        )}

        <div className="flex flex-wrap items-center gap-2">
          {recording ? (
            <Button type="button" variant="danger" onClick={stopRecording}>
              <Square className="h-4 w-4" />
              <T>Stop recording</T>
            </Button>
          ) : (
            <Button
              type="button"
              variant="secondary"
              onClick={startRecording}
              disabled={busy || starting}
            >
              <Mic className="h-4 w-4" />
              <T>Record</T>
            </Button>
          )}
          <Button
            type="button"
            variant="secondary"
            onClick={() => fileInput.current?.click()}
            disabled={busy || recording}
          >
            <Upload className="h-4 w-4" />
            <T>Upload audio</T>
          </Button>
          <input
            ref={fileInput}
            type="file"
            accept={ACCEPT}
            className="hidden"
            aria-label="Audio file"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) takeClip(file, file.name, "upload");
              e.target.value = "";
            }}
          />
          {recording && (
            <span className="inline-flex items-center gap-1.5 text-sm text-red-600">
              <span className="h-2 w-2 animate-pulse rounded-full bg-red-600" />
              <T>Recording…</T>
            </span>
          )}
        </div>

        {clip && (
          <div className="flex flex-wrap items-center gap-3 rounded-lg border border-border bg-muted/40 px-3 py-2">
            <audio controls src={clip.url} className="h-9 max-w-full" />
            <span className="truncate text-sm text-muted-foreground">{clip.filename}</span>
            <Button type="button" size="sm" variant="ghost" onClick={() => setClip(null)} disabled={busy}>
              <X className="h-4 w-4" />
              <span className="sr-only">
                <T>Remove</T>
              </span>
            </Button>
          </div>
        )}

        <div className="flex items-center gap-3">
          <Button type="button" onClick={run} disabled={!clip || !model || busy || recording}>
            {busy ? <Spinner /> : <AudioLines className="h-4 w-4" />}
            <T>Transcribe</T>
          </Button>
          <p className="text-xs text-muted-foreground">
            <T>WAV, MP3, FLAC, M4A, Ogg or WebM, up to 10 minutes. Nothing is stored.</T>
          </p>
        </div>

        {status && <Alert tone="info">{status}</Alert>}
        {error && <Alert tone="err">{error}</Alert>}

        {results.map((r, i) => (
          <TranscriptCard key={results.length - i} result={r} onSendToChat={onSendToChat} />
        ))}
      </div>
    </Card>
  );
}

function TranscriptCard({
  result,
  onSendToChat,
}: {
  result: Result;
  onSendToChat?: (text: string) => void;
}) {
  const { t } = useI18n();
  const [copied, setCopied] = useState(false);
  const tokens = result.usage?.total_tokens;
  return (
    <div className="space-y-2 rounded-lg border border-border px-3 py-3">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
        <span className="font-medium text-foreground">{result.model}</span>
        <span>{result.language ? result.language.toUpperCase() : t("auto")}</span>
        <span>{(result.elapsedMs / 1000).toFixed(1)} s</span>
        {typeof tokens === "number" && <span>{t("{n} tokens", { n: String(tokens) })}</span>}
        <Button
          type="button"
          size="sm"
          variant="ghost"
          className="ml-auto"
          onClick={() => {
            void navigator.clipboard?.writeText(result.text);
            setCopied(true);
          }}
        >
          <Copy className="h-4 w-4" />
          {copied ? t("Copied") : t("Copy")}
        </Button>
        {onSendToChat && result.text && (
          <Button type="button" size="sm" variant="ghost" onClick={() => onSendToChat(result.text)}>
            <MessageSquare className="h-4 w-4" />
            {t("Send to Chat")}
          </Button>
        )}
      </div>
      <p className="whitespace-pre-wrap text-sm leading-relaxed" data-testid="transcript">
        {result.text || <span className="text-muted-foreground">{t("(no speech detected)")}</span>}
      </p>
    </div>
  );
}
