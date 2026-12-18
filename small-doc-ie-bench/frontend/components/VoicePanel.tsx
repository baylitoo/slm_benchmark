"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { Volume2 } from "lucide-react";
import {
  ApiError,
  ModelLoading,
  SPEECH_LANGUAGES,
  deploymentServesAny,
  selectableDeployments,
  speak,
  type DeploymentRecord,
} from "@/lib/api";
import { T, useI18n } from "@/lib/i18n";
import { Alert, Button, Card, Field, Select, TextArea } from "./ui";

const MAX_LOAD_RETRIES = 6;
const MAX_CHARS = 4096;

/** Text to speech: type a text, pick a voice, listen. */
export function VoicePanel({
  deployments,
  voiceNames,
}: {
  deployments: DeploymentRecord[];
  voiceNames: Set<string>;
}) {
  const { t } = useI18n();
  const names = useMemo(
    () =>
      selectableDeployments(deployments)
        .filter((d) => deploymentServesAny(d, voiceNames))
        .map((d) => d.spec?.name ?? "")
        .filter(Boolean),
    [deployments, voiceNames],
  );
  const [model, setModel] = useState("");
  useEffect(() => {
    if (names.length && !names.includes(model)) setModel(names[0]);
  }, [names, model]);
  const [text, setText] = useState("");
  const [voice, setVoice] = useState("female");
  const [language, setLanguage] = useState("fr");
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [elapsed, setElapsed] = useState<number | null>(null);
  const urlRef = useRef<string | null>(null);
  useEffect(() => () => {
    if (urlRef.current) URL.revokeObjectURL(urlRef.current);
  }, []);

  async function run() {
    if (!model || !text.trim()) return;
    setBusy(true);
    setError(null);
    const started = performance.now();
    try {
      for (let attempt = 0; ; attempt++) {
        try {
          const blob = await speak(model, text, { voice, language });
          if (urlRef.current) URL.revokeObjectURL(urlRef.current);
          urlRef.current = URL.createObjectURL(blob);
          setAudioUrl(urlRef.current);
          setElapsed(performance.now() - started);
          setStatus(null);
          break;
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
      setError(e instanceof ApiError || e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <Card icon={<Volume2 className="h-5 w-5" />} title="Text to speech" className="mt-4">
      {names.length === 0 ? (
        <Alert tone="info">
          <T>No voice model deployed yet. Add LiquidAI/LFM3-Audio-2B-GGUF from Models, then deploy it.</T>
        </Alert>
      ) : (
        <div className="space-y-3">
          <div className="grid gap-3 md:grid-cols-3">
            <Field label="Voice model" htmlFor="voice-model">
              <Select id="voice-model" value={model} onChange={(e) => setModel(e.target.value)}>
                {names.map((n) => (
                  <option key={n} value={n}>
                    {n}
                  </option>
                ))}
              </Select>
            </Field>
            <Field label="Voice" htmlFor="voice-voice">
              <Select id="voice-voice" value={voice} onChange={(e) => setVoice(e.target.value)}>
                <option value="female">{t("Female")}</option>
                <option value="male">{t("Male")}</option>
              </Select>
            </Field>
            <Field label="Language" htmlFor="voice-language">
              <Select
                id="voice-language"
                value={language}
                onChange={(e) => setLanguage(e.target.value)}
              >
                {SPEECH_LANGUAGES.map(([code, label]) => (
                  <option key={code} value={code}>
                    {t(label)}
                  </option>
                ))}
              </Select>
            </Field>
          </div>
          <Field label="Text" htmlFor="voice-text" hint={`${text.length} / ${MAX_CHARS}`}>
            <TextArea
              id="voice-text"
              value={text}
              maxLength={MAX_CHARS}
              rows={3}
              onChange={(e) => setText(e.target.value)}
              placeholder={t("Bonjour, bienvenue à Paris.")}
            />
          </Field>
          <div className="flex flex-wrap items-center gap-3">
            <Button onClick={run} disabled={busy || !text.trim()} loading={busy}>
              <Volume2 className="h-4 w-4" /> {t("Speak")}
            </Button>
            {elapsed != null && audioUrl && (
              <span className="text-xs text-muted-foreground">
                {t("Generated in {s} s", { s: (elapsed / 1000).toFixed(1) })}
              </span>
            )}
          </div>
          {status && <Alert tone="info">{status}</Alert>}
          {error && <Alert>{error}</Alert>}
          {audioUrl && (
            <audio controls src={audioUrl} data-testid="speech-audio" className="w-full">
              <track kind="captions" />
            </audio>
          )}
        </div>
      )}
    </Card>
  );
}
