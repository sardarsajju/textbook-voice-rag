import { useCallback, useEffect, useRef, useState } from "react";
import WalkieTalkie from "./components/WalkieTalkie.jsx";
import { encodeWav16k, playChirp } from "./utils/audio.js";
import "./App.css";

const BAR_COUNT = 22;
const DEFAULT_VOICES = [
  { id: "en-US-AriaNeural", label: "Aria (US)" },
  { id: "en-US-GuyNeural", label: "Guy (US)" },
  { id: "en-GB-SoniaNeural", label: "Sonia (UK)" },
  { id: "en-IN-NeerjaNeural", label: "Neerja (IN)" },
  { id: "en-IN-PrabhatNeural", label: "Prabhat (IN)" },
];

function idleLevels() {
  return Array.from({ length: BAR_COUNT }, () => 0.12);
}

export default function App() {
  const [status, setStatus] = useState("idle"); // idle | listening | thinking | speaking | error
  const [health, setHealth] = useState({ ready: false, chunks: 0, model: "", error: null });
  const [voices, setVoices] = useState(DEFAULT_VOICES);
  const [voice, setVoice] = useState("en-US-AriaNeural");
  const [mode, setMode] = useState("tap"); // tap is friendlier on trackpads; hold works too
  const [chirpEnabled, setChirpEnabled] = useState(true);
  const [levels, setLevels] = useState(idleLevels);
  const [recordSeconds, setRecordSeconds] = useState(0);
  const [errorMessage, setErrorMessage] = useState("");
  const [lastLatency, setLastLatency] = useState(null);
  const [activeModel, setActiveModel] = useState("");
  const [messages, setMessages] = useState([]);
  const [typedQuestion, setTypedQuestion] = useState("");
  const [selectedSources, setSelectedSources] = useState([]);

  const audioCtxRef = useRef(null);
  const streamRef = useRef(null);
  const processorRef = useRef(null);
  const analyserRef = useRef(null);
  const pcmChunksRef = useRef([]);
  const sampleRateRef = useRef(44100);
  const rafRef = useRef(null);
  const timerRef = useRef(null);
  const recordStartRef = useRef(0);
  const abortRef = useRef(null);
  const playerRef = useRef(null);
  const logEndRef = useRef(null);
  const statusRef = useRef(status);

  useEffect(() => {
    statusRef.current = status;
  }, [status]);

  // Auto-scroll conversation log
  useEffect(() => {
    logEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  // Check backend health on load
  useEffect(() => {
    let active = true;
    const loadHealth = async () => {
      try {
        const res = await fetch("/api/health");
        const data = await res.json();
        if (!active) return;
        setHealth(data);
        if (data.voices?.length) setVoices(data.voices);
        if (data.model) setActiveModel(data.model);
        if (!data.ready && data.error) {
          setErrorMessage(data.error);
          setStatus("error");
        }
      } catch {
        if (!active) return;
        setErrorMessage("Start server.py on port 8000");
        setStatus("error");
      }
    };
    loadHealth();
    return () => {
      active = false;
    };
  }, []);

  // Animate thinking pulse on LCD
  useEffect(() => {
    if (status !== "thinking") return undefined;
    let frame = 0;
    const id = setInterval(() => {
      frame += 0.35;
      setLevels(
        Array.from({ length: BAR_COUNT }, (_, i) => 0.25 + 0.5 * Math.abs(Math.sin(frame + i * 0.4)))
      );
    }, 60);
    return () => clearInterval(id);
  }, [status]);

  const stopVisualizer = useCallback(() => {
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    setLevels(idleLevels());
  }, []);

  const stopPlayback = useCallback(() => {
    if (playerRef.current) {
      playerRef.current.pause();
      playerRef.current.currentTime = 0;
      playerRef.current = null;
    }
    stopVisualizer();
    if (statusRef.current === "speaking") {
      setStatus("idle");
    }
  }, [stopVisualizer]);

  const playAudioBase64 = useCallback(
    (b64, mime = "audio/mpeg") => {
      if (!b64) {
        setStatus("idle");
        return;
      }
      stopPlayback();
      const audio = new Audio(`data:${mime};base64,${b64}`);
      playerRef.current = audio;
      setStatus("speaking");

      // Animated speech cadence bars
      let phase = 0;
      const animate = () => {
        if (!playerRef.current) return;
        phase += 0.24;
        setLevels(
          Array.from(
            { length: BAR_COUNT },
            (_, i) => 0.22 + 0.65 * Math.abs(Math.sin(phase + i * 0.55)) * (0.65 + 0.35 * Math.cos(phase * 0.7 + i))
          )
        );
        rafRef.current = requestAnimationFrame(animate);
      };
      rafRef.current = requestAnimationFrame(animate);

      audio.onended = () => {
        playerRef.current = null;
        stopVisualizer();
        playChirp("roger", chirpEnabled);
        setStatus("idle");
      };
      audio.onerror = () => {
        playerRef.current = null;
        stopVisualizer();
        setStatus("idle");
      };
      audio.play().catch(() => {
        playerRef.current = null;
        stopVisualizer();
        setStatus("idle");
      });
    },
    [chirpEnabled, stopPlayback, stopVisualizer]
  );

  const cleanupMic = useCallback(() => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (processorRef.current) {
      processorRef.current.disconnect();
      processorRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (audioCtxRef.current) {
      audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
    analyserRef.current = null;
    stopVisualizer();
  }, [stopVisualizer]);

  const handleBackendResponse = useCallback(
    (data) => {
      setLastLatency(data.latency);
      setActiveModel(data.models?.llm || activeModel);
      setSelectedSources(data.sources || []);
      setMessages((prev) => [
        ...prev,
        {
          id: `${Date.now()}-q`,
          role: "user",
          text: data.transcript,
        },
        {
          id: `${Date.now()}-a`,
          role: "bot",
          text: data.answer,
          sources: data.sources || [],
          latency: data.latency,
          model: data.models?.llm,
          audioBase64: data.audio_base64,
          audioMime: data.audio_mime || "audio/mpeg",
        },
      ]);

      if (data.audio_base64) {
        playAudioBase64(data.audio_base64, data.audio_mime || "audio/mpeg");
      } else {
        setStatus("idle");
        if (data.tts_error) {
          setErrorMessage("TTS unavailable — text shown");
        }
      }
    },
    [activeModel, playAudioBase64]
  );

  const sendAudioBlob = useCallback(
    async (wavBlob) => {
      setStatus("thinking");
      setErrorMessage("");
      const controller = new AbortController();
      abortRef.current = controller;

      try {
        const form = new FormData();
        form.append("audio", wavBlob, "question.wav");
        form.append("voice", voice);
        form.append("top_k", "5");

        const res = await fetch("/api/voice", {
          method: "POST",
          body: form,
          signal: controller.signal,
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || "Voice request failed.");
        }
        handleBackendResponse(data);
      } catch (err) {
        if (err.name === "AbortError") {
          setStatus("idle");
          return;
        }
        playChirp("error", chirpEnabled);
        setErrorMessage(err.message || "Request failed.");
        setStatus("error");
        setTimeout(() => {
          setStatus((s) => (s === "error" ? "idle" : s));
        }, 3500);
      } finally {
        abortRef.current = null;
      }
    },
    [chirpEnabled, handleBackendResponse, voice]
  );

  const startTalk = useCallback(async () => {
    if (!health.ready || statusRef.current === "listening" || statusRef.current === "thinking") {
      return;
    }
    stopPlayback();
    setErrorMessage("");

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const ctx = new AudioCtx();
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 64;
      const processor = ctx.createScriptProcessor(4096, 1, 1);

      pcmChunksRef.current = [];
      sampleRateRef.current = ctx.sampleRate;
      processor.onaudioprocess = (event) => {
        const inputData = event.inputBuffer.getChannelData(0);
        pcmChunksRef.current.push(new Float32Array(inputData));
      };

      source.connect(analyser);
      analyser.connect(processor);
      processor.connect(ctx.destination);

      audioCtxRef.current = ctx;
      streamRef.current = stream;
      analyserRef.current = analyser;
      processorRef.current = processor;

      playChirp("tx", chirpEnabled);
      setStatus("listening");
      recordStartRef.current = performance.now();
      setRecordSeconds(0);

      timerRef.current = setInterval(() => {
        setRecordSeconds((performance.now() - recordStartRef.current) / 1000);
      }, 100);

      const bins = new Uint8Array(analyser.frequencyBinCount);
      const draw = () => {
        if (!analyserRef.current) return;
        analyserRef.current.getByteFrequencyData(bins);
        const mapped = Array.from({ length: BAR_COUNT }, (_, i) => {
          const idx = Math.min(bins.length - 1, Math.floor((i / BAR_COUNT) * bins.length * 0.7));
          return Math.max(0.12, bins[idx] / 255);
        });
        setLevels(mapped);
        rafRef.current = requestAnimationFrame(draw);
      };
      rafRef.current = requestAnimationFrame(draw);
    } catch {
      playChirp("error", chirpEnabled);
      setErrorMessage("Mic access blocked — allow in browser.");
      setStatus("error");
      setTimeout(() => setStatus((s) => (s === "error" ? "idle" : s)), 3500);
    }
  }, [chirpEnabled, health.ready, stopPlayback]);

  const stopTalk = useCallback(() => {
    if (statusRef.current !== "listening") return;
    const elapsed = (performance.now() - recordStartRef.current) / 1000;
    const chunks = pcmChunksRef.current;
    const rate = sampleRateRef.current;
    cleanupMic();

    if (elapsed < 0.4 || chunks.length === 0) {
      setErrorMessage("Hold slightly longer to record.");
      setStatus("idle");
      return;
    }

    playChirp("roger", chirpEnabled);
    const wavBlob = encodeWav16k(chunks, rate);
    sendAudioBlob(wavBlob);
  }, [chirpEnabled, cleanupMic, sendAudioBlob]);

  const handleCancel = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    stopPlayback();
    setStatus("idle");
  }, [stopPlayback]);

  const handleTextSubmit = async (e) => {
    e.preventDefault();
    const q = typedQuestion.trim();
    if (!q || !health.ready || status === "thinking") return;
    setTypedQuestion("");
    stopPlayback();
    setStatus("thinking");
    setErrorMessage("");
    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const res = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q, voice, top_k: 5, speak: true }),
        signal: controller.signal,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Request failed.");
      handleBackendResponse(data);
    } catch (err) {
      if (err.name === "AbortError") {
        setStatus("idle");
        return;
      }
      playChirp("error", chirpEnabled);
      setErrorMessage(err.message || "Request failed.");
      setStatus("error");
      setTimeout(() => setStatus((s) => (s === "error" ? "idle" : s)), 3500);
    } finally {
      abortRef.current = null;
    }
  };

  // Spacebar PTT shortcut (ignored while typing inside an input/select)
  useEffect(() => {
    const onKeyDown = (e) => {
      if (e.code !== "Space" || e.repeat) return;
      const tag = document.activeElement?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      e.preventDefault();
      if (mode === "hold") {
        startTalk();
      } else if (statusRef.current === "listening") {
        stopTalk();
      } else if (statusRef.current === "speaking") {
        stopPlayback();
      } else if (statusRef.current !== "thinking") {
        startTalk();
      }
    };
    const onKeyUp = (e) => {
      if (e.code !== "Space" || mode !== "hold") return;
      const tag = document.activeElement?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      stopTalk();
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, [mode, startTalk, stopPlayback, stopTalk]);

  return (
    <main className="studio-shell">
      <div className="ambient-glow" />

      <section className="stage">
        <WalkieTalkie
          status={status}
          health={health}
          levels={levels}
          recordSeconds={recordSeconds}
          lastLatency={lastLatency}
          activeModel={activeModel}
          mode={mode}
          setMode={setMode}
          voice={voice}
          setVoice={setVoice}
          voices={voices}
          chirpEnabled={chirpEnabled}
          setChirpEnabled={setChirpEnabled}
          errorMessage={errorMessage}
          onStartTalk={startTalk}
          onStopTalk={stopTalk}
          onStopPlayback={stopPlayback}
          onCancel={handleCancel}
        />

        <aside className="console-panel">
          <header className="console-header">
            <div>
              <h1>Textbook Radio</h1>
              <p>Dive into Deep Learning · Voice RAG Console</p>
            </div>
            <span className={`conn-pill ${health.ready ? "online" : "offline"}`}>
              <span className="dot" />
              {health.ready ? "ONLINE" : "OFFLINE"}
            </span>
          </header>

          {/* Transmission Log */}
          <div className="transcript-feed">
            {messages.length === 0 ? (
              <div className="empty-state">
                <p className="empty-title">No transmissions yet</p>
                <p className="empty-sub">
                  Press <strong>PTT</strong> (or <kbd>Space</kbd>) and ask anything from pages 63–120 — for
                  example: <em>“What is the difference between a vector and a matrix?”</em>
                </p>
              </div>
            ) : (
              messages.map((msg) => (
                <article key={msg.id} className={`msg msg-${msg.role}`}>
                  <div className="msg-head">
                    <span>{msg.role === "user" ? "YOU · TX" : "TUTOR · RX"}</span>
                    {msg.role === "bot" && msg.audioBase64 && (
                      <button
                        type="button"
                        className="replay-btn"
                        onClick={() => playAudioBase64(msg.audioBase64, msg.audioMime)}
                      >
                        Replay
                      </button>
                    )}
                  </div>
                  <p className="msg-text">{msg.text}</p>
                  {msg.sources?.length > 0 && (
                    <button
                      type="button"
                      className="view-sources-link"
                      onClick={() => setSelectedSources(msg.sources)}
                    >
                      Inspect {msg.sources.length} textbook sources
                    </button>
                  )}
                </article>
              ))
            )}
            <div ref={logEndRef} />
          </div>

          {/* Sources Box */}
          {selectedSources.length > 0 && (
            <div className="sources-box">
              <div className="sources-title">RETRIEVED EXCERPTS</div>
              <div className="sources-list">
                {selectedSources.map((src, i) => (
                  <div className="source-chip" key={`${src.page}-${i}`}>
                    <div className="source-chip-top">
                      <span className="source-page">p. {src.page}</span>
                      <span className="source-score">{Math.round(src.similarity * 100)}%</span>
                    </div>
                    <div className="source-sec">{src.section}</div>
                    <div className="source-bar">
                      <span style={{ width: `${Math.max(8, Math.round(src.similarity * 100))}%` }} />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Optional Text Fallback */}
          <form className="text-bar" onSubmit={handleTextSubmit}>
            <input
              type="text"
              value={typedQuestion}
              onChange={(e) => setTypedQuestion(e.target.value)}
              placeholder="Or type a question (speaks reply too)..."
              disabled={!health.ready || status === "thinking"}
            />
            <button type="submit" disabled={!health.ready || status === "thinking" || !typedQuestion.trim()}>
              SEND
            </button>
          </form>
        </aside>
      </section>
    </main>
  );
}
