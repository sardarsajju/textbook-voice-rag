const STATUS_LABELS = {
  idle: { tag: "STANDBY", lcd: "READY · CH-01", led: "idle" },
  listening: { tag: "TX · ON AIR", lcd: "TRANSMITTING...", led: "tx" },
  thinking: { tag: "PROCESSING", lcd: "SEARCHING RAG...", led: "think" },
  speaking: { tag: "RX · SPEAKING", lcd: "RECEIVING AUDIO", led: "rx" },
  error: { tag: "SIGNAL ERR", lcd: "CHECK LINK", led: "err" },
};

export default function WalkieTalkie({
  status,
  health,
  levels,
  recordSeconds,
  lastLatency,
  activeModel,
  mode,
  setMode,
  voice,
  setVoice,
  voices,
  chirpEnabled,
  setChirpEnabled,
  errorMessage,
  onStartTalk,
  onStopTalk,
  onStopPlayback,
  onCancel,
}) {
  const meta = STATUS_LABELS[status] || STATUS_LABELS.idle;
  const isBusy = status === "thinking";
  const isListening = status === "listening";
  const isSpeaking = status === "speaking";

  const handlePointerDown = (e) => {
    if (mode !== "hold" || isBusy || isSpeaking) return;
    e.preventDefault();
    onStartTalk();
  };

  const handlePointerUp = () => {
    if (mode !== "hold" || !isListening) return;
    onStopTalk();
  };

  const handleClick = () => {
    if (mode !== "tap") return;
    if (isListening) {
      onStopTalk();
    } else if (isSpeaking) {
      onStopPlayback();
    } else if (!isBusy) {
      onStartTalk();
    }
  };

  return (
    <div className="radio-wrapper">
      {/* Antenna */}
      <div className={`antenna ${isListening ? "antenna-tx" : isSpeaking ? "antenna-rx" : ""}`}>
        <div className="antenna-tip" />
        <div className="antenna-ring" />
        <div className="antenna-base" />
      </div>

      {/* Main Radio Body */}
      <div className={`radio-body status-${status}`}>
        {/* Top Shoulder Strip */}
        <div className="radio-top">
          <div className="brand-badge">
            <span className="brand-mark">D2L</span>
            <span className="brand-sub">RAG-900</span>
          </div>

          <div className="led-cluster">
            <span className={`status-led led-${meta.led}`} />
            <span className="led-label">{meta.tag}</span>
          </div>

          <div className="dial-knob" title="Volume / Channel">
            <span className="dial-notch" />
          </div>
        </div>

        {/* Recessed LCD Screen */}
        <div className="lcd-bezel">
          <div className={`lcd-screen lcd-${meta.led}`}>
            <div className="lcd-scanlines" />

            <div className="lcd-row lcd-top-meta">
              <span>{health.ready ? `CH-01 · ${health.chunks} CHUNKS` : "NO DB LINK"}</span>
              <span className="lcd-model">{activeModel || health.model || "..."}</span>
            </div>

            <div className="lcd-status-line">
              <span className="lcd-main-text">
                {isListening ? `REC ${recordSeconds.toFixed(1)}s` : meta.lcd}
              </span>
              {lastLatency && status === "idle" && (
                <span className="lcd-pill">{lastLatency.total.toFixed(1)}s</span>
              )}
            </div>

            {/* Live Audio Waveform */}
            <div className="waveform" aria-hidden="true">
              {levels.map((val, idx) => (
                <span
                  key={idx}
                  className={`wave-bar ${isListening ? "bar-tx" : isSpeaking ? "bar-rx" : isBusy ? "bar-think" : ""}`}
                  style={{ height: `${Math.max(12, Math.round(val * 100))}%` }}
                />
              ))}
            </div>

            <div className="lcd-row lcd-bottom-meta">
              {errorMessage ? (
                <span className="lcd-err-msg">{errorMessage}</span>
              ) : lastLatency ? (
                <span>
                  STT {lastLatency.stt.toFixed(1)}s · RAG {lastLatency.retrieve.toFixed(1)}s · LLM{" "}
                  {lastLatency.llm.toFixed(1)}s · TTS {lastLatency.tts.toFixed(1)}s
                </span>
              ) : (
                <span>
                  {mode === "hold" ? "HOLD PTT OR SPACE TO TALK" : "TAP PTT OR SPACE TO TALK"}
                </span>
              )}
            </div>
          </div>
        </div>

        {/* Speaker Grille */}
        <div className={`speaker-grille ${isSpeaking ? "grille-active" : ""}`}>
          {Array.from({ length: 6 }).map((_, row) => (
            <div className="grille-row" key={row}>
              {Array.from({ length: 13 }).map((__, col) => (
                <span className="grille-hole" key={col} />
              ))}
            </div>
          ))}
        </div>

        {/* PTT Main Control Deck */}
        <div className="ptt-deck">
          <button
            type="button"
            className={`ptt-button ${isListening ? "ptt-active" : ""} ${isBusy ? "ptt-busy" : ""}`}
            onPointerDown={handlePointerDown}
            onPointerUp={handlePointerUp}
            onPointerLeave={handlePointerUp}
            onPointerCancel={handlePointerUp}
            onClick={handleClick}
            disabled={!health.ready || isBusy}
            aria-label={isListening ? "Stop talking" : "Push to talk"}
          >
            <span className="ptt-grip" />
            <span className="ptt-label">
              {isListening
                ? mode === "hold"
                  ? "RELEASE TO SEND"
                  : "TAP TO SEND"
                : isBusy
                  ? "THINKING..."
                  : isSpeaking
                    ? "TAP TO STOP"
                    : mode === "hold"
                      ? "HOLD TO TALK"
                      : "PUSH TO TALK"}
            </span>
            <span className="ptt-sub">PTT · SPACE</span>
          </button>

          {(isSpeaking || isBusy) && (
            <button
              type="button"
              className="interrupt-btn"
              onClick={isSpeaking ? onStopPlayback : onCancel}
            >
              {isSpeaking ? "STOP AUDIO" : "CANCEL"}
            </button>
          )}
        </div>

        {/* Bottom Hardware Controls */}
        <div className="radio-controls">
          <div className="control-group">
            <label className="ctrl-label" htmlFor="voice-select">
              VOICE
            </label>
            <select
              id="voice-select"
              className="ctrl-select"
              value={voice}
              onChange={(e) => setVoice(e.target.value)}
            >
              {voices.map((v) => (
                <option key={v.id} value={v.id}>
                  {v.label}
                </option>
              ))}
            </select>
          </div>

          <div className="control-buttons">
            <button
              type="button"
              className={`mini-toggle ${mode === "hold" ? "on" : ""}`}
              onClick={() => setMode(mode === "hold" ? "tap" : "hold")}
              title="Switch between Hold-to-Talk and Tap-to-Talk"
            >
              {mode === "hold" ? "HOLD" : "TAP"}
            </button>
            <button
              type="button"
              className={`mini-toggle ${chirpEnabled ? "on" : ""}`}
              onClick={() => setChirpEnabled((v) => !v)}
              title="Toggle walkie-talkie chirp sound"
            >
              {chirpEnabled ? "BEEP ON" : "MUTE"}
            </button>
          </div>
        </div>

        {/* Corner Screws */}
        <span className="screw screw-tl" />
        <span className="screw screw-tr" />
        <span className="screw screw-bl" />
        <span className="screw screw-br" />
      </div>
    </div>
  );
}
