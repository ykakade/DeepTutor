import { wsUrl } from "@/lib/api";
import { createPcmEncoder } from "@/lib/dictation-pcm";

const SAMPLE_RATE = 16_000;
/** 100 ms of 16-bit audio per frame. */
const FRAME_BYTES = SAMPLE_RATE / 5;
/** Audio held while the server connects; beyond this the upload takes over. */
const MAX_WAITING_FRAMES = 300;
const FINISH_TIMEOUT_MS = 30_000;

// Loaded from a blob so the capture code needs no separately served file.
const CAPTURE_WORKLET = `
registerProcessor("dictation-capture", class extends AudioWorkletProcessor {
  constructor() {
    super();
    this.block = new Float32Array(1024);
    this.used = 0;
  }
  process([input]) {
    const samples = input[0];
    if (!samples) return true;
    for (const sample of samples) {
      this.block[this.used++] = sample;
      if (this.used === this.block.length) {
        this.port.postMessage(this.block);
        this.used = 0;
      }
    }
    return true;
  }
});`;

export interface LiveDictation {
  /** Ends the audio. `null` means the recording has to be uploaded instead. */
  finish: () => Promise<string | null>;
  cancel: () => void;
}

/**
 * Transcribes a microphone stream while it is being recorded. `onPartial`
 * receives the whole transcript so far, or "" once it no longer applies.
 * Failures never throw: they make `finish` resolve to `null`.
 */
export function startLiveDictation(
  stream: MediaStream,
  onPartial: (text: string) => void,
): LiveDictation {
  let ready = false;
  let finishing = false;
  let settled = false;
  let captured = false;
  let context: AudioContext | undefined;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let waiting: ArrayBuffer[] = [];
  let resolveResult: (text: string | null) => void = () => {};
  const result = new Promise<string | null>((resolve) => {
    resolveResult = resolve;
  });
  const socket = new WebSocket(wsUrl("/ws/voice/stt"));

  const stopCapture = () => {
    void context?.close().catch(() => {});
    context = undefined;
  };

  const settle = (text: string | null) => {
    if (settled) return;
    settled = true;
    clearTimeout(timer);
    waiting = [];
    stopCapture();
    socket.close();
    onPartial("");
    resolveResult(text);
  };

  const encoder = createPcmEncoder(SAMPLE_RATE, FRAME_BYTES, (frame) => {
    if (settled) return;
    captured = true;
    if (ready) socket.send(frame);
    else if (waiting.push(frame) > MAX_WAITING_FRAMES) settle(null);
  });

  socket.onmessage = (message) => {
    if (settled) return;
    let event: { type?: string; text?: string };
    try {
      event = JSON.parse(String(message.data));
    } catch {
      return;
    }
    if (event.type === "ready") {
      ready = true;
      waiting.forEach((frame) => socket.send(frame));
      waiting = [];
      if (finishing) socket.send("stop");
    } else if (event.type === "partial") {
      onPartial(event.text ?? "");
    } else if (event.type === "final") {
      settle((event.text ?? "").trim());
    } else {
      settle(null);
    }
  };
  socket.onerror = () => settle(null);
  socket.onclose = () => settle(null);

  const capture = async () => {
    const audio = new AudioContext();
    context = audio;
    const worklet = URL.createObjectURL(
      new Blob([CAPTURE_WORKLET], { type: "text/javascript" }),
    );
    try {
      await audio.audioWorklet.addModule(worklet);
    } finally {
      URL.revokeObjectURL(worklet);
    }
    if (settled || finishing) return;
    const node = new AudioWorkletNode(audio, "dictation-capture", {
      channelCount: 1,
      channelCountMode: "explicit",
    });
    node.port.onmessage = (block: MessageEvent<Float32Array>) => {
      if (!finishing) encoder.push(block.data, audio.sampleRate);
    };
    // The node is silent, but only nodes that reach the output are processed.
    audio.createMediaStreamSource(stream).connect(node).connect(audio.destination);
    await audio.resume();
  };
  capture().catch(() => settle(null));

  return {
    finish: () => {
      if (!finishing && !settled) {
        encoder.flush();
        finishing = true;
        stopCapture();
        // Stopped before capture began: only the recording has the audio.
        if (!captured) settle(null);
        if (settled) return result;
        if (ready) socket.send("stop");
        timer = setTimeout(() => settle(null), FINISH_TIMEOUT_MS);
      }
      return result;
    },
    cancel: () => settle(null),
  };
}
