import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useVoiceRecorder } from "@/hooks/useVoiceRecorder";

const upload = vi.hoisted(() => vi.fn());
vi.mock("@/lib/api", () => ({
  apiFetch: upload,
  apiUrl: (path: string) => path,
  wsUrl: (path: string) => path,
}));

class FakeSocket {
  static last: FakeSocket;
  sent: unknown[] = [];
  closed = false;
  onmessage?: (event: { data: string }) => void;
  onerror?: () => void;
  onclose?: () => void;
  constructor(readonly url: string) {
    FakeSocket.last = this;
  }
  send(data: unknown) {
    this.sent.push(data);
  }
  close() {
    this.closed = true;
  }
  receive(event: object) {
    act(() => this.onmessage?.({ data: JSON.stringify(event) }));
  }
}

class FakeRecorder {
  state = "inactive";
  mimeType = "audio/webm;codecs=opus";
  ondataavailable?: (event: { data: Blob }) => void;
  onstop?: () => void;
  start() {
    this.state = "recording";
  }
  stop() {
    this.state = "inactive";
    this.ondataavailable?.({ data: new Blob(["clip"]) });
    this.onstop?.();
  }
}

class FakeWorkletNode {
  static last?: FakeWorkletNode;
  port: { onmessage?: (event: { data: Float32Array }) => void } = {};
  constructor() {
    FakeWorkletNode.last = this;
  }
  connect() {}
  /** 100 ms of sound: exactly one frame. */
  speak() {
    this.port.onmessage?.({ data: new Float32Array(1600).fill(0.1) });
  }
}

class FakeAudioContext {
  sampleRate = 16_000;
  destination = {};
  audioWorklet = { addModule: async () => {} };
  createMediaStreamSource = () => ({ connect: (node: unknown) => node });
  resume = async () => {};
  close = async () => {};
}

const stopTrack = vi.fn();

beforeEach(() => {
  FakeWorkletNode.last = undefined;
  upload.mockResolvedValue(Response.json({ text: "uploaded words" }));
  vi.stubGlobal("WebSocket", FakeSocket);
  vi.stubGlobal("MediaRecorder", FakeRecorder);
  vi.stubGlobal("AudioContext", FakeAudioContext);
  vi.stubGlobal("AudioWorkletNode", FakeWorkletNode);
  URL.createObjectURL = () => "blob:capture";
  URL.revokeObjectURL = () => {};
  Object.defineProperty(navigator, "mediaDevices", {
    configurable: true,
    value: {
      getUserMedia: async () => ({ getTracks: () => [{ stop: stopTrack }] }),
    },
  });
});

afterEach(() => {
  vi.unstubAllGlobals();
  Reflect.deleteProperty(navigator, "mediaDevices");
});

async function record() {
  const onTranscript = vi.fn();
  const hook = renderHook(() => useVoiceRecorder(onTranscript));
  await act(() => hook.result.current.start());
  await waitFor(() => expect(FakeWorkletNode.last?.port.onmessage).toBeDefined());
  expect(hook.result.current.state).toBe("recording");
  return { ...hook, onTranscript, socket: FakeSocket.last, mic: FakeWorkletNode.last! };
}

describe("live dictation", () => {
  it("shows words while recording and inserts the final text once", async () => {
    const { result, onTranscript, socket, mic } = await record();
    expect(socket.url).toBe("/ws/voice/stt");

    mic.speak();
    expect(socket.sent).toEqual([]);
    socket.receive({ type: "ready", sample_rate: 16000 });
    mic.speak();
    expect(socket.sent.map((frame) => (frame as ArrayBuffer).byteLength)).toEqual([3200, 3200]);

    socket.receive({ type: "partial", text: "今天" });
    expect(result.current.partial).toBe("今天");
    socket.receive({ type: "partial", text: "今天天气" });
    expect(result.current.partial).toBe("今天天气");
    expect(onTranscript).not.toHaveBeenCalled();

    act(() => result.current.stop());
    expect(result.current.state).toBe("transcribing");
    expect(socket.sent.at(-1)).toBe("stop");
    socket.receive({ type: "final", text: "今天天气如何" });

    await waitFor(() => expect(result.current.state).toBe("idle"));
    expect(onTranscript.mock.calls).toEqual([["今天天气如何"]]);
    expect(result.current.partial).toBe("");
    expect(upload).not.toHaveBeenCalled();
  });

  it.each([
    ["the model cannot stream", (s: FakeSocket) => s.receive({ type: "unsupported" })],
    ["the provider fails", (s: FakeSocket) => s.receive({ type: "error", detail: "x" })],
    ["the connection drops", (s: FakeSocket) => act(() => s.onclose?.())],
  ])("uploads the recording when %s", async (_case, fail) => {
    const { result, onTranscript, socket, mic } = await record();
    mic.speak();
    socket.receive({ type: "ready" });
    socket.receive({ type: "partial", text: "half a sen" });
    fail(socket);
    expect(result.current.partial).toBe("");
    expect(result.current.state).toBe("recording");

    act(() => result.current.stop());
    await waitFor(() => expect(onTranscript.mock.calls).toEqual([["uploaded words"]]));
    expect(upload).toHaveBeenCalledTimes(1);
    expect(result.current.error).toBeNull();
  });

  it("uploads a clip that ended before live capture heard anything", async () => {
    const { result, onTranscript, socket } = await record();
    socket.receive({ type: "ready" });
    act(() => result.current.stop());
    await waitFor(() => expect(onTranscript.mock.calls).toEqual([["uploaded words"]]));
    expect(socket.sent).toEqual([]);
  });

  it("uploads when the final text never comes", async () => {
    const { result, onTranscript, socket, mic } = await record();
    socket.receive({ type: "ready" });
    mic.speak();
    vi.useFakeTimers();
    try {
      act(() => result.current.stop());
      await act(() => vi.advanceTimersByTimeAsync(30_000));
    } finally {
      vi.useRealTimers();
    }
    await waitFor(() => expect(onTranscript.mock.calls).toEqual([["uploaded words"]]));
  });

  it("still records in a browser without audio worklets", async () => {
    vi.stubGlobal("AudioContext", undefined);
    const onTranscript = vi.fn();
    const { result } = renderHook(() => useVoiceRecorder(onTranscript));
    await act(() => result.current.start());
    act(() => result.current.stop());
    await waitFor(() => expect(onTranscript.mock.calls).toEqual([["uploaded words"]]));
  });

  it("discards the recording when the composer goes away", async () => {
    const { unmount, onTranscript, socket, mic } = await record();
    socket.receive({ type: "ready" });
    mic.speak();
    unmount();
    await act(async () => {});
    expect(socket.closed).toBe(true);
    expect(stopTrack).toHaveBeenCalled();
    expect(upload).not.toHaveBeenCalled();
    expect(onTranscript).not.toHaveBeenCalled();
  });
});
