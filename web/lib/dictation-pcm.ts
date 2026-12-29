export interface PcmEncoder {
  push: (samples: Float32Array, inputRate: number) => void;
  /** Emits the last, possibly shorter, frame. */
  flush: () => void;
}

/**
 * Turns microphone samples into little-endian PCM16 frames at `outputRate`.
 * Every output sample is the average of the input time it covers, which keeps
 * 44.1 kHz input in step and damps what the lower rate cannot carry.
 */
export function createPcmEncoder(
  outputRate: number,
  frameBytes: number,
  onFrame: (frame: ArrayBuffer) => void,
): PcmEncoder {
  let view = new DataView(new ArrayBuffer(frameBytes));
  let bytes = 0;
  let sum = 0;
  let covered = 0;

  const emit = (value: number) => {
    const clamped = Math.max(-1, Math.min(1, value));
    view.setInt16(bytes, Math.round(clamped * 32767), true);
    bytes += 2;
    if (bytes === frameBytes) {
      onFrame(view.buffer as ArrayBuffer);
      view = new DataView(new ArrayBuffer(frameBytes));
      bytes = 0;
    }
  };

  return {
    push: (samples, inputRate) => {
      // Measured in output samples: one input sample covers this much of one.
      const width = outputRate / inputRate;
      for (const sample of samples) {
        let left = width;
        while (covered + left >= 1 - 1e-9) {
          const part = 1 - covered;
          emit(sum + sample * part);
          left -= part;
          sum = 0;
          covered = 0;
        }
        if (left > 1e-9) {
          sum += sample * left;
          covered += left;
        }
      }
    },
    flush: () => {
      if (bytes) onFrame((view.buffer as ArrayBuffer).slice(0, bytes));
      view = new DataView(new ArrayBuffer(frameBytes));
      bytes = 0;
      sum = 0;
      covered = 0;
    },
  };
}
