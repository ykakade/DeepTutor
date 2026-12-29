import test from "node:test";
import assert from "node:assert/strict";

import { createPcmEncoder } from "../lib/dictation-pcm";

function encode(
  inputRate: number,
  blocks: Float32Array[],
  frameBytes = 3200,
): { frames: number[]; samples: number[] } {
  const frames: number[] = [];
  const samples: number[] = [];
  const encoder = createPcmEncoder(16_000, frameBytes, (frame) => {
    frames.push(frame.byteLength);
    const view = new DataView(frame);
    for (let at = 0; at < frame.byteLength; at += 2) {
      samples.push(view.getInt16(at, true));
    }
  });
  blocks.forEach((block) => encoder.push(block, inputRate));
  encoder.flush();
  return { frames, samples };
}

function blocksOf(total: number, value: (index: number) => number) {
  const blocks: Float32Array[] = [];
  for (let start = 0; start < total; start += 1024) {
    const length = Math.min(1024, total - start);
    blocks.push(Float32Array.from({ length }, (_, i) => value(start + i)));
  }
  return blocks;
}

test("one second stays one second at common microphone rates", () => {
  for (const rate of [8_000, 16_000, 44_100, 48_000, 96_000]) {
    const { frames, samples } = encode(rate, blocksOf(rate, () => 0.5));
    assert.ok(Math.abs(samples.length - 16_000) <= 1, `${rate}: ${samples.length}`);
    assert.ok(samples.every((sample) => Math.abs(sample - 16_384) <= 1));
    assert.ok(frames.slice(0, -1).every((bytes) => bytes === 3200));
  }
});

test("a voice tone survives the conversion across block edges", () => {
  const rate = 44_100;
  const tone = (time: number) => 0.8 * Math.sin(2 * Math.PI * 300 * time);
  const { samples } = encode(rate, blocksOf(rate, (index) => tone(index / rate)));
  samples.forEach((sample, index) => {
    const expected = tone(index / 16_000 + (1 / 16_000 - 1 / rate) / 2);
    assert.ok(Math.abs(sample / 32_767 - expected) < 0.02, `sample ${index}`);
  });
});

test("loud input is clipped instead of wrapping around", () => {
  const { samples } = encode(16_000, [Float32Array.of(2, -2, 0)]);
  assert.deepEqual(samples, [32_767, -32_767, 0]);
});

test("flush emits the short last frame once", () => {
  assert.deepEqual(encode(16_000, [new Float32Array(5)], 8).frames, [8, 2]);
  assert.deepEqual(encode(16_000, []).frames, []);
});
