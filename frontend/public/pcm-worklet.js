// AudioWorklet: capture microphone audio, downsample to 16 kHz mono, emit int16 PCM chunks.
//
// Downsampling happens here rather than by asking the browser for a 16 kHz AudioContext,
// because some browsers (Firefox) refuse to connect a microphone to a context whose sample
// rate differs from the device's. Averaging each output window also acts as a crude low-pass
// filter, which is adequate for speech recognition.

class PcmCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const target = (options.processorOptions && options.processorOptions.targetRate) || 16000;
    this.ratio = sampleRate / target; // `sampleRate` is the context rate, a worklet global
    this.acc = 0;
    this.sum = 0;
    this.count = 0;
    this.out = new Int16Array(Math.round(target * 0.1)); // ~100 ms per message
    this.outLen = 0;

    this.port.onmessage = (event) => {
      if (event.data === "flush") {
        const rest = this.out.slice(0, this.outLen);
        this.outLen = 0;
        this.port.postMessage({ flushed: true, buffer: rest.buffer }, [rest.buffer]);
      }
    };
  }

  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (!channel) return true;

    for (let i = 0; i < channel.length; i++) {
      this.sum += channel[i];
      this.count += 1;
      this.acc += 1;
      if (this.acc >= this.ratio) {
        this.acc -= this.ratio;
        const value = Math.max(-1, Math.min(1, this.sum / this.count));
        this.sum = 0;
        this.count = 0;
        this.out[this.outLen++] = value < 0 ? value * 0x8000 : value * 0x7fff;
        if (this.outLen === this.out.length) {
          const chunk = this.out.slice(0);
          this.port.postMessage(chunk.buffer, [chunk.buffer]);
          this.outLen = 0;
        }
      }
    }
    return true;
  }
}

registerProcessor("pcm-capture", PcmCapture);
