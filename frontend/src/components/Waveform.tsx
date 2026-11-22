import { useEffect, useRef } from "react";

interface Props {
  analyser: AnalyserNode | null;
  /** Receives the current RMS level (0..1) every frame, e.g. to drive the orb. */
  onLevel?: (level: number) => void;
}

/** Live microphone waveform drawn from the Web Audio analyser. */
export function Waveform({ analyser, onLevel }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !analyser) return;
    const context = canvas.getContext("2d");
    if (!context) return;

    const samples = new Uint8Array(analyser.fftSize);
    let frame = 0;

    const draw = () => {
      const ratio = window.devicePixelRatio || 1;
      const width = canvas.clientWidth * ratio;
      const height = canvas.clientHeight * ratio;
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }

      analyser.getByteTimeDomainData(samples);
      let energy = 0;
      for (const sample of samples) {
        const value = (sample - 128) / 128;
        energy += value * value;
      }
      onLevel?.(Math.sqrt(energy / samples.length));

      context.clearRect(0, 0, width, height);
      const gradient = context.createLinearGradient(0, 0, width, 0);
      gradient.addColorStop(0, "rgba(34, 211, 238, 0)");
      gradient.addColorStop(0.5, "rgba(34, 211, 238, 1)");
      gradient.addColorStop(1, "rgba(129, 140, 248, 0)");
      context.strokeStyle = gradient;
      context.lineWidth = 2.5 * ratio;
      context.shadowColor = "rgba(34, 211, 238, 0.8)";
      context.shadowBlur = 12 * ratio;
      context.beginPath();
      const step = width / samples.length;
      samples.forEach((sample, index) => {
        const y = height / 2 + ((sample - 128) / 128) * (height / 2) * 1.6;
        if (index === 0) context.moveTo(0, y);
        else context.lineTo(index * step, y);
      });
      context.stroke();
      frame = requestAnimationFrame(draw);
    };

    frame = requestAnimationFrame(draw);
    return () => {
      cancelAnimationFrame(frame);
      onLevel?.(0);
    };
  }, [analyser, onLevel]);

  return <canvas ref={canvasRef} className="waveform" aria-hidden="true" />;
}
