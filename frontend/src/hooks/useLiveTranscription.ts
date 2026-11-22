import { useCallback, useEffect, useRef, useState } from "react";

import { liveTranscriptionUrl } from "../api";

export type LiveState = "idle" | "connecting" | "listening" | "finalizing" | "error";

interface Session {
  socket: WebSocket;
  stream: MediaStream;
  context: AudioContext;
  node: AudioWorkletNode;
}

/**
 * Streams microphone audio to /ws/transcribe and exposes live partial captions.
 *
 * Audio flows mic -> AudioWorklet (downsample to 16 kHz int16) -> WebSocket. Partial text comes
 * from the server's fast preview model; the final transcript, returned by `stop()`, comes from
 * the main ASR model and is the one that gets searched.
 */
export function useLiveTranscription() {
  const [state, setState] = useState<LiveState>("idle");
  const [partial, setPartial] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [analyser, setAnalyser] = useState<AnalyserNode | null>(null);
  const session = useRef<Session | null>(null);
  const finalResolver = useRef<((text: string) => void) | null>(null);

  const teardown = useCallback(() => {
    const current = session.current;
    session.current = null;
    if (!current) return;
    current.stream.getTracks().forEach((track) => track.stop());
    current.node.port.onmessage = null;
    current.node.disconnect();
    void current.context.close().catch(() => undefined);
    if (current.socket.readyState <= WebSocket.OPEN) current.socket.close();
    setAnalyser(null);
  }, []);

  useEffect(() => teardown, [teardown]);

  const start = useCallback(async () => {
    if (session.current) return;
    setError(null);
    setPartial("");
    setState("connecting");

    let stream: MediaStream | null = null;
    let context: AudioContext | null = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
      });
      const socket = await openSocket();

      context = new AudioContext();
      await context.audioWorklet.addModule(`${import.meta.env.BASE_URL}pcm-worklet.js`);
      const source = context.createMediaStreamSource(stream);
      const meter = context.createAnalyser();
      meter.fftSize = 1024;
      const node = new AudioWorkletNode(context, "pcm-capture", {
        processorOptions: { targetRate: 16000 },
      });
      // Some browsers only pull a worklet that reaches the destination; route it through a
      // muted gain so nothing is played back.
      const mute = context.createGain();
      mute.gain.value = 0;
      source.connect(meter);
      source.connect(node);
      node.connect(mute).connect(context.destination);

      node.port.onmessage = (event: MessageEvent) => {
        const data = event.data;
        if (data && data.flushed) {
          if (data.buffer.byteLength && socket.readyState === WebSocket.OPEN) socket.send(data.buffer);
          if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: "stop" }));
          return;
        }
        if (socket.readyState === WebSocket.OPEN) socket.send(data);
      };

      socket.onmessage = (event: MessageEvent) => {
        const message = JSON.parse(event.data as string);
        if (message.type === "partial") setPartial(message.text);
        else if (message.type === "final") {
          setPartial(message.text);
          finalResolver.current?.(message.text);
          finalResolver.current = null;
          teardown();
          setState("idle");
        } else if (message.type === "error") {
          setError(message.message);
          finalResolver.current?.("");
          finalResolver.current = null;
          teardown();
          setState("error");
        }
      };
      socket.onclose = () => {
        if (finalResolver.current) {
          finalResolver.current("");
          finalResolver.current = null;
        }
      };

      session.current = { socket, stream, context, node };
      setAnalyser(meter);
      setState("listening");
    } catch (failure) {
      stream?.getTracks().forEach((track) => track.stop());
      void context?.close().catch(() => undefined);
      setError(describe(failure));
      setState("error");
    }
  }, [teardown]);

  /** Stop recording and resolve with the final transcript ("" if nothing was heard). */
  const stop = useCallback((): Promise<string> => {
    const current = session.current;
    if (!current) return Promise.resolve("");
    setState("finalizing");
    current.stream.getTracks().forEach((track) => track.stop());
    return new Promise((resolve) => {
      finalResolver.current = resolve;
      current.node.port.postMessage("flush");
    });
  }, []);

  const cancel = useCallback(() => {
    const current = session.current;
    if (current && current.socket.readyState === WebSocket.OPEN) {
      current.socket.send(JSON.stringify({ type: "cancel" }));
    }
    finalResolver.current = null;
    teardown();
    setPartial("");
    setState("idle");
  }, [teardown]);

  return { state, partial, error, analyser, start, stop, cancel };
}

function openSocket(): Promise<WebSocket> {
  return new Promise((resolve, reject) => {
    const socket = new WebSocket(liveTranscriptionUrl());
    socket.binaryType = "arraybuffer";
    const timer = window.setTimeout(() => {
      socket.close();
      reject(new Error("The transcription service did not respond"));
    }, 15000);
    socket.onmessage = (event) => {
      window.clearTimeout(timer);
      const message = JSON.parse(event.data as string);
      if (message.type === "ready") resolve(socket);
      else {
        socket.close();
        reject(new Error(message.message ?? "Live transcription is unavailable"));
      }
    };
    socket.onerror = () => {
      window.clearTimeout(timer);
      reject(new Error("Can't connect to live transcription"));
    };
  });
}

function describe(failure: unknown): string {
  if (failure instanceof DOMException && failure.name === "NotAllowedError") {
    return "Microphone permission was denied";
  }
  if (failure instanceof DOMException && failure.name === "NotFoundError") {
    return "No microphone was found";
  }
  return failure instanceof Error ? failure.message : "Microphone error";
}
