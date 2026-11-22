import { motion } from "framer-motion";

export type OrbState = "idle" | "listening" | "thinking" | "speaking" | "error";

const LABELS: Record<OrbState, string> = {
  idle: "Jarvis is ready",
  listening: "Jarvis is listening",
  thinking: "Jarvis is thinking",
  speaking: "Jarvis is speaking",
  error: "Jarvis hit a problem",
};

interface Props {
  state: OrbState;
  /** Microphone level 0..1 — the core swells with your voice while listening. */
  level?: number;
}

export function JarvisOrb({ state, level = 0 }: Props) {
  const voice = state === "listening" ? Math.min(1, level * 3) : 0;
  const ringSpeed = state === "thinking" ? 2.2 : state === "listening" ? 6 : 14;

  return (
    <div className={`orb orb--${state}`} role="img" aria-label={LABELS[state]}>
      <motion.div
        className="orb__halo"
        animate={{
          scale: state === "speaking" ? [1, 1.18, 1] : state === "idle" ? [1, 1.06, 1] : 1 + voice * 0.3,
          opacity: state === "error" ? 0.35 : [0.55, 0.85, 0.55],
        }}
        transition={{
          duration: state === "speaking" ? 0.9 : 3.2,
          repeat: state === "listening" ? 0 : Infinity,
          ease: "easeInOut",
        }}
      />

      <motion.svg
        className="orb__rings"
        viewBox="0 0 200 200"
        animate={{ rotate: 360 }}
        transition={{ duration: ringSpeed, repeat: Infinity, ease: "linear" }}
      >
        <circle cx="100" cy="100" r="92" className="orb__ring orb__ring--outer" />
        <circle cx="100" cy="100" r="80" className="orb__ring orb__ring--dashed" />
      </motion.svg>
      <motion.svg
        className="orb__rings"
        viewBox="0 0 200 200"
        animate={{ rotate: -360 }}
        transition={{ duration: ringSpeed * 1.6, repeat: Infinity, ease: "linear" }}
      >
        <circle cx="100" cy="100" r="68" className="orb__ring orb__ring--arc" />
      </motion.svg>

      <motion.div
        className="orb__core"
        animate={{
          scale:
            state === "listening"
              ? 0.92 + voice * 0.35
              : state === "thinking"
                ? [0.94, 1.02, 0.94]
                : state === "speaking"
                  ? [1, 1.08, 0.97, 1.05, 1]
                  : [0.97, 1, 0.97],
        }}
        transition={
          state === "listening"
            ? { type: "spring", stiffness: 300, damping: 18 }
            : { duration: state === "speaking" ? 0.8 : 2.4, repeat: Infinity, ease: "easeInOut" }
        }
      >
        <span className="orb__glyph">J</span>
      </motion.div>
    </div>
  );
}
