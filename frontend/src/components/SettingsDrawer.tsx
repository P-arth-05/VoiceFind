import { AnimatePresence, motion } from "framer-motion";

import { CONDITION_LABELS, type Condition, type Filters, type Status } from "../api";

export interface Settings {
  condition: Condition | undefined;
  k: number;
  filters: Filters;
  autoSearch: boolean;
  autoSpeak: boolean;
}

interface Props {
  open: boolean;
  status: Status | null;
  settings: Settings;
  reindexing: boolean;
  onChange: (settings: Settings) => void;
  onReindex: () => void;
  onClose: () => void;
}

const CAPABILITY_LABELS: Record<string, string> = {
  dense_retrieval: "Semantic search",
  reranking: "Reranking",
  voice_queries: "Voice queries",
  live_transcription: "Live transcription",
  answer_generation: "Jarvis answers",
  spoken_answers: "Spoken answers",
};

export function SettingsDrawer({ open, status, settings, reindexing, onChange, onReindex, onClose }: Props) {
  const set = (patch: Partial<Settings>) => onChange({ ...settings, ...patch });
  const setFilter = (key: keyof Filters, value: string) => {
    const filters = { ...settings.filters, [key]: value || undefined };
    (Object.keys(filters) as (keyof Filters)[]).forEach((name) => filters[name] === undefined && delete filters[name]);
    set({ filters });
  };

  return (
    <AnimatePresence>
      {open && (
        <>
          <motion.div className="scrim" onClick={onClose} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} />
          <motion.aside
            className="drawer"
            aria-label="Settings"
            initial={{ x: "100%" }}
            animate={{ x: 0 }}
            exit={{ x: "100%" }}
            transition={{ type: "spring", stiffness: 300, damping: 32 }}
          >
            <header className="drawer__head">
              <h2>Settings</h2>
              <button type="button" className="icon-button" onClick={onClose} aria-label="Close settings">
                ✕
              </button>
            </header>

            <label className="field">
              <span>Retrieval method</span>
              <select
                value={settings.condition ?? ""}
                onChange={(event) => set({ condition: (event.target.value || undefined) as Condition | undefined })}
              >
                <option value="">Best available</option>
                {status?.available_conditions.map((condition) => (
                  <option key={condition} value={condition}>
                    {CONDITION_LABELS[condition]}
                  </option>
                ))}
              </select>
            </label>

            <label className="field">
              <span>Results to show: {settings.k}</span>
              <input type="range" min={3} max={20} value={settings.k} onChange={(event) => set({ k: Number(event.target.value) })} />
            </label>

            <fieldset className="field-group">
              <legend>Filters (off unless set)</legend>
              <label className="field">
                <span>File type</span>
                <select value={settings.filters.file_type ?? ""} onChange={(event) => setFilter("file_type", event.target.value)}>
                  <option value="">Any</option>
                  <option value="pdf">PDF</option>
                  <option value="docx">Word</option>
                  <option value="pptx">PowerPoint</option>
                  <option value="txt">Text</option>
                </select>
              </label>
              <label className="field">
                <span>Filename contains or glob</span>
                <input
                  value={settings.filters.filename_pattern ?? ""}
                  placeholder="e.g. resume*"
                  onChange={(event) => setFilter("filename_pattern", event.target.value)}
                />
              </label>
              <label className="field">
                <span>Folder</span>
                <input
                  value={settings.filters.folder_prefix ?? ""}
                  placeholder="e.g. D:/Notes/os"
                  onChange={(event) => setFilter("folder_prefix", event.target.value)}
                />
              </label>
            </fieldset>

            <label className="toggle">
              <input type="checkbox" checked={settings.autoSearch} onChange={(event) => set({ autoSearch: event.target.checked })} />
              <span>Search as soon as I stop speaking</span>
            </label>
            <label className="toggle">
              <input
                type="checkbox"
                checked={settings.autoSpeak}
                disabled={!status?.capabilities.spoken_answers}
                onChange={(event) => set({ autoSpeak: event.target.checked })}
              />
              <span>Read answers aloud automatically</span>
            </label>

            <section className="drawer__status">
              <h3>System</h3>
              {status ? (
                <>
                  <p>
                    {status.documents} documents · {status.chunks} passages
                  </p>
                  <ul className="capabilities">
                    {Object.entries(status.capabilities).map(([name, on]) => (
                      <li key={name} className={on ? "on" : "off"}>
                        <span className="dot" />
                        {CAPABILITY_LABELS[name] ?? name}
                      </li>
                    ))}
                  </ul>
                </>
              ) : (
                <p>Not connected</p>
              )}
              <button type="button" className="secondary" onClick={onReindex} disabled={reindexing || !status}>
                {reindexing ? "Re-indexing…" : "Re-index documents"}
              </button>
            </section>
          </motion.aside>
        </>
      )}
    </AnimatePresence>
  );
}
