"use client";

import { useEffect, useMemo, useState, useCallback, useRef } from "react";
import { pollResult } from "@/lib/poll";
import type {
  JobStatus,
  PredictionResult,
  GoPrediction,
  EcPrediction,
  ErrorResponse,
} from "@/lib/types";
import { fetchGoTermInfo, type GoTermInfo, normalizeGoId } from "@/lib/go";
import { validateSequenceInput } from "@/lib/sequence";

// Example protein sequence for demo
const EXAMPLE_SEQUENCE = `VRDAYIAKPENCVYECGITQDCNKLCTENGAESGYCQWGGKYGNACWCIKLPDSVPIRVPGKCQ`;

const GO_SCORE_CUTOFF: Record<string, number> = { MF: 0.55, BP: 0.40, CC: 0.50 };
const EC_SCORE_CUTOFF = 0.7;
const GO_MAX_DISPLAY = 1000;
const EC_MAX_DISPLAY = 1000;
const GO_NAMESPACES: GoNamespace[] = ["MF", "BP", "CC"];

type GoNamespace = "MF" | "BP" | "CC";
type TaskTab = GoNamespace | "EC" | "Stability";
type GoTaskParam = "mf" | "bp" | "cc" | "all";

export default function HomePage() {
  const [sequence, setSequence] = useState("");
  const [status, setStatus] = useState<JobStatus>("idle");
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [inputWarning, setInputWarning] = useState<string | null>(null);

  const [activeTab, setActiveTab] = useState<TaskTab>("MF");
  const [runAllGo, setRunAllGo] = useState<boolean>(false);
  const [lastGoTab, setLastGoTab] = useState<GoNamespace>("MF");
  // Snapshot of what produced the currently displayed results.
  // (So switching tabs changes the NEXT run selection, not the current display.)
  const [displayTask, setDisplayTask] = useState<"go" | "ec" | "regression" | null>(null);
  const [displayGoTask, setDisplayGoTask] = useState<GoTaskParam | null>(null);
  const [selectedGoId, setSelectedGoId] = useState<string | null>(null);
  const [goInfoById, setGoInfoById] = useState<Record<string, GoTermInfo>>({});
  const [goInfoErrors, setGoInfoErrors] = useState<Record<string, true>>({});

  const abortControllerRef = useRef<AbortController | null>(null);
  const moreMenuRef = useRef<HTMLDivElement | null>(null);
  const [moreOpen, setMoreOpen] = useState(false);
  const infoRef = useRef<HTMLDivElement | null>(null);
  const [infoOpen, setInfoOpen] = useState(false);

  const handleSubmit = useCallback(async () => {
    // Reset state
    setError(null);
    setResult(null);
    setStatus("submitting");

    // Cancel any previous request
    abortControllerRef.current?.abort();
    abortControllerRef.current = new AbortController();

    try {
      const task: "go" | "ec" | "regression" =
        activeTab === "EC" ? "ec" : activeTab === "Stability" ? "regression" : "go";
      const go_task: GoTaskParam = runAllGo
        ? "all"
        : activeTab === "MF" || activeTab === "BP" || activeTab === "CC"
          ? (activeTab.toLowerCase() as GoTaskParam)
          : "mf";

      setDisplayTask(task);
      setDisplayGoTask(task === "go" ? go_task : null);
      const payload =
        task === "go"
          ? { sequence, task, go_task }
          : { sequence, task };

      // Submit sequence
      const submitRes = await fetch("/api/submit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: abortControllerRef.current.signal,
      });

      const submitData = await submitRes.json();

      if (!submitRes.ok) {
        const errData = submitData as ErrorResponse;
        throw new Error(errData.error || "Failed to submit sequence");
      }

      // Poll for results
      setStatus("pending");
      const predictionResult = await pollResult(submitData.call_id, {
        onPending: () => setStatus("pending"),
        signal: abortControllerRef.current.signal,
      });

      setResult(predictionResult);
      setStatus("done");
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") {
        setStatus("idle");
        return;
      }
      setError(err instanceof Error ? err.message : "Unknown error occurred");
      setStatus("error");
    }
  }, [sequence, runAllGo, activeTab]);

  const handleCancel = useCallback(() => {
    abortControllerRef.current?.abort();
    setStatus("idle");
  }, []);

  const handleLoadExample = useCallback(() => {
    setSequence(EXAMPLE_SEQUENCE);
    setResult(null);
    setError(null);
    setInputWarning(null);
  }, []);

  const handleClear = useCallback(() => {
    setSequence("");
    setResult(null);
    setError(null);
    setStatus("idle");
    setInputWarning(null);
    setDisplayTask(null);
    setDisplayGoTask(null);
    setSelectedGoId(null);
  }, []);

  const isRunning = status === "submitting" || status === "pending";
  const inputValidation = useMemo(() => validateSequenceInput(sequence), [sequence]);
  const sequenceLength = inputValidation.normalizedLength;
  const canSubmit = sequenceLength > 0 && inputValidation.ok && !isRunning;

  useEffect(() => {
    if (isRunning) setMoreOpen(false);
  }, [isRunning]);

  useEffect(() => {
    if (activeTab === "MF" || activeTab === "BP" || activeTab === "CC") {
      setLastGoTab(activeTab);
    }
  }, [activeTab]);

  // Keep tasks mutually exclusive: leaving GO clears the "All GO" mode.
  useEffect(() => {
    if (activeTab === "EC" || activeTab === "Stability") {
      if (runAllGo) setRunAllGo(false);
    }
  }, [activeTab, runAllGo]);

  const activeNamespace: GoNamespace | null =
    activeTab === "MF" || activeTab === "BP" || activeTab === "CC"
      ? activeTab
      : null;

  const goPredictionsByNamespace: Record<GoNamespace, GoPrediction[]> = useMemo(() => {
    const empty: Record<GoNamespace, GoPrediction[]> = { MF: [], BP: [], CC: [] };
    if (!result?.result || result.result.task !== "go") return empty;

    const groups: Record<GoNamespace, GoPrediction[]> = { MF: [], BP: [], CC: [] };
    for (const p of result.result.top_k) {
      const cutoff = GO_SCORE_CUTOFF[p.namespace] ?? 0.5;
      if (p.score < cutoff) continue;
      if (p.namespace === "MF" || p.namespace === "BP" || p.namespace === "CC") {
        groups[p.namespace].push(p);
      }
    }
    for (const ns of GO_NAMESPACES) {
      groups[ns] = groups[ns].sort((a, b) => b.score - a.score).slice(0, GO_MAX_DISPLAY);
    }
    return groups;
  }, [result]);

  const goDisplayMode: GoTaskParam | null = useMemo(() => {
    if (!result?.result || result.result.task !== "go") return null;
    // Prefer the snapshot captured at submit-time; fallback keeps old behavior.
    if (displayGoTask) return displayGoTask;
    if (runAllGo) return "all";
    if (activeNamespace === "MF") return "mf";
    if (activeNamespace === "BP") return "bp";
    if (activeNamespace === "CC") return "cc";
    return "mf";
  }, [result, displayGoTask, runAllGo, activeNamespace]);

  const goPredictionsForDisplay = useMemo(() => {
    if (!result?.result || result.result.task !== "go") return [];
    if (goDisplayMode === "all") {
      // "All" means show MF/BP/CC together (grouped in UI), and allow selection across all.
      return [...goPredictionsByNamespace.MF, ...goPredictionsByNamespace.BP, ...goPredictionsByNamespace.CC].sort(
        (a, b) => b.score - a.score
      );
    }
    if (goDisplayMode === "mf") return goPredictionsByNamespace.MF;
    if (goDisplayMode === "bp") return goPredictionsByNamespace.BP;
    if (goDisplayMode === "cc") return goPredictionsByNamespace.CC;
    return [];
  }, [result, goDisplayMode, goPredictionsByNamespace]);

  const ecPredictions = useMemo(() => {
    if (!result?.result || result.result.task !== "ec") return [];
    return [...result.result.top_k]
      .filter((p) => p.score >= EC_SCORE_CUTOFF)
      .sort((a, b) => b.score - a.score)
      .slice(0, EC_MAX_DISPLAY);
  }, [result]);

  const selectedPrediction: GoPrediction | null = useMemo(() => {
    if (!selectedGoId) return null;
    return goPredictionsForDisplay.find((p) => normalizeGoId(p.go_id) === normalizeGoId(selectedGoId)) ?? null;
  }, [goPredictionsForDisplay, selectedGoId]);

  const selectedGoInfo = useMemo(() => {
    if (!selectedGoId) return null;
    return goInfoById[normalizeGoId(selectedGoId)] ?? null;
  }, [goInfoById, selectedGoId]);

  // When new results arrive / tab changes, pick the first prediction as default selection.
  useEffect(() => {
    if (goPredictionsForDisplay.length === 0) {
      setSelectedGoId(null);
      return;
    }
    setSelectedGoId((prev) => {
      if (prev && goPredictionsForDisplay.some((p) => normalizeGoId(p.go_id) === normalizeGoId(prev))) {
        return prev;
      }
      return goPredictionsForDisplay[0].go_id;
    });
  }, [goPredictionsForDisplay]);

  // Fetch GO term metadata (label/definition) for displayed terms.
  useEffect(() => {
    let cancelled = false;

    async function run() {
      if (goPredictionsForDisplay.length === 0) return;

      const ids = goPredictionsForDisplay.map((p) => normalizeGoId(p.go_id));
      const missing = ids.filter((id) => !goInfoById[id] && !goInfoErrors[id]);
      if (missing.length === 0) return;

      const settled = await Promise.allSettled(
        missing.map(async (id) => {
          const info = await fetchGoTermInfo(id);
          return info;
        })
      );

      if (cancelled) return;

      const nextInfo: Record<string, GoTermInfo> = {};
      const nextErrors: Record<string, true> = {};

      for (let i = 0; i < settled.length; i++) {
        const outcome = settled[i];
        const goId = missing[i];
        if (outcome.status === "fulfilled") {
          nextInfo[normalizeGoId(outcome.value.go_id)] = outcome.value;
        } else {
          nextErrors[normalizeGoId(goId)] = true;
        }
      }

      if (Object.keys(nextInfo).length > 0) {
        setGoInfoById((prev) => ({ ...prev, ...nextInfo }));
      }
      if (Object.keys(nextErrors).length > 0) {
        setGoInfoErrors((prev) => ({ ...prev, ...nextErrors }));
      }
    }

    run();
    return () => {
      cancelled = true;
    };
  }, [goPredictionsForDisplay, goInfoById, goInfoErrors]);

  useEffect(() => {
    if (!moreOpen) return;
    function onMouseDown(e: MouseEvent) {
      const el = moreMenuRef.current;
      if (!el) return;
      if (e.target instanceof Node && el.contains(e.target)) return;
      setMoreOpen(false);
    }
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") setMoreOpen(false);
    }
    document.addEventListener("mousedown", onMouseDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onMouseDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [moreOpen]);

  useEffect(() => {
    if (!infoOpen) return;
    function onMouseDown(e: MouseEvent) {
      const el = infoRef.current;
      if (!el) return;
      if (e.target instanceof Node && el.contains(e.target)) return;
      setInfoOpen(false);
    }
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") setInfoOpen(false);
    }
    document.addEventListener("mousedown", onMouseDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onMouseDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [infoOpen]);

  return (
    <main style={styles.page}>
      <header style={styles.topbar}>
        <div style={styles.brand}>
          <div style={styles.brandIcon}>⟁</div>
          <div>
            <div style={styles.brandName}>Omni-Prot</div>
            <div style={styles.brandTag}>General Protein Intelligence</div>
          </div>
        </div>

        <div style={styles.headerRight}>
          <div style={styles.infoWrap} ref={infoRef}>
            <button
              type="button"
              onClick={() => setInfoOpen((v) => !v)}
              style={styles.infoButton}
              aria-haspopup="dialog"
              aria-expanded={infoOpen}
              aria-label="About Omni-Prot"
            >
              <svg
                aria-hidden="true"
                viewBox="0 0 24 24"
                width="20"
                height="20"
                shapeRendering="geometricPrecision"
              >
                <circle
                  cx="12"
                  cy="12"
                  r="9"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  vectorEffect="non-scaling-stroke"
                />
                <circle cx="12" cy="8" r="1.4" fill="currentColor" />
                <path d="M11 11h2v7h-2z" fill="currentColor" />
              </svg>
            </button>
            {infoOpen && (
              <div style={styles.infoCard} role="dialog" aria-label="About Omni-Prot">
                <div style={styles.infoTitle}>About Omni-Prot</div>
                <div style={styles.infoText}>
                  Omni-Prot generates embeddings with multiple protein language models and then applies task-specific heads. This web demo is primarily optimized for Gene Ontology (GO) prediction; GO terms are shown above ontology-specific confidence thresholds (≥55% for MF, ≥40% for BP, ≥50% for CC) and include quick definitions with links to AmiGO. EC and Stability are provided as auxiliary outputs and may be less validated due to the limited training data.
                </div>
              </div>
            )}
          </div>

          <a
            href="https://github.com/OPRYAN90/PFP_Testing"
            target="_blank"
            rel="noreferrer"
            style={styles.githubLink}
          >
            <svg
              aria-hidden="true"
              viewBox="0 0 24 24"
              width="18"
              height="18"
              style={styles.githubIcon}
            >
              <path
                fill="currentColor"
                d="M12 .5C5.73.5.75 5.7.75 12.1c0 5.12 3.29 9.46 7.86 10.99.58.11.79-.26.79-.57 0-.28-.01-1.02-.02-2-3.2.71-3.88-1.58-3.88-1.58-.53-1.38-1.29-1.75-1.29-1.75-1.05-.74.08-.72.08-.72 1.16.08 1.77 1.22 1.77 1.22 1.03 1.8 2.7 1.28 3.36.98.1-.76.4-1.28.72-1.57-2.55-.3-5.23-1.31-5.23-5.83 0-1.29.45-2.35 1.19-3.18-.12-.3-.52-1.5.11-3.12 0 0 .97-.32 3.18 1.21.92-.26 1.9-.39 2.88-.39.98 0 1.96.13 2.88.39 2.21-1.53 3.18-1.21 3.18-1.21.63 1.62.23 2.82.11 3.12.74.83 1.19 1.89 1.19 3.18 0 4.53-2.68 5.53-5.24 5.82.41.36.78 1.07.78 2.16 0 1.56-.01 2.82-.01 3.2 0 .31.21.69.8.57 4.56-1.53 7.85-5.87 7.85-10.99C23.25 5.7 18.27.5 12 .5Z"
              />
            </svg>
            GitHub
          </a>
        </div>
      </header>

      <section style={styles.card}>
        <div style={styles.cardHeaderRow}>
          <div style={styles.sectionTitle}>Input Sequence</div>
          <div style={styles.tabsRow}>
            <div style={styles.tabsGroup} aria-label="GO task">
              <div style={styles.tabsPrefix}>GO:</div>
              <Tab
                label="All"
                active={runAllGo}
                disabled={isRunning}
                onClick={() => {
                  if (activeTab === "EC" || activeTab === "Stability") {
                    setActiveTab(lastGoTab);
                  }
                  setRunAllGo(true);
                }}
              />
              <Tab
                label="MF"
                active={activeTab === "MF" && !runAllGo}
                disabled={isRunning}
                onClick={() => {
                  setRunAllGo(false);
                  setActiveTab("MF");
                }}
              />
              <Tab
                label="BP"
                active={activeTab === "BP" && !runAllGo}
                disabled={isRunning}
                onClick={() => {
                  setRunAllGo(false);
                  setActiveTab("BP");
                }}
              />
              <Tab
                label="CC"
                active={activeTab === "CC" && !runAllGo}
                disabled={isRunning}
                onClick={() => {
                  setRunAllGo(false);
                  setActiveTab("CC");
                }}
              />
            </div>

            <div style={styles.moreMenuWrap} ref={moreMenuRef}>
              <button
                type="button"
                onClick={() => setMoreOpen((v) => !v)}
                disabled={isRunning}
                style={{
                  ...styles.moreButton,
                  ...(activeTab === "EC" || activeTab === "Stability" ? styles.moreButtonActive : {}),
                  ...(isRunning ? styles.moreButtonDisabled : {}),
                }}
                aria-haspopup="menu"
                aria-expanded={moreOpen}
              >
                <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                  {activeTab === "EC" ? "EC" : activeTab === "Stability" ? "Stability" : "More"}
                  <span aria-hidden="true" style={styles.caret}>
                    ▾
                  </span>
                </span>
              </button>

              {moreOpen && (
                <div role="menu" aria-label="Additional tasks" style={styles.moreMenu}>
                  <button
                    type="button"
                    role="menuitem"
                    onClick={() => {
                      setRunAllGo(false);
                      setActiveTab("EC");
                      setMoreOpen(false);
                    }}
                    style={{
                      ...styles.moreMenuItem,
                      ...(activeTab === "EC" ? styles.moreMenuItemActive : {}),
                    }}
                  >
                    EC
                  </button>
                  <button
                    type="button"
                    role="menuitem"
                    onClick={() => {
                      setRunAllGo(false);
                      setActiveTab("Stability");
                      setMoreOpen(false);
                    }}
                    style={{
                      ...styles.moreMenuItem,
                      ...(activeTab === "Stability" ? styles.moreMenuItemActive : {}),
                    }}
                  >
                    Stability
                  </button>
                </div>
              )}
            </div>
          </div>
        </div>

        <textarea
          value={sequence}
          onChange={(e) => {
            const next = e.target.value;
            const v = validateSequenceInput(next);
            if (v.ok) {
              setSequence(next);
              setInputWarning(null);
              return;
            }
            // Block the input update if it contains characters the backend won't accept.
            setInputWarning(v.message);
          }}
          style={styles.textarea}
          disabled={isRunning}
          spellCheck={false}
          placeholder="Paste an amino acid sequence (FASTA accepted)"
        />

        {inputWarning && (
          <div style={styles.warningRow} className="animate-fadeIn" aria-live="polite">
            <strong style={styles.warningLabel}>Input blocked:</strong> {inputWarning}
          </div>
        )}

        <div style={styles.cardFooterRow}>
          <div style={styles.miniMeta}>Length: {sequenceLength} aa</div>
          <div style={styles.miniMetaRight}>
            {runAllGo
              ? "Task: GO (MF + BP + CC)"
              : activeTab === "MF"
                ? "Task: Molecular Function (MF)"
                : activeTab === "BP"
                  ? "Task: Biological Process (BP)"
                  : activeTab === "CC"
                    ? "Task: Cellular Component (CC)"
                    : activeTab === "EC"
                      ? "Task: Enzyme Commission (EC)"
                      : activeTab === "Stability"
                        ? "Task: Regression (Stability)"
                        : "Task: (coming soon)"}
          </div>
        </div>

        <div style={styles.actionsRow}>
          <button onClick={handleLoadExample} style={styles.linkButton} disabled={isRunning}>
            Load example
          </button>
          {sequence.length > 0 && (
            <button onClick={handleClear} style={styles.linkButton} disabled={isRunning}>
              Clear
            </button>
          )}

          <div style={{ flex: 1 }} />

          {isRunning ? (
            <button onClick={handleCancel} style={styles.secondaryButton}>
              Cancel
            </button>
          ) : (
            <button
              onClick={handleSubmit}
              disabled={!canSubmit}
              style={{
                ...styles.primaryButton,
                ...(canSubmit ? {} : styles.primaryButtonDisabled),
              }}
            >
              Predict
            </button>
          )}
        </div>

        {status === "done" && result && (
          <>
            <div style={styles.divider} />

            <div style={styles.sectionTitle}>
              {result.result.task === "go"
                ? goDisplayMode === "all"
                  ? "Predicted GO terms (MF/BP/CC)"
                  : goDisplayMode === "mf"
                    ? "Predicted GO terms (MF)"
                    : goDisplayMode === "bp"
                      ? "Predicted GO terms (BP)"
                      : goDisplayMode === "cc"
                        ? "Predicted GO terms (CC)"
                        : "Predicted GO terms"
                : result.result.task === "ec"
                  ? "Predicted EC numbers"
                  : result.result.task === "regression"
                    ? "Regression"
                    : "Result"}
            </div>

            {result.result.task === "go" && (
              <div style={styles.resultsGrid}>
                <div style={styles.resultsLeft}>
                  {goDisplayMode === "all" ? (
                    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
                      {GO_NAMESPACES.map((ns) => {
                        const group = goPredictionsByNamespace[ns] ?? [];
                        return (
                          <div key={ns}>
                            <div style={styles.goGroupHeader}>
                              {ns} <span style={styles.goGroupMeta}>({group.length} shown)</span>
                            </div>
                            {group.length === 0 ? (
                              <div style={styles.placeholderNote}>
                                No {ns} terms above {Math.round((GO_SCORE_CUTOFF[ns] ?? 0.5) * 100)}%.
                              </div>
                            ) : (
                              <div style={styles.list}>
                                {group.map((p) => {
                                  const id = normalizeGoId(p.go_id);
                                  const info = goInfoById[id];
                                  const label = info?.label ?? p.name ?? id;
                                  const pct = Math.round(p.score * 100);
                                  const selected = selectedGoId ? normalizeGoId(selectedGoId) === id : false;

                                  return (
                                    <button
                                      key={`${ns}:${id}`}
                                      type="button"
                                      onClick={() => setSelectedGoId(id)}
                                      style={{
                                        ...styles.listRow,
                                        ...(selected ? styles.listRowSelected : {}),
                                      }}
                                    >
                                      <div style={styles.listRowLeft}>
                                        <div style={styles.listRowTitle}>
                                          {label} <span style={styles.goIdInline}>({id})</span>
                                        </div>
                                      </div>
                                      <div style={styles.barOuter}>
                                        <div style={{ ...styles.barInner, width: `${pct}%` }} />
                                      </div>
                                      <div style={styles.listRowPct}>{pct}%</div>
                                    </button>
                                  );
                                })}
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  ) : goPredictionsForDisplay.length === 0 ? (
                    <div style={styles.placeholderNote}>
                      No terms above {Math.round((GO_SCORE_CUTOFF[goDisplayMode?.toUpperCase() ?? "MF"] ?? 0.5) * 100)}% threshold for this tab.
                    </div>
                  ) : (
                    <div style={styles.list}>
                      {goPredictionsForDisplay.map((p) => {
                        const id = normalizeGoId(p.go_id);
                        const info = goInfoById[id];
                        const label = info?.label ?? p.name ?? id;
                        const pct = Math.round(p.score * 100);
                        const selected = selectedGoId ? normalizeGoId(selectedGoId) === id : false;

                        return (
                          <button
                            key={id}
                            type="button"
                            onClick={() => setSelectedGoId(id)}
                            style={{
                              ...styles.listRow,
                              ...(selected ? styles.listRowSelected : {}),
                            }}
                          >
                            <div style={styles.listRowLeft}>
                              <div style={styles.listRowTitle}>
                                {label} <span style={styles.goIdInline}>({id})</span>
                              </div>
                            </div>
                            <div style={styles.barOuter}>
                              <div style={{ ...styles.barInner, width: `${pct}%` }} />
                            </div>
                            <div style={styles.listRowPct}>{pct}%</div>
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>

                <div style={styles.resultsRight}>
                  <div style={styles.definitionCard}>
                    <div style={styles.definitionTitle}>DEFINITION</div>
                    <div style={styles.definitionText}>
                      {selectedGoInfo?.definition
                        ? selectedGoInfo.definition
                        : selectedGoId && goInfoErrors[normalizeGoId(selectedGoId)]
                          ? "Definition unavailable (GO lookup failed)."
                          : selectedPrediction
                            ? "Loading definition…"
                            : "Select a term to view its definition."}
                    </div>
                    {selectedGoId && (
                      <a
                        href={
                          selectedGoInfo?.amigo_url ??
                          `https://amigo.geneontology.org/amigo/term/${encodeURIComponent(
                            normalizeGoId(selectedGoId)
                          )}`
                        }
                        target="_blank"
                        rel="noreferrer"
                        style={styles.amigoLink}
                      >
                        View on Gene Ontology (AmiGO)
                      </a>
                    )}
                  </div>
                </div>
              </div>
            )}

            {result.result.task === "ec" && (
              <div style={{ marginTop: 12 }}>
                {ecPredictions.length === 0 ? (
                  <div style={styles.placeholderNote}>
                    No EC predictions above {Math.round(EC_SCORE_CUTOFF * 100)}% threshold.
                  </div>
                ) : (
                  <div style={styles.list}>
                    {ecPredictions.map((p: EcPrediction) => {
                      const pct = Math.round(p.score * 100);
                      return (
                        <div key={p.label} style={styles.listRow}>
                          <div style={styles.listRowLeft}>
                            <div style={styles.listRowTitle}>{p.label}</div>
                          </div>
                          <div style={styles.barOuter}>
                            <div style={{ ...styles.barInner, width: `${pct}%` }} />
                          </div>
                          <div style={styles.listRowPct}>{pct}%</div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            )}

            {result.result.task === "regression" && (
              <div style={{ marginTop: 12 }}>
                <div style={styles.definitionCard}>
                  <div style={styles.definitionTitle}>PREDICTED VALUE</div>
                  <div style={styles.definitionText} aria-live="polite">
                    {Number.isFinite(result.result.value) ? result.result.value.toFixed(4) : String(result.result.value)}
                  </div>
                </div>
              </div>
            )}

            {"error" in result.result && (
              <div style={styles.errorRow}>
                <strong style={styles.errorLabel}>Inference error:</strong> {result.result.error}
              </div>
            )}
          </>
        )}
      </section>

      {isRunning && (
        <div style={styles.statusRow} className="animate-fadeIn">
          <div style={styles.spinner} />
          <span style={styles.statusText}>
            {status === "submitting" ? "Submitting sequence..." : "Running inference..."}
          </span>
        </div>
      )}

      {status === "error" && error && (
        <div style={styles.errorRow} className="animate-fadeIn">
          <strong style={styles.errorLabel}>Error:</strong> {error}
        </div>
      )}

      <footer style={styles.footer} />
    </main>
  );
}

function Tab({
  label,
  active,
  disabled,
  onClick,
}: {
  label: string;
  active: boolean;
  disabled?: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      style={{
        ...styles.tab,
        ...(active ? styles.tabActive : {}),
        ...(disabled ? styles.tabDisabled : {}),
      }}
      aria-pressed={active}
    >
      {label}
    </button>
  );
}

// =============================================================================
// Styles
// =============================================================================

const styles: Record<string, React.CSSProperties> = {
  page: {
    minHeight: "100vh",
    maxWidth: 1080,
    margin: "0 auto",
    padding: "28px 22px 48px",
    display: "flex",
    flexDirection: "column",
    gap: 18,
  },
  topbar: {
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    padding: "2px 2px 8px",
  },
  headerRight: {
    display: "inline-flex",
    alignItems: "center",
    gap: 6,
  },
  brand: {
    display: "flex",
    alignItems: "center",
    gap: 12,
  },
  brandIcon: {
    width: 34,
    height: 34,
    borderRadius: 10,
    background: "#f1f5f9",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    fontWeight: 700,
    color: "#0f172a",
    border: "1px solid var(--border-color)",
  },
  brandName: {
    fontSize: 16,
    fontWeight: 700,
    color: "var(--text-primary)",
    lineHeight: 1.1,
  },
  brandTag: {
    fontSize: 12,
    color: "var(--text-muted)",
    lineHeight: 1.1,
    marginTop: 2,
  },
  githubLink: {
    display: "inline-flex",
    alignItems: "center",
    gap: 3,
    textDecoration: "none",
    color: "var(--text-primary)",
    fontSize: 13,
    fontWeight: 600,
    padding: "8px 10px",
    borderRadius: 10,
  },
  githubIcon: {
    color: "var(--text-muted)",
  },

  card: {
    background: "var(--bg-secondary)",
    border: "1px solid var(--border-color)",
    borderRadius: 14,
    padding: 18,
    boxShadow: "var(--shadow-sm)",
  },
  divider: {
    height: 1,
    background: "var(--border-color)",
    marginTop: 16,
    marginBottom: 14,
  },
  cardHeaderRow: {
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    gap: 12,
    marginBottom: 10
  },
  sectionTitle: {
    fontSize: 18,
    fontWeight: 700,
    color: "var(--text-primary)",
  },
  infoWrap: {
    position: "relative",
    display: "inline-flex",
    alignItems: "center",
  },
  infoButton: {
    width: 20,
    height: 20,
    borderRadius: 999,
    border: "none",
    background: "transparent",
    color: "var(--text-primary)",
    display: "inline-flex",
    alignItems: "center",
    justifyContent: "center",
    cursor: "pointer",
    fontFamily: "inherit",
    boxShadow: "none",
    lineHeight: 1,
    padding: 0,
  },
  infoCard: {
    position: "absolute",
    top: "calc(100% + 8px)",
    right: 0,
    width: 360,
    maxWidth: "calc(100vw - 40px)",
    background: "#ffffff",
    border: "1px solid var(--border-color)",
    borderRadius: 14,
    boxShadow: "var(--shadow-md)",
    padding: 12,
    zIndex: 40,
  },
  infoTitle: {
    fontSize: 13,
    fontWeight: 800,
    color: "var(--text-primary)",
    marginBottom: 6,
  },
  infoText: {
    fontSize: 12,
    lineHeight: 1.4,
    color: "var(--text-secondary)",
  },
  tabsRow: {
    display: "flex",
    alignItems: "center",
    gap: 12,
    flexWrap: "wrap",
  },
  moreMenuWrap: {
    position: "relative",
    display: "inline-flex",
    alignItems: "center",
  },
  tabsGroup: {
    display: "inline-flex",
    alignItems: "center",
    gap: 6,
    background: "#f8fafc",
    border: "1px solid var(--border-color)",
    borderRadius: 12,
    padding: 4,
  },
  tabsPrefix: {
    fontSize: 12,
    color: "var(--text-muted)",
    paddingLeft: 8,
    paddingRight: 2,
    fontWeight: 600,
  },
  tab: {
    border: "1px solid transparent",
    background: "transparent",
    color: "var(--text-secondary)",
    fontSize: 12,
    fontWeight: 700,
    borderRadius: 10,
    padding: "6px 10px",
    cursor: "pointer",
    fontFamily: "inherit",
  },
  tabActive: {
    background: "#ffffff",
    border: "1px solid var(--border-color)",
    color: "var(--text-primary)",
    boxShadow: "var(--shadow-sm)",
  },
  tabDisabled: {
    opacity: 0.45,
    cursor: "not-allowed",
  },
  moreButton: {
    border: "1px solid var(--border-color)",
    background: "#ffffff",
    color: "var(--text-primary)",
    fontSize: 12,
    fontWeight: 700,
    borderRadius: 12,
    padding: "8px 10px",
    cursor: "pointer",
    fontFamily: "inherit",
    boxShadow: "var(--shadow-sm)",
  },
  moreButtonDisabled: {
    opacity: 0.5,
    cursor: "not-allowed",
  },
  moreButtonActive: {
    outline: "2px solid rgba(59, 130, 246, 0.25)",
    outlineOffset: 2,
  },
  caret: {
    color: "var(--text-muted)",
    fontSize: 12,
    lineHeight: 1,
  },
  moreMenu: {
    position: "absolute",
    top: "calc(100% + 8px)",
    right: 0,
    minWidth: 160,
    background: "#ffffff",
    border: "1px solid var(--border-color)",
    borderRadius: 12,
    boxShadow: "var(--shadow-md)",
    padding: 6,
    zIndex: 30,
  },
  moreMenuItem: {
    width: "100%",
    textAlign: "left",
    border: "1px solid transparent",
    background: "transparent",
    color: "var(--text-primary)",
    borderRadius: 10,
    padding: "10px 10px",
    cursor: "pointer",
    fontSize: 13,
    fontWeight: 650,
    fontFamily: "inherit",
  },
  moreMenuItemActive: {
    background: "#f1f5f9",
    border: "1px solid var(--border-color)",
  },

  textarea: {
    width: "100%",
    minHeight: 170,
    borderRadius: 10,
    border: "1px solid var(--border-color)",
    padding: 14,
    fontFamily: "var(--font-mono)",
    fontSize: 13,
    lineHeight: 1.5,
    color: "var(--text-primary)",
    background: "#ffffff",
    outline: "none",
    resize: "vertical",
  },
  cardFooterRow: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    marginTop: 10,
    fontSize: 12,
    color: "var(--text-muted)",
  },
  inlineControlsRow: {
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    gap: 12,
    marginTop: 10,
    marginBottom: 10,
  },
  checkboxLabel: {
    display: "flex",
    alignItems: "center",
    gap: 10,
    color: "rgba(255,255,255,0.82)",
    fontSize: 13,
    userSelect: "none",
  },
  miniMeta: {
    fontSize: 12,
    color: "var(--text-muted)",
  },
  miniMetaRight: {
    fontSize: 12,
    color: "var(--text-muted)",
  },
  actionsRow: {
    display: "flex",
    alignItems: "center",
    gap: 10,
    marginTop: 10,
  },
  linkButton: {
    border: "none",
    background: "transparent",
    cursor: "pointer",
    color: "var(--text-muted)",
    fontSize: 12,
    fontWeight: 600,
    padding: "6px 2px",
    fontFamily: "inherit",
  },
  primaryButton: {
    border: "1px solid #111827",
    background: "#111827",
    color: "#ffffff",
    fontSize: 13,
    fontWeight: 700,
    padding: "10px 14px",
    borderRadius: 10,
    cursor: "pointer",
    fontFamily: "inherit",
  },
  primaryButtonDisabled: {
    opacity: 0.5,
    cursor: "not-allowed",
  },
  secondaryButton: {
    border: "1px solid var(--border-color)",
    background: "#ffffff",
    color: "var(--text-primary)",
    fontSize: 13,
    fontWeight: 700,
    padding: "10px 14px",
    borderRadius: 10,
    cursor: "pointer",
    fontFamily: "inherit",
  },

  statusRow: {
    display: "flex",
    alignItems: "center",
    gap: 10,
    padding: "10px 12px",
    borderRadius: 12,
    border: "1px solid var(--border-color)",
    background: "#ffffff",
  },
  spinner: {
    width: 16,
    height: 16,
    border: "2px solid #e5e7eb",
    borderTopColor: "#111827",
    borderRadius: "50%",
    animation: "spin 1s linear infinite",
  },
  statusText: {
    fontSize: 13,
    color: "var(--text-secondary)",
  },
  errorRow: {
    padding: "10px 12px",
    borderRadius: 12,
    border: "1px solid #fecaca",
    background: "#fef2f2",
    color: "#991b1b",
    fontSize: 13,
  },
  errorLabel: {
    fontWeight: 800,
  },
  warningRow: {
    padding: "10px 12px",
    borderRadius: 12,
    border: "1px solid #fed7aa",
    background: "#fff7ed",
    color: "#9a3412",
    fontSize: 13,
    marginTop: 10,
  },
  warningLabel: {
    fontWeight: 800,
  },

  resultsGrid: {
    display: "grid",
    gridTemplateColumns: "1.6fr 1fr",
    gap: 16,
    marginTop: 12,
  },
  resultsLeft: {
    minWidth: 0,
  },
  resultsRight: {
    minWidth: 0,
  },
  list: {
    display: "flex",
    flexDirection: "column",
    gap: 10,
  },
  listRow: {
    width: "100%",
    textAlign: "left",
    border: "1px solid var(--border-color)",
    background: "#ffffff",
    borderRadius: 12,
    padding: "10px 12px",
    display: "grid",
    gridTemplateColumns: "1fr 280px 48px",
    alignItems: "center",
    gap: 12,
    cursor: "pointer",
    fontFamily: "inherit",
  },
  listRowSelected: {
    border: "2px solid #111827",
    padding: "9px 11px",
  },
  goGroupHeader: {
    display: "flex",
    alignItems: "baseline",
    gap: 8,
    fontSize: 12,
    fontWeight: 800,
    color: "var(--text-primary)",
    marginBottom: 8,
    marginTop: 2,
    letterSpacing: "0.02em",
  },
  goGroupMeta: {
    fontSize: 12,
    fontWeight: 600,
    color: "var(--text-muted)",
  },
  listRowLeft: {
    minWidth: 0,
  },
  listRowTitle: {
    fontSize: 13,
    fontWeight: 700,
    color: "var(--text-primary)",
    whiteSpace: "nowrap",
    overflow: "hidden",
    textOverflow: "ellipsis",
  },
  goIdInline: {
    fontSize: 12,
    fontWeight: 600,
    color: "var(--text-muted)",
  },
  barOuter: {
    height: 6,
    borderRadius: 999,
    background: "#e5e7eb",
    overflow: "hidden",
  },
  barInner: {
    height: "100%",
    background: "#111827",
    borderRadius: 999,
  },
  listRowPct: {
    justifySelf: "end",
    fontSize: 12,
    fontWeight: 800,
    color: "var(--text-primary)",
  },
  definitionCard: {
    border: "1px solid var(--border-color)",
    borderRadius: 12,
    background: "#ffffff",
    padding: 14,
    position: "sticky",
    top: 16,
  },
  definitionTitle: {
    fontSize: 12,
    fontWeight: 800,
    letterSpacing: "0.04em",
    color: "var(--text-muted)",
    marginBottom: 8,
  },
  definitionText: {
    fontSize: 13,
    color: "var(--text-primary)",
    lineHeight: 1.45,
    minHeight: 64,
  },
  amigoLink: {
    display: "inline-block",
    marginTop: 10,
    fontSize: 12,
    color: "var(--text-primary)",
    textDecoration: "underline",
    fontWeight: 700,
  },
  placeholderNote: {
    fontSize: 12,
    color: "var(--text-muted)",
    padding: "10px 12px",
    borderRadius: 12,
    border: "1px dashed var(--border-color)",
    background: "#f8fafc",
    marginBottom: 10,
  },

  footer: {
    paddingTop: 10,
    textAlign: "center",
  },
  footerText: {
    fontSize: 12,
    color: "var(--text-muted)",
  },
};

// Add spinner keyframes via style tag (CSS-in-JS limitation workaround)
if (typeof document !== "undefined") {
  const styleId = "omniprot-keyframes";
  if (!document.getElementById(styleId)) {
    const style = document.createElement("style");
    style.id = styleId;
    style.textContent = `
      @keyframes spin {
        to { transform: rotate(360deg); }
      }
    `;
    document.head.appendChild(style);
  }
}
