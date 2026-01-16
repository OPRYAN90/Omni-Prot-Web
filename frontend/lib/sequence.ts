/**
 * Frontend sequence validation to mirror backend_modal/omniprot/validate.py
 */
const ALLOWED_AA = new Set("ACDEFGHIKLMNPQRSTVWYX".split(""));
const MAX_SEQ_LENGTH = 2048;

export type SequenceValidation =
  | { ok: true; normalizedLength: number }
  | { ok: false; normalizedLength: number; message: string };

function normalizeForValidation(raw: string): string {
  const lines = raw.split(/\r?\n/);
  const kept: string[] = [];

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) continue;
    if (line.startsWith(">")) continue; // FASTA header
    kept.push(line);
  }

  // Match backend: remove spaces + tabs (not all whitespace), then uppercase
  const joined = kept.join("").replace(/ /g, "").replace(/\t/g, "").toUpperCase();

  // Match backend: map ambiguous residues to X
  return joined.replace(/[UZOB]/g, "X");
}

function collectInvalidChars(seq: string): string {
  const invalid = new Set<string>();
  for (const ch of seq) {
    if (!ALLOWED_AA.has(ch)) invalid.add(ch);
  }
  return [...invalid].sort().join("");
}

/**
 * Validate user input using the same normalization semantics as the backend.
 *
 * Intended usage:
 * - On each textarea change: if ok, accept; if not ok, block + warn.
 * - Use normalizedLength for the length display / submit gating.
 */
export function validateSequenceInput(raw: string): SequenceValidation {
  const normalized = normalizeForValidation(raw);
  const normalizedLength = normalized.length;

  // Backend would throw EMPTY for either empty input, or only headers/whitespace.
  if (!raw || !raw.trim() || normalizedLength === 0) {
    if (raw && raw.trim() && normalizedLength === 0) {
      return {
        ok: false,
        normalizedLength,
        message: "No sequence found (only FASTA headers or whitespace).",
      };
    }
    return { ok: true, normalizedLength: 0 };
  }

  if (normalizedLength > MAX_SEQ_LENGTH) {
    return {
      ok: false,
      normalizedLength,
      message: `Sequence too long: ${normalizedLength} residues. Maximum is ${MAX_SEQ_LENGTH}.`,
    };
  }

  const invalidChars = collectInvalidChars(normalized);
  if (invalidChars) {
    return {
      ok: false,
      normalizedLength,
      message:
        `Invalid amino acid characters: ${invalidChars}. ` +
        "Allowed: ACDEFGHIKLMNPQRSTVWYX (X = unknown). " +
        "Note: U/Z/O/B are accepted and will be mapped to X.",
    };
  }

  return { ok: true, normalizedLength };
}

