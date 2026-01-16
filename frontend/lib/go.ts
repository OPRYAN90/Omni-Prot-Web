export type GoTermInfo = {
  go_id: string;
  label: string | null;
  definition: string | null;
  amigo_url: string;
};

export function normalizeGoId(goId: string): string {
  const s = goId.trim();
  if (/^GO:\d{7}$/i.test(s)) return s.toUpperCase();
  if (/^GO_\d{7}$/i.test(s)) return s.replace("_", ":").toUpperCase();
  if (/^\d{7}$/.test(s)) return `GO:${s}`;
  return s;
}

export async function fetchGoTermInfo(goId: string): Promise<GoTermInfo> {
  const normalized = normalizeGoId(goId);
  const res = await fetch(`/api/go/${encodeURIComponent(normalized)}`);
  if (!res.ok) {
    throw new Error(`Failed to fetch GO term info: ${normalized}`);
  }
  return (await res.json()) as GoTermInfo;
}

