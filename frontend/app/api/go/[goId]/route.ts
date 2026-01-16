import { NextResponse } from "next/server";

type GoApiResponse = {
  id?: string;
  label?: string;
  definition?: string | { text?: string };
};

function normalizeGoId(raw: string): string {
  // Accept GO:0000000, GO_0000000, or 0000000
  const s = decodeURIComponent(raw).trim();
  if (/^GO:\d{7}$/i.test(s)) return s.toUpperCase();
  if (/^GO_\d{7}$/i.test(s)) return s.replace("_", ":").toUpperCase();
  if (/^\d{7}$/.test(s)) return `GO:${s}`;
  return s;
}

/**
 * GET /api/go/[goId]
 *
 * Proxies the Gene Ontology API for term label/definition.
 */
export async function GET(
  _request: Request,
  { params }: { params: Promise<{ goId: string }> }
) {
  try {
    const { goId } = await params;
    const normalized = normalizeGoId(goId);

    if (!/^GO:\d{7}$/.test(normalized)) {
      return NextResponse.json(
        { error: "Invalid GO id", code: "BAD_REQUEST" },
        { status: 400 }
      );
    }

    const url = `https://api.geneontology.org/api/ontology/term/${encodeURIComponent(
      normalized
    )}`;

    const resp = await fetch(url, {
      method: "GET",
      headers: { Accept: "application/json" },
      // Let Next cache these lookups a bit (terms are immutable).
      cache: "force-cache",
    });

    if (!resp.ok) {
      return NextResponse.json(
        { error: `GO API request failed (${resp.status})`, code: "UPSTREAM_ERROR" },
        { status: 502 }
      );
    }

    const data = (await resp.json()) as GoApiResponse;

    const label = data?.label ?? null;
    const definition =
      typeof data?.definition === "string"
        ? data.definition
        : data?.definition?.text ?? null;

    return NextResponse.json(
      {
        go_id: normalized,
        label,
        definition,
        amigo_url: `https://amigo.geneontology.org/amigo/term/${encodeURIComponent(
          normalized
        )}`,
      },
      { status: 200 }
    );
  } catch (error) {
    console.error("GO term proxy error:", error);
    return NextResponse.json(
      { error: "Failed to fetch GO term metadata", code: "CONNECTION_ERROR" },
      { status: 502 }
    );
  }
}

