import { NextResponse } from "next/server";

/**
 * GET /api/result/[callId]
 *
 * Proxy to Modal backend /result/{call_id} endpoint.
 * Polls for job status and returns results when ready.
 */
export async function GET(
  _request: Request,
  { params }: { params: Promise<{ callId: string }> }
) {
  const baseUrl = process.env.MODAL_BASE_URL;

  if (!baseUrl) {
    return NextResponse.json(
      { error: "Server misconfigured: MODAL_BASE_URL not set", code: "CONFIG_ERROR" },
      { status: 500 }
    );
  }

  try {
    const { callId } = await params;

    const response = await fetch(`${baseUrl}/result/${callId}`, {
      method: "GET",
    });

    const data = await response.json().catch(() => ({}));

    return NextResponse.json(data, { status: response.status });
  } catch (error) {
    console.error("Result proxy error:", error);
    return NextResponse.json(
      { error: "Failed to connect to prediction service", code: "CONNECTION_ERROR" },
      { status: 502 }
    );
  }
}
