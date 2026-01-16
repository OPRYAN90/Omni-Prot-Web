import { NextResponse } from "next/server";

/**
 * POST /api/submit
 *
 * Proxy to Modal backend /submit endpoint.
 * Submits a sequence for prediction and returns a job ID.
 */
export async function POST(request: Request) {
  const baseUrl = process.env.MODAL_BASE_URL;

  if (!baseUrl) {
    return NextResponse.json(
      { error: "Server misconfigured: MODAL_BASE_URL not set", code: "CONFIG_ERROR" },
      { status: 500 }
    );
  }

  try {
    const body = await request.json();

    const response = await fetch(`${baseUrl}/submit`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(body),
    });

    const data = await response.json().catch(() => ({}));

    return NextResponse.json(data, { status: response.status });
  } catch (error) {
    console.error("Submit proxy error:", error);
    return NextResponse.json(
      { error: "Failed to connect to prediction service", code: "CONNECTION_ERROR" },
      { status: 502 }
    );
  }
}
