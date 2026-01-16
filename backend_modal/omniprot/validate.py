"""
Sequence validation and normalization for amino acid sequences.
"""

import re

from .constants import ALLOWED_AA, MAX_SEQ_LENGTH


class ValidationError(Exception):
    """Raised when sequence validation fails."""

    def __init__(self, message: str, code: str):
        self.message = message
        self.code = code
        super().__init__(message)


def normalize_sequence(raw: str) -> str:
    """
    Normalize and validate an amino acid sequence.

    Accepts:
    - Plain sequence (e.g., "MKTAYIAK...")
    - FASTA format (header lines starting with '>' are stripped)

    Returns:
    - Uppercase, whitespace-stripped, validated sequence

    Raises:
    - ValidationError if sequence is invalid
    """
    if not raw or not raw.strip():
        raise ValidationError("Empty sequence provided.", code="EMPTY")

    lines = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        # Skip FASTA header lines
        if line.startswith(">"):
            continue
        lines.append(line)

    # Join and clean
    seq = "".join(lines).replace(" ", "").replace("\t", "").upper()

    if not seq:
        raise ValidationError(
            "No sequence found (only headers or whitespace).", code="EMPTY"
        )

    # Map ambiguous residues to X (ProtT5 official preprocessing)
    # U (Selenocysteine), O (Pyrrolysine), B (Asp/Asn), Z (Glu/Gln)
    seq = re.sub(r"[UZOB]", "X", seq)

    # Length check
    if len(seq) > MAX_SEQ_LENGTH:
        raise ValidationError(
            f"Sequence too long: {len(seq)} residues. Maximum is {MAX_SEQ_LENGTH}.",
            code="TOO_LONG",
        )

    # Character validation
    invalid_chars = set(seq) - ALLOWED_AA
    if invalid_chars:
        sorted_invalid = "".join(sorted(invalid_chars))
        raise ValidationError(
            f"Invalid amino acid characters: {sorted_invalid}. "
            f"Allowed: ACDEFGHIKLMNPQRSTVWYX (X = unknown).",
            code="INVALID_CHARS",
        )

    return seq
