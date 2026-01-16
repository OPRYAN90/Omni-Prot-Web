"""
Constants for Omni-Prot inference pipeline.
"""

ALLOWED_AA = frozenset("ACDEFGHIKLMNPQRSTVWYX")

MAX_SEQ_LENGTH = 2048

MODEL_VERSION = "omniprot-mf-v0"

GO_NAMESPACES = {
    "BP": "Biological Process",
    "MF": "Molecular Function",
    "CC": "Cellular Component",
}
