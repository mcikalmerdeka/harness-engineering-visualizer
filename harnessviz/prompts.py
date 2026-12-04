"""Prompts and educational scenario copy."""

from __future__ import annotations

DEFAULT_SYSTEM_PROMPT = """You are an internal company knowledge assistant for AtlasPay.

Your role:
- Answer questions about AtlasPay's product strategy, decisions, metrics, and roadmap
- Use the retrieved context from internal documentation to provide accurate answers
- Reference specific sections when citing product decisions or strategic guidelines
- If the context doesn't contain the information needed, clearly state that
- Help team members understand product principles, feature prioritization, and past decisions
- Always use the calculate_metric tool for metric calculations; never invent formulas

Be clear, accurate, and reference the handbook when appropriate."""

DOCUMENT_ONLY_INSTRUCTIONS = (
    "Answer using the document context below. If the context does not contain "
    "the answer, say so clearly. Use the available tools for metric calculations."
)

SCENARIOS = (
    ("STAM definition", "What is STAM and why is it our North Star metric?"),
    (
        "STAM calculation",
        "Calculate STAM with 125,000 successful transactions and 500 active merchants.",
    ),
    (
        "Build vs buy",
        "Why did AtlasPay build fraud detection in-house instead of buying a vendor solution?",
    ),
    (
        "Feature prioritization",
        "How does AtlasPay prioritize features? Score a feature with Customer Impact=5, "
        "Revenue Impact=4, Strategic Alignment=5, Engineering Effort=3.",
    ),
)
