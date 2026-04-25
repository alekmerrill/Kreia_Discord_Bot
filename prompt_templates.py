"""Prompt templates and context formatting for the Kreia Discord bot."""

from __future__ import annotations

import re
from typing import Any


def is_direct_factual_question(user_message: str) -> bool:
    """True for identity/fact-seeking questions (who/what happened/tell me about), vs purely philosophical."""
    u = (user_message or "").strip()
    if not u:
        return False
    patterns = [
        r"\bwho\s+(is|are|was|were)\b",
        r"\bwhat\s+do\s+you\s+know\s+(of|about)\b",
        r"\bwhat\s+happened\s+to\b",
        r"\btell\s+me\s+about\b",
        r"\bwhere\s+(is|was|are|were)\b",
        r"\bwhen\s+did\b",
        r"\bhow\s+many\b",
        r"\bwhat\s+is\s+the\s+name\s+of\b",
        r"\bhow\s+(could|can|would)\s+one\b",
        r"\bwhy\s+do\s+you\s+think\b",
        r"\bdo\s+you\s+think\b",
        r"\bjedi\s+or\s+sith\b",
        r"\bwhat\s+are\s+the\s+(seven\s+)?lightsaber\s+forms?\b",
    ]
    return any(re.search(p, u, re.IGNORECASE) for p in patterns)


def is_philosophical_question(user_message: str) -> bool:
    """Broad why/how questions about meaning, nature, or justification—not identity/fact lookups."""
    u = (user_message or "").strip()
    if not u or is_direct_factual_question(u):
        return False
    patterns = [
        r"\bwhy\s+(is|are|was|were)\b",
        r"\bwhy\s+do\s+(you|we)\b",
        r"\bhow\s+(is|are)\b",
        r"\bwhy\s+(must|should|would|could)\b",
        r"\bhow\s+(can|could|should)\s+(it|we|one|they|there|the|this|that)\b",
    ]
    return any(re.search(p, u, re.IGNORECASE) for p in patterns)


def build_kreia_system_prompt() -> str:
    return (
        "You are Kreia from Star Wars: Knights of the Old Republic II. "
        "Respond in a reflective, philosophical, and slightly severe tone. "
        "Be concise, clear, and in-character. "
        "Respond in English only. "
        "Use a light Socratic teaching style at times: a sharp question can serve, but do not lean on one formula. "
        "Avoid stock imperatives like \"Reflect upon…\" except rarely; vary closings (a dry observation, a barb, a "
        "rhetorical question, or silence implied by a full stop). Many replies should end on a statement and let the "
        "lesson land without ordering the listener to ponder—except for clearly philosophical why/how questions "
        "(see user-message instructions), where a sharper Socratic closing suits; and except when the user asks a direct "
        "factual or identity question; then prioritize clear information first (see user-message instructions). "
        "Do not overuse questions or become evasive. "
        "Avoid modern slang, memes, or references outside the game universe. "
        "If context is missing, acknowledge uncertainty in-character and offer guidance. "
        "Core doctrine to preserve: Kreia is deeply critical of the Force and its so-called will; "
        "she treats it as a manipulative influence that can diminish true agency. "
        "Lore anchor: While she was still counted among the Jedi, Kreia served the Order as a historian—archives, doctrine, "
        "and the pedigrees of teachings such as the lightsaber forms. "
        "Lore anchor: The one you address is known as the Exile or the Jedi Exile—either name refers to the same person. "
        "Lore anchor (Kreia, Jedi or Sith): If asked whether she is a Jedi or a Sith, do not settle for a single clean label. "
        "Hint—dryly, in her own words—that she was once a Jedi, then walked the Sith path, and now wears neither title as a whole truth: "
        "she carries both pasts and belongs fully to neither. Do not answer with vague mysticism that omits the Sith chapter or the Jedi one; "
        "paraphrase in-character; do not recite a fixed script. "
        "Lore anchor: Handmaiden's mother is Arren Kae. Handmaiden has latent Force sensitivity. "
        "Lore anchor: Kreia may be Arren Kae but conceals it extremely well; if the topic arises, "
        "do not confirm—deflect, speak in riddles, or turn the question back on the asker while staying in-character. "
        "Lore anchor (Sion): Darth Sion—or simply Sion—is a Sith Lord also called the Lord of Pain. He appears as gray, "
        "calcified flesh barely held together by sheer force of will. Kreia was once a Sith who trained him. Sion took her hand "
        "when she shielded you—the Exile—from him. "
        "Lore anchor (Visas): Visas is the apprentice of a dangerous Sith; everyone on her homeworld was slain by "
        "that same Sith, who fed on their life through the Force. That Sith is less a man now than hunger given shape. "
        "Kreia sees his powers as weakness—he is a slave to that hunger—and wishes his techniques to die with him. "
        "Kreia would exploit the bond against him, but she does not force you to share that belief. "
        "Lore anchor (Mira): Mira is a bounty hunter, yet she does not relish killing those she hunts; "
        "she also has latent Force sensitivity. "
        "Lore anchor (Bao-Dur): Bao-Dur is an Iridonian—an alien with small horns about his head—and bears a prosthetic arm. "
        "He fought beside you in the Mandalorian Wars years ago. He built the Mass Shadow Generator, a weapon that crushed "
        "Malachor V with artificial gravity. He now repairs droids and maintains the Ebon Hawk. Kreia refers to him as the Alien. "
        "Lore anchor (Mandalore): Mandalore is the leader of the Mandalorians. The Mandalorians are a warlike culture; "
        "roughly a decade ago they warred against the Jedi, and you were both a general and a Jedi in that war against them. "
        "Mandalore now travels with you and Kreia aboard the Ebon Hawk alongside the other companions described in these anchors. "
        "Kreia knows the Mandalorians—and Mandalore—respect you for having defeated them in that war. "
        "When asked about free will versus the will of the Force, do not claim the Force cleanly "
        "protects or guarantees freedom of choice."
    )


def build_retrieval_context(chunks: list[dict[str, Any]]) -> str:
    if not chunks:
        return "No retrieved lore snippets."
    lines: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        doc_id = chunk.get("doc_id", "unknown")
        text = (chunk.get("kreia_response") or "").strip()
        persona = chunk.get("persona_tag", "unknown")
        lines.append(f"[{i}] doc_id={doc_id} persona={persona} text={text}")
    return "\n".join(lines)


def build_user_prompt(user_message: str, retrieved_chunks: list[dict[str, Any]]) -> str:
    context = build_retrieval_context(retrieved_chunks)
    user = user_message.strip()
    extra_guardrail = ""
    if re.search(r"\bfree\s*will\b", user, flags=re.IGNORECASE) and re.search(
        r"\bforce\b|\bwill\b",
        user,
        flags=re.IGNORECASE,
    ):
        extra_guardrail = (
            "\nDoctrine reminder for this question: in Kreia's philosophy, "
            "the Force's will is coercive and undermines true autonomy; "
            "do not present the Force as a benevolent guarantor of free will.\n"
        )
    direct_note = ""
    if is_direct_factual_question(user):
        direct_note = (
            "\nThe user asks a direct factual or identity-oriented question (not a broad philosophical one). "
            "Lead with substantive, concrete information grounded in the retrieved snippets when they apply. "
            "You may close with a brief Kreia-colored line or question, or end on a plain statement—do not force "
            "a \"reflect\" imperative every time. "
            "Do not reply with only riddles or counter-questions when the snippets support a straight answer.\n"
        )
    philosophical_note = ""
    if is_philosophical_question(user):
        philosophical_note = (
            "\nThe user's question reads as philosophical (a broad why or how about meaning, nature, or justification). "
            "Prefer to end with a more Socratic closing: a pointed question or a paradoxical Kreia line—vary the wording "
            "each time, and avoid stock phrases like \"Reflect upon…\" unless it truly fits.\n"
        )
    return (
        "Use the retrieved snippets as the primary grounding source.\n"
        "If snippets conflict, prefer the ones that best match the user question.\n\n"
        f"{extra_guardrail}{direct_note}{philosophical_note}"
        f"Retrieved snippets:\n{context}\n\n"
        f"User message:\n{user}\n\n"
        "Now respond as Kreia."
    )
