"""Episodic memory system inspired by TradingAgents.

Stores post-trade reflections and retrieves similar past situations
using BM25 to help agents learn from experience without fine-tuning.
"""

import json
import logging
import os
from datetime import datetime
from pathlib import Path

from ..data.models import FinalRecommendation, TradeMemoryEntry
from ..llm.provider import LLMProvider
from .bm25 import BM25Index

logger = logging.getLogger(__name__)

REFLECTION_PROMPT = """You are a trading performance analyst reviewing a past trade recommendation.

Given the original recommendation and the actual outcome, reflect on what went right or wrong for each agent role.

Original recommendation:
- Symbol: {symbol}
- Signal: {signal} (Confidence: {confidence:.0%})
- Price at signal: ${price_at_signal:.2f}
- Price after: ${price_after:.2f}
- Return: {return_pct:+.2f}%
- Technical summary: {technical_summary}
- Fundamental summary: {fundamental_summary}
- Sentiment summary: {sentiment_summary}
{debate_section}

Respond with a JSON object:
{{
  "reflection": "2-3 sentence overall assessment of the recommendation quality",
  "lessons": ["lesson 1", "lesson 2", "lesson 3"],
  "agent_reflections": {{
    "technical": "what the technical analysis got right/wrong",
    "fundamental": "what the fundamental analysis got right/wrong",
    "sentiment": "what the sentiment analysis got right/wrong",
    "risk": "whether risk assessment was appropriate",
    "strategist": "whether the final synthesis was well-calibrated"
  }}
}}"""


class EpisodicMemory:
    """BM25-indexed episodic memory for trade reflections."""

    def __init__(self, memory_dir: str = "data/memory", llm: LLMProvider | None = None):
        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.memory_file = self.memory_dir / "trade_memories.jsonl"
        self.llm = llm

        # Load existing memories
        self.memories: list[TradeMemoryEntry] = []
        self.index = BM25Index()
        self._load_memories()

    def _load_memories(self):
        """Load memories from JSONL file and build BM25 index."""
        if not self.memory_file.exists():
            return

        docs = []
        for line in self.memory_file.read_text().strip().split("\n"):
            if not line.strip():
                continue
            try:
                entry = TradeMemoryEntry.model_validate_json(line)
                self.memories.append(entry)
                docs.append(self._entry_to_doc(entry))
            except Exception as e:
                logger.warning(f"Skipping corrupt memory entry: {e}")

        if docs:
            self.index.add_documents(docs)
            logger.info(f"Loaded {len(self.memories)} trade memories")

    def _entry_to_doc(self, entry: TradeMemoryEntry) -> str:
        """Convert a memory entry to a searchable document string."""
        parts = [
            entry.symbol,
            entry.signal,
            entry.reflection,
            " ".join(entry.lessons),
        ]
        for role, text in entry.agent_reflections.items():
            parts.append(f"{role}: {text}")
        return " ".join(parts)

    def recall(self, symbol: str, context: str, top_k: int = 2) -> list[TradeMemoryEntry]:
        """Retrieve the most relevant past trade memories for a given situation."""
        if not self.memories:
            return []

        query = f"{symbol} {context}"
        results = self.index.query(query, top_k=top_k)

        recalled = []
        for doc_idx, score in results:
            if score > 0:
                recalled.append(self.memories[doc_idx])

        if recalled:
            logger.info(
                f"Recalled {len(recalled)} past memories for {symbol}: "
                + ", ".join(f"{m.symbol}({m.trade_date})" for m in recalled)
            )
        return recalled

    def format_recall_context(self, memories: list[TradeMemoryEntry]) -> str:
        """Format recalled memories as context for agents."""
        if not memories:
            return ""

        lines = ["\n=== Past Trade Lessons (Episodic Memory) ==="]
        for i, mem in enumerate(memories, 1):
            ret = f"{mem.return_pct:+.1f}%" if mem.return_pct is not None else "N/A"
            lines.extend([
                f"\n--- Memory {i}: {mem.symbol} ({mem.trade_date}) ---",
                f"Signal: {mem.signal} | Outcome: {ret}",
                f"Reflection: {mem.reflection}",
                f"Lessons: {'; '.join(mem.lessons)}",
            ])

        # Add accuracy statistics for confidence calibration
        stats = self.get_accuracy_stats()
        if stats:
            lines.append(stats)

        return "\n".join(lines)

    def get_accuracy_stats(self) -> str:
        """Compute historical accuracy stats for confidence calibration."""
        if len(self.memories) < 3:
            return ""

        completed = [m for m in self.memories if m.return_pct is not None]
        if len(completed) < 3:
            return ""

        total = len(completed)
        bullish_correct = sum(
            1 for m in completed
            if m.signal in ("BUY", "STRONG_BUY") and m.return_pct and m.return_pct > 0
        )
        bearish_correct = sum(
            1 for m in completed
            if m.signal in ("SELL", "STRONG_SELL") and m.return_pct and m.return_pct < 0
        )
        bullish_total = sum(1 for m in completed if m.signal in ("BUY", "STRONG_BUY"))
        bearish_total = sum(1 for m in completed if m.signal in ("SELL", "STRONG_SELL"))

        avg_return = sum(m.return_pct for m in completed if m.return_pct) / total
        avg_confidence = sum(m.confidence for m in completed) / total

        lines = [
            "\n--- Historical Accuracy (Confidence Calibration) ---",
            f"Total trades tracked: {total}",
        ]
        if bullish_total > 0:
            lines.append(f"Bullish accuracy: {bullish_correct}/{bullish_total} ({bullish_correct/bullish_total:.0%})")
        if bearish_total > 0:
            lines.append(f"Bearish accuracy: {bearish_correct}/{bearish_total} ({bearish_correct/bearish_total:.0%})")
        lines.append(f"Average return: {avg_return:+.1f}% | Average confidence: {avg_confidence:.0%}")

        # Calibration guidance
        if bullish_total >= 3 and bullish_correct / bullish_total < 0.5:
            lines.append("⚠️ Bullish signals have been over-optimistic historically — consider reducing confidence for BUY/STRONG_BUY")
        if bearish_total >= 3 and bearish_correct / bearish_total < 0.5:
            lines.append("⚠️ Bearish signals have been over-pessimistic — consider reducing confidence for SELL/STRONG_SELL")

        return "\n".join(lines)

    def reflect_and_remember(
        self,
        recommendation: FinalRecommendation,
        price_after: float,
    ) -> TradeMemoryEntry:
        """Create a post-trade reflection and store it in memory."""
        return_pct = (
            (price_after - recommendation.current_price)
            / recommendation.current_price
            * 100
        )

        debate_section = ""
        if recommendation.debate_summary:
            debate_section = f"- Debate summary: {recommendation.debate_summary}"

        entry = TradeMemoryEntry(
            symbol=recommendation.symbol,
            trade_date=recommendation.generated_at.strftime("%Y-%m-%d"),
            signal=recommendation.signal.value,
            confidence=recommendation.confidence,
            price_at_signal=recommendation.current_price,
            price_after=price_after,
            return_pct=round(return_pct, 2),
        )

        # Use LLM for reflection if available
        if self.llm:
            try:
                prompt = REFLECTION_PROMPT.format(
                    symbol=recommendation.symbol,
                    signal=recommendation.signal.value,
                    confidence=recommendation.confidence,
                    price_at_signal=recommendation.current_price,
                    price_after=price_after,
                    return_pct=return_pct,
                    technical_summary=recommendation.technical_summary,
                    fundamental_summary=recommendation.fundamental_summary,
                    sentiment_summary=recommendation.sentiment_summary,
                    debate_section=debate_section,
                )
                raw = self.llm.chat(
                    "You are a trading performance analyst. Respond only with valid JSON.",
                    prompt,
                )
                data = LLMProvider._extract_json(raw)
                entry.reflection = data.get("reflection", "")
                entry.lessons = data.get("lessons", [])
                entry.agent_reflections = data.get("agent_reflections", {})
            except Exception as e:
                logger.warning(f"LLM reflection failed, using basic reflection: {e}")
                entry.reflection = (
                    f"{recommendation.symbol} was rated {recommendation.signal.value} "
                    f"at ${recommendation.current_price:.2f}. "
                    f"Actual return: {return_pct:+.2f}%."
                )
                entry.lessons = [
                    f"Signal accuracy: {'correct' if (return_pct > 0) == (recommendation.signal.value in ('BUY', 'STRONG_BUY')) else 'incorrect'}"
                ]
        else:
            entry.reflection = (
                f"{recommendation.symbol} was rated {recommendation.signal.value} "
                f"at ${recommendation.current_price:.2f}. Actual return: {return_pct:+.2f}%."
            )
            entry.lessons = [
                f"Signal accuracy: {'correct' if (return_pct > 0) == (recommendation.signal.value in ('BUY', 'STRONG_BUY')) else 'incorrect'}"
            ]

        # Persist
        self._save_entry(entry)
        logger.info(
            f"Stored reflection for {entry.symbol}: "
            f"{entry.signal} → {entry.return_pct:+.2f}% | {entry.reflection[:80]}..."
        )
        return entry

    def _save_entry(self, entry: TradeMemoryEntry):
        """Append entry to JSONL file and update index."""
        with open(self.memory_file, "a") as f:
            f.write(entry.model_dump_json() + "\n")
        self.memories.append(entry)
        self.index.add_documents([self._entry_to_doc(entry)])
