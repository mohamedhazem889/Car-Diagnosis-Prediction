import json
from pathlib import Path
from typing import Optional
from difflib import SequenceMatcher


class DTCRetriever:
    """Retrieves DTC code information from the knowledge base."""

    def __init__(self, kb_path: Optional[Path] = None):
        self.kb_path = kb_path or Path(__file__).parent / "data" / "comprehensive_dtc_kb.json"
        self.fallback_path = Path(__file__).parent.parent / "data" / "fallback_dtc_kb.json"
        self._kb = None

    def _load_kb(self) -> dict:
        if self._kb is not None:
            return self._kb

        kb = {}

        if self.kb_path.exists():
            with open(self.kb_path, "r", encoding="utf-8") as f:
                kb.update(json.load(f))

        if self.fallback_path.exists():
            with open(self.fallback_path, "r", encoding="utf-8") as f:
                fallback = json.load(f)
                for code, entry in fallback.items():
                    if code not in kb:
                        kb[code] = entry

        self._kb = kb
        return kb

    def get_by_code(self, dtc_code: str) -> Optional[dict]:
        """Get information for a specific DTC code."""
        kb = self._load_kb()
        code = dtc_code.upper().strip()

        if code in kb:
            entry = kb[code].copy()
            entry["dtc_code"] = code
            entry["match_type"] = "exact"
            return entry

        for key in kb:
            if key.startswith(code) or code.startswith(key):
                entry = kb[key].copy()
                entry["dtc_code"] = key
                entry["match_type"] = "prefix"
                return entry

        return None

    def search_by_symptoms(self, symptoms: list, top_k: int = 5) -> list:
        """Search for DTC codes matching given symptoms."""
        kb = self._load_kb()
        results = []

        symptom_text = " ".join(symptoms).lower()

        for code, entry in kb.items():
            if code.startswith("CATEGORY::"):
                continue

            entry_symptoms = " ".join(entry.get("symptoms", [])).lower()
            entry_desc = entry.get("description", "").lower()
            entry_text = f"{entry_symptoms} {entry_desc}"

            score = self._compute_similarity(symptom_text, entry_text)
            if score > 0.1:
                result = entry.copy()
                result["dtc_code"] = code
                result["relevance_score"] = score
                results.append(result)

        results.sort(key=lambda x: x["relevance_score"], reverse=True)
        return results[:top_k]

    def search_by_keywords(self, keywords: list, top_k: int = 5) -> list:
        """Search for DTC codes matching keywords."""
        kb = self._load_kb()
        results = []

        for code, entry in kb.items():
            if code.startswith("CATEGORY::"):
                continue

            entry_text = json.dumps(entry).lower()
            matches = sum(1 for kw in keywords if kw.lower() in entry_text)
            if matches > 0:
                result = entry.copy()
                result["dtc_code"] = code
                result["keyword_matches"] = matches
                results.append(result)

        results.sort(key=lambda x: x["keyword_matches"], reverse=True)
        return results[:top_k]

    def get_category_info(self, category: str) -> Optional[dict]:
        """Get category-level information."""
        kb = self._load_kb()
        cat_key = f"CATEGORY::{category.lower().replace(' ', '_')}"

        if cat_key in kb:
            return kb[cat_key]

        for key, entry in kb.items():
            if key.startswith("CATEGORY::") and category.lower() in key.lower():
                return entry

        return None

    def format_context(self, entries: list, max_items: int = 5) -> str:
        """Format retrieved entries into a context string for the LLM."""
        parts = []
        for i, entry in enumerate(entries[:max_items]):
            code = entry.get("dtc_code", "Unknown")
            title = entry.get("title", "Unknown")
            desc = entry.get("description", "")

            part = f"[{i+1}] DTC {code}: {title}"
            if desc:
                part += f"\n    {desc[:200]}"
            if entry.get("symptoms"):
                part += f"\n    Symptoms: {', '.join(entry['symptoms'][:5])}"
            if entry.get("causes"):
                part += f"\n    Causes: {', '.join(entry['causes'][:3])}"
            if entry.get("repairs"):
                part += f"\n    Repairs: {', '.join(entry['repairs'][:3])}"

            parts.append(part)

        return "\n\n".join(parts)

    def _compute_similarity(self, text1: str, text2: str) -> float:
        """Compute similarity between two texts."""
        words1 = set(text1.split())
        words2 = set(text2.split())

        if not words1 or not words2:
            return 0.0

        intersection = words1 & words2
        union = words1 | words2

        return len(intersection) / len(union) if union else 0.0

    def get_all_codes(self) -> list:
        """Get all DTC codes in the knowledge base."""
        kb = self._load_kb()
        return [code for code in kb.keys() if not code.startswith("CATEGORY::")]

    def get_statistics(self) -> dict:
        """Get statistics about the knowledge base."""
        kb = self._load_kb()
        codes = [c for c in kb.keys() if not c.startswith("CATEGORY::")]
        categories = [c for c in kb.keys() if c.startswith("CATEGORY::")]

        systems = {}
        for code, entry in kb.items():
            if code.startswith("CATEGORY::"):
                continue
            system = entry.get("system", "unknown")
            systems[system] = systems.get(system, 0) + 1

        return {
            "total_codes": len(codes),
            "categories": len(categories),
            "systems": systems,
        }
