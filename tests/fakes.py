"""A stand-in for the language model, used only in tests.

It answers like a careful extractor would on the three sample recordings,
including one deliberately wrong (negated) decision so the grounding checks are
exercised. The real system calls the model; see sitetruth/llm.py.
"""

from __future__ import annotations


def _d(item, attr, value, idx, quote, role):
    return {"item_tag": item, "attribute": attr, "value": value, "segment_indices": idx, "quote": quote,
            "speaker_role": role, "confidence": 0.9}


RESPONSES = {
    "Starting the level three plant room walk": {
        "decisions": [
            _d("CH-1", "install_location", "L3-PR", [1],
               "Chillers C. H. one and C. H. two stay in the level three plant room", "site manager"),
            _d("CH-2", "install_location", "L3-PR", [1],
               "Chillers C. H. one and C. H. two stay in the level three plant room", "site manager"),
            _d("P-7", "install_location", "L3-PR", [2],
               "Condenser pump P. seven also goes in the level three plant room.", "mechanical lead"),
        ],
        "unresolved": [],
    },
    "Level four walk": {
        "decisions": [
            _d("CH-2", "install_location", "L3-PR", [2],
               "chiller C. H. two will not go in the level three plant room.", "site manager"),
            _d("CH-2", "install_location", "L4-PR", [3],
               "Chiller C. H. two goes to the level four plant room instead.", "site manager"),
            _d("AHU-3", "install_location", "L4-PR", [4],
               "Air handler A. H. U. three stays in the level four plant room.", "mechanical lead"),
        ],
        "unresolved": [],
    },
    "exhaust fan model E. F. forty before January": {
        "decisions": [
            _d("EF-4", "model", "EF-45", [2],
               "We accept model E. F. forty five for exhaust fan E. F. four.", "site manager"),
            _d("CT-9", "install_location", "roof", [3], "cooling tower C. T. nine will go on the roof.",
               "procurement lead"),
        ],
        "unresolved": [],
    },
}


class FakeExtractorModel:
    def __init__(self):
        self.calls = 0

    def complete_json(self, system, user, images=None, model=None):
        self.calls += 1
        for marker, resp in RESPONSES.items():
            if marker in user:
                return resp, {"model": "fake", "input_tokens": 0, "output_tokens": 0, "latency_s": 0.0}
        return {"decisions": [], "unresolved": []}, {"model": "fake"}
