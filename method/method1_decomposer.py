"""Method 1: Frame-Aware Structured Query Decomposer (CPU GGUF + Double-Negation + WSD Guard)."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from .config import NegationConstraint, ParsedQuery, RelationType, ScopeType

# Privative / non-literal modifiers that cancel real-world taxonomic entailment
PRIVATIVE_MODIFIERS = {
    "fake", "toy", "plastic", "wooden", "paper", "model", "drawing", "picture",
    "statue", "stuffed", "plush", "chocolate", "virtual", "miniature",
    "artificial", "wax", "stone", "sand", "snow", "ice", "origami", "bronze",
    "clay", "ceramic",
}

DOUBLE_NEGATION_PATTERNS: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bnot\s+without\s+sleeves\b", re.I), "wearing a sleeved shirt"),
    (re.compile(r"\bnot\s+without\s+(?:a|an)\s+(\w+)\b", re.I), r"with a \1"),
    (re.compile(r"\bnot\s+without\s+(\w+)\b", re.I), r"with \1"),
    (re.compile(r"\bnot\s+un(\w+)\b", re.I), r"\1"),
]

MORPHOLOGICAL_LEX_EXPANSION: Dict[str, List[str]] = {
    "bareheaded": ["hat", "cap", "helmet", "hood"],
    "headwear": ["hat", "cap", "helmet", "hood"],
    "barefoot": ["shoes", "sneakers", "boots", "sandals"],
    "sleeveless": ["long sleeves", "sleeved shirt"],
    "motionless": ["running", "jumping", "walking", "dancing"],
}

DYNAMIC_ACTION_CUES = {
    "running", "jumping", "walking", "kicking", "throwing", "catching",
    "nodding", "waving", "dancing", "eating", "drinking", "smiling",
    "laughing", "playing", "talking", "moving", "falling", "climbing",
}

GARMENT_NOUNS = {
    "shirt", "jacket", "coat", "hat", "cap", "helmet", "glasses", "sunglasses",
    "pants", "jeans", "shorts", "skirt", "dress", "shoes", "boots", "tie",
    "hood", "scarf", "gloves", "watch", "suit", "sweater", "vest",
}


def fold_double_negations(text: str) -> str:
    """Deterministically fold even-layered negations into affirmative phrases."""
    out = text
    for pattern, repl in DOUBLE_NEGATION_PATTERNS:
        out = pattern.sub(repl, out)
    return re.sub(r"\s+", " ", out).strip()


STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "with", "of", "to", "and", "or", "by", "from", "for",
    "that", "this", "these", "those", "it", "its", "there", "here", "s",
    "do", "does", "did", "can", "could", "will", "would", "has", "have", "had",
    "wearing", "holding", "having", "showing", "featuring", "containing",
    "scene", "scenes", "video", "videos", "image", "images", "clip", "clips",
    "picture", "frame", "frames", "feature", "features", "show", "shows",
    "depict", "depicts", "other", "any", "some", "all", "no", "not",
}


def _extract_nouns_and_adjs(phrase: str) -> Tuple[List[str], List[str], List[str]]:
    """Lightweight POS extraction using NLTK if available, else stopword-filtered fallback."""
    tokens = re.findall(r"[a-zA-Z]+", phrase.lower())
    try:
        import nltk
        tagged = nltk.pos_tag(tokens)
        nouns = [w for i, (w, t) in enumerate(tagged)
                 if t.startswith("NN") and w not in STOPWORDS and (i == 0 or tokens[i - 1] not in PRIVATIVE_MODIFIERS)]
        verbs = [w for w, t in tagged if t.startswith("VB") and w not in STOPWORDS]
        adjs = [w for w, t in tagged if t.startswith("JJ") and w not in PRIVATIVE_MODIFIERS and w not in STOPWORDS]
        return nouns, verbs, adjs
    except Exception:
        filtered = [
            w for i, w in enumerate(tokens)
            if w not in STOPWORDS and (i == 0 or tokens[i - 1] not in PRIVATIVE_MODIFIERS)
        ]
        return filtered, [], []


def check_taxonomic_conflict(A: str, B_k: str, full_query: str = "") -> Tuple[bool, Optional[str]]:
    """WSD Taxonomic Guard: detect A <= B_k contradiction while respecting privative modifiers."""
    if not A or not B_k:
        return False, None

    a_checked = re.sub(
        r"\b(?:speaks?|talks?|speaking|talking|chatting)\s+(?:about|of)\s+(?:(?:a|an|the)\s+)?[a-zA-Z]+\b",
        "",
        A,
        flags=re.I,
    )
    nouns_a, verbs_a, adjs_a = _extract_nouns_and_adjs(a_checked)
    nouns_b, verbs_b, adjs_b = _extract_nouns_and_adjs(B_k)

    # Exact lexical contradiction on adjectives/modifiers (e.g., "red car" not "red")
    for adj_b in adjs_b:
        if adj_b in adjs_a and len(nouns_b) == 0:
            return True, f"Adjective contradiction: '{adj_b}' in both A and B_k"

    try:
        from nltk.corpus import wordnet as wn
        from nltk.wsd import lesk

        b_tokens = re.findall(r"[a-zA-Z]+", B_k.lower())
        # Contrastive / compound modifiers in B_k (e.g. "desert landscape", "real net", "melting metal")
        has_extra_mod_b = len(b_tokens) > 1 or bool(adjs_b)

        context_tokens = re.findall(r"[a-zA-Z]+", (full_query or f"{A} {B_k}").lower())
        for na in nouns_a:
            syn_a = lesk(context_tokens, na, pos=wn.NOUN) or (wn.synsets(na, pos=wn.NOUN)[:1] or [None])[0]
            if syn_a is None:
                continue
            hyper_a = set(s for path in syn_a.hypernym_paths() for s in path)
            for nb in nouns_b:
                if na == nb and not has_extra_mod_b:
                    return True, f"Noun self-contradiction: '{na}' in A and B_k"
                # Contrastive style pairs (cartoon vs movie) are valid visual distinctions, not logical conflicts
                if {na, nb} <= {"cartoon", "animation", "anime", "movie", "film", "cinema"}:
                    continue
                syn_b = lesk(context_tokens, nb, pos=wn.NOUN) or (wn.synsets(nb, pos=wn.NOUN)[:1] or [None])[0]
                if syn_b is not None and syn_b in hyper_a and not has_extra_mod_b:
                    return True, f"Taxonomic conflict: '{na}' <= '{nb}'"
        for va in verbs_a:
            syn_a = lesk(context_tokens, va, pos=wn.VERB) or (wn.synsets(va, pos=wn.VERB)[:1] or [None])[0]
            if syn_a is None:
                continue
            hyper_a = set(s for path in syn_a.hypernym_paths() for s in path)
            for vb in verbs_b:
                syn_b = lesk(context_tokens, vb, pos=wn.VERB) or (wn.synsets(vb, pos=wn.VERB)[:1] or [None])[0]
                if syn_b is not None and syn_b in hyper_a and not nouns_b and not has_extra_mod_b:
                    return True, f"Verb taxonomic conflict: '{va}' <= '{vb}'"
    except Exception:
        b_tokens = re.findall(r"[a-zA-Z]+", B_k.lower())
        if len(b_tokens) <= 1 and not adjs_b:
            for na in nouns_a:
                if na in nouns_b:
                    return True, f"Lexical noun conflict: '{na}'"

    return False, None


class QueryDecomposer:
    """Method 1: Constrained JSON Query Decomposer using Qwen2.5-1.5B GGUF on CPU RAM."""

    SYSTEM_PROMPT = (
        "You decompose video/image search queries into strict JSON with keys:\n"
        "- 'A': affirmative visual description string (what MUST be visible; '' ONLY if pure negation with no positive subject/scene).\n"
        "- 'constraints': list of negated constraints, each with keys:\n"
        "  - 'B_k': concise negated concept/action/object (NO 'no'/'not'/'without', NO trailing 'appears'/'present').\n"
        "  - 'H_k': list of subject anchor nouns from A (e.g. ['man']), or [] if global.\n"
        "  - 'C_keep': list of protected concepts in A that must NOT be penalized (e.g. ['shirt'] when B_k='white shirt').\n"
        "  - 'E_lex': list of 1-4 concise synonyms/visual variants of B_k.\n"
        "  - 'rel_k': one of ['intrinsic_attr','co_object','garment_attr','global'].\n"
        "  - 'scope_k': one of ['static_frame','micro_temporal','hybrid_AND','hybrid_OR'].\n"
        "Output ONLY valid JSON."
    )

    FEW_SHOT_MESSAGES: List[Dict[str, str]] = [
        {
            "role": "user",
            "content": "A cartoon clip shows Pokémon dancing, with no hiking scenes present.",
        },
        {
            "role": "assistant",
            "content": json.dumps({
                "A": "A cartoon clip shows Pokémon dancing",
                "constraints": [{
                    "B_k": "hiking",
                    "H_k": [],
                    "C_keep": [],
                    "E_lex": ["hiking", "hiker", "trail walking"],
                    "rel_k": "global",
                    "scope_k": "hybrid_AND",
                }],
            }),
        },
        {
            "role": "user",
            "content": "No puzzle is present, instead a video game car is driving recklessly.",
        },
        {
            "role": "assistant",
            "content": json.dumps({
                "A": "a video game car driving recklessly",
                "constraints": [{
                    "B_k": "puzzle",
                    "H_k": [],
                    "C_keep": [],
                    "E_lex": ["puzzle", "jigsaw puzzle"],
                    "rel_k": "global",
                    "scope_k": "static_frame",
                }],
            }),
        },
        {
            "role": "user",
            "content": "A man in a room wearing a shirt that is not white, and no one is smiling.",
        },
        {
            "role": "assistant",
            "content": json.dumps({
                "A": "A man in a room wearing a shirt",
                "constraints": [
                    {
                        "B_k": "white shirt",
                        "H_k": ["man"],
                        "C_keep": ["shirt"],
                        "E_lex": ["white shirt"],
                        "rel_k": "garment_attr",
                        "scope_k": "static_frame",
                    },
                    {
                        "B_k": "smiling",
                        "H_k": ["man"],
                        "C_keep": [],
                        "E_lex": ["smiling", "laughing"],
                        "rel_k": "intrinsic_attr",
                        "scope_k": "hybrid_AND",
                    },
                ],
            }),
        },
        {
            "role": "user",
            "content": "Two persons work together on a supercomputer, each wearing headphones.",
        },
        {
            "role": "assistant",
            "content": json.dumps({
                "A": "Two persons working together on a supercomputer wearing headphones",
                "constraints": [],
            }),
        },
    ]

    def __init__(
        self,
        gguf_path: Optional[str] = None,
        hf_model_id: Optional[str] = None,
        n_threads: int = 6,
    ) -> None:
        self.gguf_path = gguf_path
        self.hf_model_id = hf_model_id
        self.n_threads = n_threads
        self._llm = None
        self._hf_model = None
        self._hf_tokenizer = None
        self._cache: Dict[str, ParsedQuery] = {}

    def _load_llm(self) -> None:
        if self._llm is None and self.gguf_path:
            from llama_cpp import Llama
            self._llm = Llama(
                model_path=self.gguf_path,
                n_ctx=2048,
                n_threads=self.n_threads,
                n_gpu_layers=0,  # 0 GB VRAM by default
                verbose=False,
            )
        if self._hf_model is None and self.hf_model_id:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self._hf_tokenizer = AutoTokenizer.from_pretrained(self.hf_model_id)
            self._hf_model = AutoModelForCausalLM.from_pretrained(
                self.hf_model_id,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto",
            )
            self._hf_model.eval()

    def unload(self) -> None:
        """Free LLM weights from RAM/VRAM after offline batch pre-parsing."""
        self._llm = None
        self._hf_model = None
        self._hf_tokenizer = None
        try:
            import gc, torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def load_cache_jsonl(self, jsonl_path: str) -> int:
        """Load pre-parsed queries from a JSONL file into memory cache."""
        count = 0
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                constraints = [
                    NegationConstraint(
                        B_k=c["B_k"],
                        H_k=c.get("H_k", []),
                        C_keep=c.get("C_keep", []),
                        E_lex=c.get("E_lex", [c["B_k"]]),
                        rel_k=c.get("rel_k", "global"),
                        scope_k=c.get("scope_k", "static_frame"),
                    )
                    for c in rec.get("constraints", [])
                ]
                self._cache[rec["raw_query"]] = ParsedQuery(
                    raw_query=rec["raw_query"],
                    A=rec.get("A", ""),
                    constraints=constraints,
                    is_taxonomic_conflict=bool(rec.get("is_taxonomic_conflict", False)),
                    conflict_reason=rec.get("conflict_reason"),
                )
                count += 1
        return count

    def save_cache_jsonl(self, jsonl_path: str) -> None:
        """Save all cached ParsedQuery objects to a JSONL file."""
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for pq in self._cache.values():
                rec = {
                    "raw_query": pq.raw_query,
                    "A": pq.A,
                    "is_taxonomic_conflict": pq.is_taxonomic_conflict,
                    "conflict_reason": pq.conflict_reason,
                    "constraints": [
                        {
                            "B_k": c.B_k,
                            "H_k": c.H_k,
                            "C_keep": c.C_keep,
                            "E_lex": c.E_lex,
                            "rel_k": c.rel_k,
                            "scope_k": c.scope_k,
                        }
                        for c in pq.constraints
                    ],
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _heuristic_parse(self, query: str) -> Dict[str, Any]:
        """Clause-aware fallback parser handling front-loaded negations and NegBench phrasing."""
        q = query.strip()
        # Split into discourse clauses (including dashes, 'nor', and inline participial negations)
        clauses = [
            c.strip(" ,.;")
            for c in re.split(
                r"(?:[,;–—]+|\.\s+|\s+\b(?:but|instead\s+of|instead|however|while|whereas|yet|as|where|when|just)\b\s+|(?<!^)\s+(?=\b(?:not\s+\w+ing|without|with\s+no|unaccompanied\s+by|neither|nor)\b))",
                q,
                flags=re.I,
            )
            if c and c.strip(" ,.;")
        ]

        neg_cue_re = re.compile(
            r"\b(?:with\s+no|without|not|no|never|neither|nor|lacks?|absent|missing|"
            r"unaccompanied(?:\s+by)?|instead\s+of|"
            r"doesn['’]t|don['’]t|isn['’]t|aren['’]t|won['’]t|can['’]t|"
            r"nowhere\s+to\s+be\s+seen|devoid\s+of|free\s+of|far\s+removed\s+from|far\s+from|"
            r"(?:despite\s+the\s+)?absence\s+of)\b|\b\w+-free\b",
            re.I,
        )
        neg_strip_re = re.compile(
            r"^(?:there\s*(?:'s|’s|is|are)?\s*)?"
            r"(?:(?:the\s+(?:video|scene|image|clip|frame)\s+)?"
            r"(?:does\s+not\s+(?:feature|show|contain|include|depict)|"
            r"do\s+not\s+(?:feature|show|contain|include|depict)|"
            r"(?:is|are)?\s*(?:devoid\s+of|free\s+of|far\s+from|without|lacking|missing)|"
            r"(?:features?|shows?|depicts?|contains?|includes?)\s+no|with\s+no|no|not|never)\s+)+",
            re.I,
        )
        tail_strip_re = re.compile(
            r"\b(?:is\s+nowhere\s+to\s+be\s+seen|are\s+nowhere\s+to\s+be\s+seen|"
            r"nowhere\s+to\s+be\s+seen|is\s+absent|are\s+absent|is\s+missing|"
            r"in\s+the\s+video|in\s+this\s+video|in\s+the\s+scene|in\s+sight|"
            r"takes?\s+place|appears?|is\s+present|are\s+present|present|visible|shown|scenes?)\b",
            re.I,
        )
        pos_lead_re = re.compile(
            r"^(?:only|instead|just|it\s+does\s+show|there\s+is|there\s+are)\s+",
            re.I,
        )

        pos_clauses: List[str] = []
        constraints: List[Dict[str, Any]] = []

        for cl in clauses:
            if neg_cue_re.search(cl):
                # Handle X-free (e.g. "dance-free", "people-free")
                m_free = re.search(r"\b(\w+)-free\b", cl, re.I)
                if m_free:
                    b_clean = m_free.group(1).lower()
                else:
                    # Handle "X is/are nowhere to be seen", "with no X", "instead of X", "neither (of them) X"
                    b_clean = neg_strip_re.sub("", cl).strip(" ,.;")
                    b_clean = re.sub(
                        r"^.*?\b(?:with\s+no|without|devoid\s+of|free\s+of|far\s+from|unaccompanied\s+by|instead\s+of|lacks?|neither|nor|no|not)\s+(?:of\s+(?:them|us|those|these)\s+|any\s+)?",
                        "",
                        b_clean,
                        flags=re.I,
                    ).strip(" ,.;")
                    b_clean = tail_strip_re.sub("", b_clean).strip(" ,.;")
                    b_clean = re.sub(r"^(?:any|a|an)\s+|\s+\b(?:is|are|was|were)\b$", "", b_clean, flags=re.I).strip(" ,.;")

                if not b_clean or re.match(r"^(?:video|scene|image|it|there)$", b_clean, re.I):
                    continue

                tokens = set(re.findall(r"[a-zA-Z]+", b_clean.lower()))
                scope: ScopeType = "static_frame"
                if tokens & DYNAMIC_ACTION_CUES:
                    scope = "hybrid_AND" if len(tokens) > 1 else "micro_temporal"
                garment_hit = sorted(tokens & GARMENT_NOUNS)
                rel: RelationType = "garment_attr" if garment_hit else "global"
                e_lex = MORPHOLOGICAL_LEX_EXPANSION.get(b_clean.lower(), [b_clean])
                constraints.append({
                    "B_k": b_clean,
                    "H_k": [],
                    "C_keep": [],
                    "E_lex": e_lex[:4],
                    "rel_k": rel,
                    "scope_k": scope,
                })
            else:
                cl_clean = pos_lead_re.sub("", cl).strip(" ,.;")
                if cl_clean and not re.match(r"^(?:the\s+(?:video|scene)\s+(?:shows|depicts))$", cl_clean, re.I):
                    pos_clauses.append(cl_clean)

        A = ", ".join(pos_clauses).strip(" ,.;")
        if re.match(r"^(?:a\s+frame|frames?|videos?|scenes?)$", A, re.I):
            A = ""

        # Attach subject anchor H_k from A for garment_attr constraints
        if A:
            subj = re.findall(r"\b(man|woman|person|child|boy|girl|dog|cyclist)\b", A.lower())
            if subj:
                for c in constraints:
                    if c["rel_k"] == "garment_attr" and not c["H_k"]:
                        c["H_k"] = [subj[0]]

        # Handle morphological negations inside A
        for morph, expanded in MORPHOLOGICAL_LEX_EXPANSION.items():
            if re.search(rf"\b{morph}\b", A, re.I):
                A = re.sub(rf"\b{morph}\b", "", A, flags=re.I).strip()
                subj = re.findall(r"\b(man|woman|person|child|boy|girl|cyclist)\b", A.lower())
                constraints.append({
                    "B_k": expanded[0],
                    "H_k": [subj[0]] if subj else [],
                    "C_keep": [],
                    "E_lex": expanded[:4],
                    "rel_k": "co_object",
                    "scope_k": "static_frame",
                })
        return {"A": re.sub(r"\s+", " ", A).strip(), "constraints": constraints}

    def post_validate_and_repair(
        self, folded_query: str, data: Optional[Dict[str, Any]]
    ) -> Tuple[Dict[str, Any], bool]:
        """Validate LLM JSON output and repair dropped A, pure negation, or hallucinated B."""
        repaired = False
        heur = self._heuristic_parse(folded_query)
        if not isinstance(data, dict):
            return heur, True

        has_neg_cue = bool(
            re.search(
                r"\b(?:with\s+no|without|not|no|never|neither|nor|lacks?|lacking|absent|missing|"
                r"unaccompanied(?:\s+by)?|instead\s+of|"
                r"doesn['’]t|don['’]t|isn['’]t|aren['’]t|won['’]t|can['’]t|"
                r"nowhere\s+to\s+be\s+seen|devoid\s+of|free\s+of|far\s+(?:removed\s+)?from|"
                r"omits?|omitting|absence\s+of|whereas|bareheaded|barefoot|sleeveless|motionless)\b|\b\w+-free\b",
                folded_query,
                re.I,
            )
        )

        # Pure-negation single-clause check: strip the single leading/standalone negation clause
        # and verify NO extra clause boundary or >=2 remaining content words exist.
        fq_clean = folded_query.strip(" .\"'")
        pure_neg_pat = re.compile(
            r"^(?:there\s*(?:'s|’s|is|are)\s+no\s+[^,;–—.]+?(?:\s+in\s+(?:the|this)\s+(?:video|scene|clip|frame|sight|view))?|"
            r"no\s+[^,;–—.]+?\s+(?:is|are)\s+(?:in\s+(?:sight|view)|present|shown|visible|included|featured)(?:\s+in\s+(?:the|this)\s+(?:video|scene|clip))?|"
            r"no\s+[^,;–—.]+?\s+(?:appears?|takes?\s+place)(?:\s+in\s+(?:the|this)\s+(?:video|scene|clip))?|"
            r"[^,;–—.]+?\s+(?:(?:is|are)\s+(?:not\s+(?:present|shown|visible|included|featured|detected)|"
            r"noticeably\s+absent|absent|nowhere\s+to\s+be\s+seen)|"
            r"(?:does|do|doesn['’]t|don['’]t)\s+(?:not\s+)?(?:make\s+an\s+appearance|feature|appear))(?:\s+(?:in|from)\s+(?:the|this)\s+(?:video|scene|clip))?|"
            r"this\s+(?:video|scene|clip|content)\s+(?:is\s+)?\w+-free)\b",
            re.I,
        )
        m_pure = pure_neg_pat.match(fq_clean)
        has_second_clause = bool(
            re.search(r"[,;–—]|\.\s+|\b(?:instead|only|but|while|whereas|accompanied|where|as|when|just|with|showing|featuring|depicting)\b", fq_clean, re.I)
        )
        leftover_words = []
        if m_pure:
            leftover = fq_clean[m_pure.end():].strip(" ,.;–—")
            leftover_words = [w for w in re.findall(r"[a-zA-Z]+", leftover.lower()) if w not in STOPWORDS]
        is_pure_neg_single = bool(m_pure and not has_second_clause and len(leftover_words) <= 1)

        A = str(data.get("A", "")).strip(" ,.;\"'")
        # Strip leaked negative phrases, dash tails & dangling conjunctions from A
        A = re.sub(
            r",?\s*\b(?:all\s+presented\s+)?(?:with\s+no|without\s+(?:any\s+)?|"
            r"far\s+(?:removed\s+)?from|devoid\s+of|free\s+of|not\s+a\b|"
            r"features?\s+no|shows?\s+no|omitting\s+(?:the\s+presence\s+of\s+)?)\b.*$",
            "",
            A,
            flags=re.I,
        ).strip(" ,.;")
        A = re.sub(
            r"\s*[–—-]\s*[^–—]+?\s+\b(?:is|are)\s+(?:noticeably\s+)?(?:absent|missing|not\s+present|nowhere\s+to\s+be\s+seen)\b.*$",
            "",
            A,
            flags=re.I,
        ).strip(" ,.;")
        A = re.sub(r"\b\w+-free\b", "", A, flags=re.I)
        A = re.sub(r",?\s*\b(?:but|whereas|while|and)\b$", "", A, flags=re.I)
        A = re.sub(r"\s+", " ", A).strip(" ,.;")

        if is_pure_neg_single:
            if A:
                A = ""
                repaired = True
        elif not A and heur["A"] and has_neg_cue:
            A = heur["A"]
            repaired = True
        elif not A and not has_neg_cue:
            A = folded_query.strip(" .\"'")
            repaired = True

        # If sentence has NO negation cues at all, clear any hallucinated constraints
        if not has_neg_cue:
            if data.get("constraints"):
                repaired = True
            return {"A": A or folded_query.strip(" .\"'"), "constraints": []}, repaired

        raw_constraints = data.get("constraints", [])
        if not isinstance(raw_constraints, list):
            raw_constraints = []
            repaired = True

        cleaned_constraints: List[Dict[str, Any]] = []
        filler_tail = re.compile(r"\b(?:appears?|takes?\s+place|is\s+present|are\s+present|is\s+visible|scenes?)\b$", re.I)
        a_stems = {
            re.sub(r"(?:ing|ed|s)$", "", w) if len(w) > 4 else w
            for w in re.findall(r"[a-zA-Z]+", A.lower())
            if w not in STOPWORDS
        }
        seen_b_stems = set()
        for item in raw_constraints[:8]:
            if not isinstance(item, dict):
                continue
            b_k = filler_tail.sub("", str(item.get("B_k", "")).strip()).strip(" ,.;")
            if not b_k:
                continue
            if A and b_k.lower() == A.lower():
                repaired = True
                continue
            b_stem = re.sub(r"(?:ing|ed|s)$", "", b_k.lower()) if len(b_k) > 4 else b_k.lower()
            if b_stem in seen_b_stems:
                repaired = True
                continue
            seen_b_stems.add(b_stem)

            raw_e_lex = item.get("E_lex", [b_k])
            if not isinstance(raw_e_lex, list) or not raw_e_lex:
                raw_e_lex = [b_k]
            e_lex_clean: List[str] = [b_k]
            seen_e = {b_k.lower()}
            for x in raw_e_lex:
                xs = str(x).strip()
                if not xs or xs.lower() in seen_e:
                    continue
                x_stems = {
                    re.sub(r"(?:ing|ed|s)$", "", w) if len(w) > 4 else w
                    for w in re.findall(r"[a-zA-Z]+", xs.lower())
                    if w not in STOPWORDS
                }
                # Prune drifted secondary synonyms colliding with affirmative tokens in A
                if x_stems & a_stems:
                    repaired = True
                    continue
                seen_e.add(xs.lower())
                e_lex_clean.append(xs)
            max_lex = 4 if b_k.lower() in MORPHOLOGICAL_LEX_EXPANSION else 2
            e_lex = e_lex_clean[:max_lex]
            cleaned_constraints.append({
                "B_k": b_k,
                "H_k": item.get("H_k", []) if isinstance(item.get("H_k", []), list) else [],
                "C_keep": item.get("C_keep", []) if isinstance(item.get("C_keep", []), list) else [],
                "E_lex": e_lex,
                "rel_k": item.get("rel_k", "global"),
                "scope_k": item.get("scope_k", "static_frame"),
            })

        if not cleaned_constraints and heur["constraints"]:
            cleaned_constraints = heur["constraints"]
            repaired = True

        return {"A": A, "constraints": cleaned_constraints}, repaired

    def parse(self, raw_query: str) -> ParsedQuery:
        """Decompose raw query into structured ParsedQuery with caching & taxonomic guard."""
        if raw_query in self._cache:
            return self._cache[raw_query]

        folded = fold_double_negations(raw_query)
        self._load_llm()

        if self._llm is not None:
            resp = self._llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    *self.FEW_SHOT_MESSAGES,
                    {"role": "user", "content": folded},
                ],
                response_format={"type": "json_object"},
                temperature=0.0,
                max_tokens=384,
            )
            data = json.loads(resp["choices"][0]["message"]["content"])
        elif self._hf_model is not None and self._hf_tokenizer is not None:
            import torch
            messages = [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                *self.FEW_SHOT_MESSAGES,
                {"role": "user", "content": folded},
            ]
            prompt_text = self._hf_tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._hf_tokenizer([prompt_text], return_tensors="pt").to(self._hf_model.device)
            with torch.inference_mode():
                gen_ids = self._hf_model.generate(
                    **inputs, max_new_tokens=256, do_sample=False
                )
            out_text = self._hf_tokenizer.decode(
                gen_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
            ).strip()
            m_json = re.search(r"\{.*\}", out_text, flags=re.S)
            try:
                data = json.loads(m_json.group(0)) if m_json else self._heuristic_parse(folded)
            except Exception:
                data = self._heuristic_parse(folded)
        else:
            data = self._heuristic_parse(folded)

        data, _ = self.post_validate_and_repair(folded, data)

        A = str(data.get("A", "")).strip()
        parsed_constraints: List[NegationConstraint] = []
        conflict = False
        conflict_reason: Optional[str] = None

        for item in data.get("constraints", []):
            b_k = str(item.get("B_k", "")).strip()
            if not b_k:
                continue
            is_conf, reason = check_taxonomic_conflict(A, b_k, folded)
            if is_conf:
                conflict = True
                conflict_reason = reason
            parsed_constraints.append(
                NegationConstraint(
                    B_k=b_k,
                    H_k=list(item.get("H_k", [])),
                    C_keep=list(item.get("C_keep", [])),
                    E_lex=list(item.get("E_lex", [b_k])),
                    rel_k=item.get("rel_k", "global"),
                    scope_k=item.get("scope_k", "static_frame"),
                )
            )

        out = ParsedQuery(
            raw_query=raw_query,
            A=A,
            constraints=parsed_constraints,
            is_taxonomic_conflict=conflict,
            conflict_reason=conflict_reason,
        )
        self._cache[raw_query] = out
        return out
