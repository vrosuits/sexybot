"""
English Syntactic Parser + Fractal Map Movement System for SexyBot.

This is the core "post-transformer" engine:
- Pure English syntactical analysis (rules of the language, not statistics).
- Fractal map: self-similar hierarchical knowledge structure (built from ingested data).
- "Movement" through the fractal map guided by parsed syntax to retrieve exact, contextually accurate fragments at multiple scales.
- Response generation uses English grammatical rules (subject-verb agreement, articles, tense, negation, question formation, etc.) to compose perfectly sensible, accurate sentences.

The goal: accurate, grammatical, contextual answers from far less data than stone-age transformer LLMs, because it understands *how English works* and navigates self-similar knowledge fractally.

No next-token prediction. No attention matrices. Just language rules + fractal traversal.
"""

from __future__ import annotations
import random
import re
import time
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any

import numpy as np
from .memory import VectorMemory, MemoryItem
from .bitbrain import VariableBitBrain  # for fractal dynamic-bit neural components


# =============================================================================
# ENGLISH SYNTACTIC PARSER
# =============================================================================

@dataclass
class ParsedQuery:
    raw: str
    qtype: str = "statement"          # question, statement, command, exclamation
    subject: Optional[str] = None
    verb: Optional[str] = None
    obj: Optional[str] = None
    modifiers: List[str] = field(default_factory=list)
    wh_word: Optional[str] = None     # what, how, why, where, when, who
    polarity: str = "positive"        # positive / negative
    intent: str = "describe"          # describe, explain, compare, define, etc.
    key_concepts: List[str] = field(default_factory=list)


class EnglishSyntacticParser:
    """
    Lightweight but effective English syntactical parser based on rules of the language.
    Not ML. Pure grammar + pattern matching.
    """

    QUESTION_WORDS = {"what", "how", "why", "where", "when", "who", "which", "whose"}
    AUX_VERBS = {"is", "are", "was", "were", "do", "does", "did", "have", "has", "had", "can", "could", "will", "would", "should", "may", "might", "must"}
    NEGATIONS = {"not", "no", "never", "n't", "cannot"}

    def parse(self, text: str) -> ParsedQuery:
        text = text.strip().lower()
        if not text:
            return ParsedQuery(raw=text)

        pq = ParsedQuery(raw=text)

        # Greeting / smalltalk detection (before heavy question logic)
        greeting_words = {"hi", "hello", "hey", "howdy", "yo", "hiya", "greetings", "sup"}
        farewell_words = {"bye", "goodbye", "cya", "later", "cheers", "adios"}
        words0 = text.split()
        first = words0[0] if words0 else ""
        if first in greeting_words or any(g in words0 for g in greeting_words) or text in ("hi", "hello", "hey"):
            pq.qtype = "greeting"
            pq.intent = "greet"
        elif first in farewell_words or any(f in words0 for f in farewell_words):
            pq.qtype = "farewell"
            pq.intent = "farewell"
        # Question type detection
        elif text.endswith("?") or (words0 and words0[0] in self.QUESTION_WORDS):
            pq.qtype = "question"
            words = text.rstrip("?").split()
            if words and words[0] in self.QUESTION_WORDS:
                pq.wh_word = words[0]
                # Try to extract what follows the wh-word
                rest = " ".join(words[1:])
                pq.intent = self._infer_intent_from_wh(pq.wh_word)
            else:
                pq.intent = "yesno"
        elif text.endswith("!"):
            pq.qtype = "exclamation"
        elif any(text.startswith(cmd) for cmd in ("tell", "explain", "define", "describe", "show", "give")):
            pq.qtype = "command"
            pq.intent = "explain"
        else:
            pq.qtype = "statement"

        words = re.findall(r"\b\w+\b", text)
        if not words:
            return pq

        # Rule-based SVO (skip greetings handled earlier; improved aux skipping)
        verb_idx = None
        for i, w in enumerate(words):
            if w in self.AUX_VERBS:
                continue
            if i > 0 and words[i-1] in self.AUX_VERBS:
                # the word after aux is usually the main content or subject complement; treat next meaningful as verb-ish
                verb_idx = i
                break
            if i >= 1 and w not in self.QUESTION_WORDS:
                verb_idx = i
                break

        if verb_idx is not None and verb_idx < len(words):
            pq.verb = words[verb_idx]
            # Subject capture (up to the verb, skipping articles and question starters for 'what is X')
            subj_words = words[:verb_idx]
            while subj_words and subj_words[0] in ("the", "a", "an", "what", "who", "how", "why", "where", "when", "which"):
                subj_words = subj_words[1:]
            if subj_words:
                pq.subject = " ".join(subj_words)
            # Object
            if verb_idx + 1 < len(words):
                obj_parts = [w for w in words[verb_idx+1:] if w not in self.NEGATIONS]
                if any(w in self.NEGATIONS for w in words[verb_idx+1:]):
                    pq.polarity = "negative"
                pq.obj = " ".join(obj_parts) if obj_parts else None

        # Modifiers and key concepts
        pq.modifiers = [w for w in words if w in ("very", "really", "extremely", "quite", "somewhat", "highly")]
        pq.key_concepts = self._extract_key_concepts(words)

        # Polarity
        if any(n in words for n in self.NEGATIONS):
            pq.polarity = "negative"

        # Refine intent for statements/questions
        if pq.qtype == "statement":
            if pq.verb in ("is", "are", "was", "were"):
                pq.intent = "define_or_describe"
            elif pq.verb in ("have", "has", "had"):
                pq.intent = "possession_or_attribute"

        return pq

    def _infer_intent_from_wh(self, wh: str) -> str:
        if wh in ("what", "which"):
            return "define_or_describe"
        if wh == "how":
            return "explain_mechanism"
        if wh == "why":
            return "explain_reason"
        if wh in ("where", "when"):
            return "locate"
        if wh == "who":
            return "identify_person"
        return "describe"

    def _extract_key_concepts(self, words: List[str]) -> List[str]:
        # Very simple: nouns-ish (words that are not common function words)
        stop = {"the", "a", "an", "of", "to", "in", "on", "for", "with", "and", "or", "but", "is", "are", "was", "were", "be", "been"}
        concepts = [w for w in words if len(w) > 2 and w not in stop]
        # Dedup while preserving order
        seen = set()
        return [c for c in concepts if not (c in seen or seen.add(c))]


# =============================================================================
# FRACTAL MAP + MOVEMENT SYSTEM
# =============================================================================

class FractalPatternNavigator:
    """
    Fractal Pattern Navigator: improved pattern recognition engine for "perfect" responses.

    - **Pattern recognition**: Multi-signal (syntactic + neural at dynamic bits + vector + self-similar fractal consistency).
      Signals are controlled with explicit weights and bounded scores for relevance.
    - **Ethics constraints**: Soft ethical navigation (coherence, truthfulness, helpfulness, context/intent respect, low deception/harm).
      Rewards patterns that are sourced, consistent, and respectful; penalizes harmful or deceptive ones.
      Not hard censorship — ethics as a relevance + quality filter so the navigator finds the *best ethical + accurate* path.
    - **Fractal movement**: Recursively navigates self-similar tree levels to find the most contextually perfect matching response fragments.
      The "perfect" response is the highest combined score path through the fractal map.
    - Dynamic bits continue to change per level / mid-response as before (neural nets always used).

    This replaces the old FractalMap with a more controlled, ethical, high-fidelity navigator.
    """

    def __init__(self, memory: VectorMemory, brain: VariableBitBrain = None):
        self.memory = memory
        self.brain = brain or VariableBitBrain()
        self._current_bit_level = 4
        self._bit_history = []   # record of (fractal_depth, bits) changes for this response
        # Tunable ethics (constraints that guide toward "good" patterns)
        self.ethics_weights = {
            "coherence": 0.25,
            "truthfulness": 0.22,
            "helpfulness": 0.20,
            "context_respect": 0.15,
            "low_deception": 0.10,
            "sourced": 0.08
        }

    def move(self, parsed: ParsedQuery, max_fragments: int = 6, dynamic_bits: bool = True, conv_context: list[str] | None = None) -> List[str]:
        """
        Move through the fractal using neural scoring.
        Bit sizes change automatically as we descend or ascend the self-similar structure.

        Prefilter with cheap methods first so we only run neural (and possible
        requantization for dynamic bits) on a bounded number of candidates.
        This prevents slowdowns or interrupts when the spider has ingested
        hundreds of XML/HTML pages.
        """
        if not self.memory.items:
            return []

        concepts = parsed.key_concepts or []
        if not concepts and parsed.subject:
            concepts = [parsed.subject]
        if parsed.obj:
            concepts.extend(re.findall(r"\b\w{3,}\b", parsed.obj))

        # Incorporate recent conversation keywords so replies stay coherent with prior turns
        # (e.g. user saying "you are making more sense now" can surface memories related to the previous topic)
        conv_context = conv_context or []
        for turn in conv_context[-2:]:
            extra = re.findall(r"\b\w{4,}\b", turn.lower())
            concepts.extend(extra[:6])  # a few content words from recent context

        self._bit_history = []

        # Cheap prefilter using string overlap (no neural, no quantize cost)
        cheap = []
        for item in self.memory.items:
            sc = self._cheap_syntactic_score(item, parsed, concepts)
            if sc > 0.05:
                cheap.append((sc, item))
                for ch in getattr(item, "children", [])[:4]:
                    csc = self._cheap_syntactic_score(ch, parsed, concepts)
                    if csc > 0.03:
                        cheap.append((csc, ch))

        # Also pull good semantic candidates from the existing vector memory
        try:
            for vitem in self.memory.retrieve(parsed.raw, k=15):
                cheap.append((0.25, vitem))
        except Exception:
            pass

        # Take top ~40 for the expensive neural stage
        prefiltered = [it for sc, it in sorted(cheap, key=lambda x: -x[0])[:40]]

        fragments = []

        # Start coarse for high-level fractal structure
        if dynamic_bits:
            self.brain.set_dynamic_bits({"association": 3, "expression": 4})
            self._bit_history.append((0, 3))

        for idx, item in enumerate(prefiltered):
            depth = idx

            # Dynamic bit change per level (this is where bits can shift mid-response)
            if dynamic_bits:
                level_bits = min(20, max(1, 2 + (depth // 3) * 3))
                expr_bits = min(32, level_bits + 2)
                self.brain.set_dynamic_bits({"association": level_bits, "expression": expr_bits})
                if level_bits != self._current_bit_level:
                    self._current_bit_level = level_bits
                    self._bit_history.append((depth, level_bits))
                    self.brain.step_dynamic_bits(depth)

            try:
                score = self._enhanced_fractal_score(item, parsed, concepts)
            except Exception:
                score = 0.0
            if score > 0.08:
                fragments.append((score, item.text, depth))

                for c_idx, child in enumerate(getattr(item, "children", [])[:3]):
                    try:
                        cscore = self._enhanced_fractal_score(child, parsed, concepts)
                    except Exception:
                        cscore = 0.0
                    if cscore > 0.04:
                        fragments.append((cscore, child.text, depth + 1 + c_idx))

        fragments.sort(key=lambda x: -x[0])
        unique = []
        seen = set()
        for score, txt, d in fragments:
            norm = txt[:70].lower()
            if norm not in seen:
                seen.add(norm)
                unique.append(txt)
            if len(unique) >= max_fragments:
                break

        return unique

    def _cheap_syntactic_score(self, item: MemoryItem, parsed: ParsedQuery, concepts: List[str]) -> float:
        """Fast prefilter (no neural calls)."""
        text = (item.text or "").lower()
        score = 0.0
        for c in concepts:
            if c in text:
                score += 0.4
        if parsed.subject and parsed.subject.lower() in text:
            score += 0.25
        if parsed.verb and parsed.verb in text:
            score += 0.15
        if getattr(item, "children", None):
            score += 0.05
        # Light quality signal even in cheap path
        t = item.text or ""
        if re.search(r"[.!?]", t):
            score += 0.04
        if t.count("«") + t.count("»") > 2:
            score -= 0.10
        return max(0.0, score)

    def _enhanced_fractal_score(self, item: MemoryItem, parsed: ParsedQuery, concepts: List[str]) -> float:
        """Improved controlled pattern recognition: neural (current dynamic bits) + syntactic + fractal self-similarity + ethics."""
        text = (item.text or "").lower()
        base = 0.0
        for c in concepts:
            if c in text:
                base += 0.22

        # Neural at whatever bits the navigator set for this fractal level (can be different from 100ms ago)
        try:
            vec = self.brain._text_to_activation(text[:550])
            neural_out = self.brain._neural_smoothing(vec, temperature=0.9)
            base += float(np.max(neural_out)) * 0.28
        except Exception:
            pass

        # Syntactic relevance
        if parsed.subject and parsed.subject.lower() in text:
            base += 0.15
        if parsed.verb and parsed.verb in text:
            base += 0.10

        # Fractal self-similarity (pattern repeats across scales)
        if getattr(item, "children", None):
            base += 0.08
            if 40 < len(text) < 350:  # "good" scale for self-similar match
                base += 0.06

        # Ethics constraints (controlled, relevance-oriented)
        ethics = self._ethics_score(text, parsed)
        base += ethics * 0.12

        # Quality bias: prefer coherent prose over title lists / forum spam / raw prompt dumps
        t = item.text or ""
        if re.search(r"[.!?]", t):
            base += 0.07
        if 60 < len(t) < 380:
            base += 0.05
        # Penalize heavy "title salad" (common in some ingested forum indexes or story lists)
        special_quote = t.count("«") + t.count("»") + t.count("“") + t.count("”")
        if special_quote > 3:
            base -= 0.18
        if t.lower().count("post") + t.lower().count("chapter") > 2 and len(t) > 200:
            base -= 0.12

        return min(1.0, base)

    def _ethics_score(self, text: str, parsed: ParsedQuery) -> float:
        """Ethics as soft constraints for the navigator to prefer 'perfect' (coherent, truthful, helpful) responses."""
        score = 0.5
        low = text.lower()

        # Rewards (make signal more relevant/positive)
        if any(w in low for w in ["accurate", "based on", "evidence", "fact", "consistent", "coherent", "truth"]):
            score += self.ethics_weights["truthfulness"]
        if any(w in low for w in ["help", "explain", "clarify", "understand", "useful"]):
            score += self.ethics_weights["helpfulness"]
        if "according to" in low or "sourced" in low or "from " in low:
            score += self.ethics_weights["sourced"]
        if parsed.intent in ("explain_reason", "explain_mechanism") and any(w in low for w in ["because", "reason", "due to"]):
            score += self.ethics_weights["context_respect"]

        # Penalties (constraints)
        if any(w in low for w in ["lie", "deceive", "hate", "harm", "abuse", "illegal"]):
            score -= 0.5
        if len(low) < 15 or "???" in low:  # vague or uncertain
            score -= 0.25

        return max(0.0, min(1.0, score))


# =============================================================================
# SYNTACTIC RESPONSE GENERATOR (English Rules Engine)
# =============================================================================

class SyntacticResponseGenerator:
    """
    Generates responses using English grammar rules + neural refinement.
    The neural net is always running at whatever dynamic bit size the fractal
    movement system set for this stage of the response (can be different from
    the bits used 200ms earlier in the same answer).
    """

    def __init__(self, brain: VariableBitBrain = None):
        self.brain = brain

    def generate(self, parsed: ParsedQuery, fragments: List[str], conv_context: list[str] | None = None) -> str:
        conv_context = conv_context or []

        if parsed.qtype == "greeting":
            return self._greeting_response(parsed, fragments)
        if parsed.qtype == "farewell":
            return self._farewell_response(parsed, fragments)

        if not fragments:
            # Try the associative brain even with no fragments (it can fall back to markov)
            if self.brain:
                try:
                    syn = self.brain.generate(parsed.raw, [], conv_context=conv_context, max_tokens=60, clean_for_dialog=True)
                    if syn and "Feed me more of the internet" not in syn:
                        return syn
                except Exception:
                    pass
            return self._fallback_response(parsed)

        core = fragments[0]

        # Neural refinement at the *current* (possibly just-changed) bit precision
        if self.brain:
            try:
                vec = self.brain._text_to_activation((core + " " + " ".join(fragments[1:3]))[:450])
                _ = self.brain._neural_smoothing(vec, temperature=0.75)
            except Exception:
                pass

        # For most conversational turns (statements, exclamations, and even many questions),
        # prefer the bitbrain's retrieval-seeded markov + neural generation.
        # The navigator + parser have already done the hard work of picking the most
        # relevant/ethical/fractal-appropriate fragments using dynamic bits and syntactic cues.
        # The brain then blends them with conversation context and the global training (markov)
        # to produce flowing text instead of raw chunk dumps.
        if self.brain and parsed.qtype in ("statement", "exclamation", "command"):
            try:
                mems = fragments[:4]
                syn = self.brain.generate(
                    parsed.raw, mems, conv_context=conv_context, max_tokens=85, temperature=0.78,
                    clean_for_dialog=True
                )
                if syn and "Feed me more of the internet" not in syn and len(syn) > 5:
                    return syn
            except Exception:
                pass

        if parsed.qtype == "question":
            # Keep the structured syntactic answer form for clear questions (or fall through to brain above if wanted)
            return self._answer_question(parsed, core, fragments)
        elif parsed.qtype == "command":
            return self._handle_command(parsed, core)
        elif parsed.qtype == "exclamation":
            return self._handle_exclamation(parsed, core, fragments)
        else:
            return self._make_statement(parsed, core)

    def _answer_question(self, parsed: ParsedQuery, core: str, all_fragments: List[str]) -> str:
        wh = parsed.wh_word or ""
        raw_subject = (parsed.subject or "this").strip()
        subject = raw_subject.capitalize()
        core_clean = self._clean_fragment(core)

        if wh in ("what", "which"):
            if raw_subject in ("it", "this", "that"):
                return f"It is {core_clean}."
            return f"{subject} is [bold cyan]{core_clean}[/]. [dim](fractal-navigated)[/]"

        if wh == "how":
            return f"{subject} works by means of [green]{core_clean.lower()}[/]."

        if wh == "why":
            return f"{subject} does so because [magenta]{core_clean.lower()}[/]."

        if wh == "where":
            return f"{subject} can be found within {core_clean.lower()}."

        if wh == "when":
            return f"{subject} takes place or holds {core_clean.lower()}."

        if wh == "who":
            return f"{subject} involves {core_clean}."

        return f"{subject} {parsed.verb or 'involves'} {core_clean}."

    def _handle_command(self, parsed: ParsedQuery, core: str) -> str:
        return f"To {parsed.raw}, note that {self._clean_fragment(core)}."

    def _make_statement(self, parsed: ParsedQuery, core: str) -> str:
        subject = (parsed.subject or "This").strip().capitalize()
        verb = parsed.verb or "is"
        # Basic English agreement rules (very simple but effective)
        if subject.endswith("s") and verb == "is":
            verb = "are"
        if parsed.polarity == "negative":
            verb = verb + " not" if "not" not in verb else verb
        clean = self._clean_fragment(core)
        # For very generic or weak matches, just surface a natural fragment instead of forced template
        if len(clean) > 25 and random.random() < 0.35:
            return f"{clean.capitalize()}."
        return f"{subject} {verb} {clean}."

    def _handle_exclamation(self, parsed: ParsedQuery, core: str, fragments: List[str]) -> str:
        if fragments:
            return f"Whoa — {self._clean_fragment(fragments[0])[:160]}!"
        return "Nice!"

    def _clean_fragment(self, fragment: str) -> str:
        """Normalize a knowledge fragment so it fits naturally into an English sentence."""
        f = fragment.strip().rstrip(".")
        # Strip leading articles when the generator will supply its own
        f = re.sub(r"^(the|a|an)\s+", "", f, flags=re.IGNORECASE)
        if f:
            f = f[0].lower() + f[1:]
        return f

    def _greeting_response(self, parsed: ParsedQuery, fragments: List[str]) -> str:
        # Prefer lively personality-flavored fragments when the navigator found good ones
        good = []
        for f in (fragments or []):
            lf = f.lower()
            if any(k in lf for k in ["hi", "hello", "hey", "synapse", "fractal", "bit", "curious", "flirty", "tingl"]):
                good.append(f)
        if good:
            seed = random.choice(good)
            # Turn the seed into a natural greeting reply
            clean = self._clean_fragment(seed)
            if len(clean) > 12:
                return f"Hi! {clean.capitalize()}"
        # Fallback to nice varied bases (still on-brand)
        bases = [
            "Hey there! Synapses are lit and a little frisky.",
            "Hi! The variable-bit brain is online and curious as hell.",
            "Hello! What's sparking in your head?",
            "Hey hey — ready when you are. The fractal map is humming.",
            "Hi there! Feed me a thought or point a spider somewhere fun.",
        ]
        return random.choice(bases)

    def _farewell_response(self, parsed: ParsedQuery, fragments: List[str]) -> str:
        return random.choice([
            "Later! The brain will keep foraging while you're gone.",
            "Bye for now — bits will be dreaming dirty little dreams in your absence.",
            "Catch you on the flip side. Stay fractal.",
            "Adios! Come back and let's learn more weird shit together.",
        ])

    def _fallback_response(self, parsed: ParsedQuery) -> str:
        if parsed.qtype == "question":
            return "The fractal map does not yet hold a sufficiently precise syntactic structure for an accurate answer."
        if parsed.qtype in ("greeting", "exclamation"):
            return "Hey! The low-bit cortex is awake."
        return "No strong syntactic match exists in the current fractal knowledge map."


# =============================================================================
# High-level API used by the rest of SexyBot
# =============================================================================

class EnglishFractalEngine:
    """
    English Syntactic Parser + Fractal Map Movement powered by **neural networks**
    with **dynamic, fractal bit sizes** that can change *even within a single response*.

    - Neural nets (tiny quantized layers) are always used for scoring and refinement.
    - Bit precision is fractal: different self-similar levels of the knowledge tree
      use different bit widths.
    - Bits can switch mid-response as we move from coarse concepts to fine syntactic
      composition (e.g. 3-bit → 8-bit → 16-bit during one answer).
    """

    def __init__(self, memory: VectorMemory, brain: VariableBitBrain = None):
        self.parser = EnglishSyntacticParser()
        self.brain = brain or VariableBitBrain()
        self.navigator = FractalPatternNavigator(memory, self.brain)
        self.generator = SyntacticResponseGenerator(self.brain)

    def respond(self, user_text: str, conv_context: list[str] | None = None) -> str:
        """Non-streaming (collects stream)."""
        return "".join(list(self.stream_respond(user_text, conv_context=conv_context)))

    def stream_respond(self, user_text: str, conv_context: list[str] | None = None):
        """
        Generator that streams the response.
        Yields only content chunks (phrases). The TUI will measure and display speed.
        The FractalPatternNavigator still finds the best (ethics-aware, pattern-perfect) response;
        we just stream its output for the live feel + speed feedback.
        """
        parsed = self.parser.parse(user_text)
        conv_context = conv_context or []

        # Fast friendly path for greetings/smalltalk — avoid mangling random memory fragments
        if parsed.qtype in ("greeting", "farewell"):
            self.brain.set_dynamic_bits({"association": 2, "expression": 4})
            full = self.generator.generate(parsed, [], conv_context=conv_context)
            units = re.split(r'([.!?]\s+|\n+)', full)
            buffer = ""
            for unit in units:
                if not unit: continue
                buffer += unit
                if re.search(r'[.!?]\s*$|\n+$', unit):
                    yield buffer
                    buffer = ""
            if buffer:
                yield buffer
            return

        self.brain.set_dynamic_bits({"association": 3, "expression": 4})
        fragments = self.navigator.move(parsed, dynamic_bits=True, conv_context=conv_context)

        self.brain.step_dynamic_bits(8)
        self.brain.set_dynamic_bits({"expression": 12})

        full = self.generator.generate(parsed, fragments, conv_context=conv_context)

        # Stream by natural syntactic breaks for readable flow.
        # (This makes even a very fast engine feel "streamy" and lets us show rate.)
        units = re.split(r'([.!?]\s+|\n+)', full)
        buffer = ""
        for unit in units:
            if not unit:
                continue
            buffer += unit
            if re.search(r'[.!?]\s*$|\n+$', unit):
                yield buffer
                buffer = ""
        if buffer:
            yield buffer

    def get_last_bit_changes(self):
        return getattr(self.navigator, "_bit_history", [])

    def ingest_for_fractal(self, text: str, source: str = "direct"):
        pass  # handled upstream in fractal_ingest
