"""
VariableBitBrain — the "1-bit where it makes sense" brain for SexyBot.

Regions (with independent bit widths):
- perception: turning text into "activations"
- association: mixing memory + query
- expression: producing tokens / text
- memory_plasticity: how strongly new data changes things

Implements:
- Quantized "synapses" using the quant module
- A tiny neural smoother (small quantized matrix) + higher-order Markov counts
- Online training / plasticity when ingesting
- Retrieval-aware generation that feels surprisingly coherent for the size
"""

from __future__ import annotations
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np

from .quant import quantize, make_synapses, BitSpec, QuantConfig, choose_bits_for_tensor


@dataclass
class PrecisionMap:
    """Holds current bit allocation for each brain region.
    Now supports the full 1-bit ... 32-bit (and fp16/fp32) spectrum.
    Regions can use completely different precisions — the brain uses "whatever bits it needs".
    """
    perception: BitSpec = 4
    association: BitSpec = 2
    expression: BitSpec = 3
    memory_plasticity: BitSpec = 8

    # Optional "focus" — temporarily bump precision for important thoughts
    focus_boost: int = 0

    def as_dict(self) -> Dict[str, int]:
        out = {}
        for k, v in self.__dict__.items():
            if k == "focus_boost":
                continue
            try:
                out[k] = int(v) if isinstance(v, (int, float)) else _effective_int(v)
            except Exception:
                out[k] = 8
        return out

    def set(self, region: str, bits: BitSpec):
        if hasattr(self, region) and region != "focus_boost":
            if _is_valid_bitspec(bits):
                setattr(self, region, bits)  # type: ignore

    def adapt(self, region: str, suggested: BitSpec):
        """Allow the brain to self-tune a region toward whatever precision the data 'needs'."""
        if hasattr(self, region):
            cur = getattr(self, region)
            try:
                cur_i = int(cur) if isinstance(cur, (int, float)) else 4
                sug_i = int(suggested) if isinstance(suggested, (int, float)) else 4
                # gentle move toward suggestion (brains don't flip precision instantly)
                new_bits = max(1, min(32, (cur_i * 2 + sug_i) // 3))
                setattr(self, region, new_bits)
            except Exception:
                pass


def _effective_int(spec: BitSpec) -> int:
    if isinstance(spec, int):
        return max(1, min(32, spec))
    if spec in ("fp32", 32):
        return 32
    if spec in ("fp16", "bf16", 16):
        return 16
    if spec in ("ternary", 1):
        return 1
    return 8


def _is_valid_bitspec(b: BitSpec) -> bool:
    if isinstance(b, int):
        return 1 <= b <= 32
    return b in ("fp16", "fp32", "bf16", "auto", "ternary")


class VariableBitBrain:
    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.precision = PrecisionMap()

        # Tiny "neural" parameters (these get quantized per region on demand)
        self._w_assoc: np.ndarray = self.rng.standard_normal((64, 64)).astype(np.float32) * 0.1
        self._w_expr: np.ndarray = self.rng.standard_normal((64, 128)).astype(np.float32) * 0.05

        # Markov brain — with heaps of data this becomes extremely rich
        self.markov1: Counter = Counter()
        self.markov2: defaultdict = defaultdict(Counter)
        self.markov3: defaultdict = defaultdict(Counter)

        self.vocab: List[str] = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,;:!?-'\"()\n")
        self.char_to_idx = {c: i for i, c in enumerate(self.vocab)}
        self.vocab_size = len(self.vocab)

        # Stats
        self.total_tokens_trained = 0
        self.sources_learned = 0

        # Last quantized cache
        self._last_q = {}

        # "Hyper" context awareness (filled by caller)
        self.last_context_window: List[str] = []

    # ---------- Precision & Quantization ----------

    def set_precision(self, **kwargs):
        for region, bits in kwargs.items():
            self.precision.set(region, bits)

    def get_quantized(self, name: str, bits: BitSpec) -> Tuple[np.ndarray, dict]:
        key = (name, str(bits))
        if key in self._last_q:
            return self._last_q[key]
        if name == "assoc":
            q, meta = quantize(self._w_assoc, bits, stochastic=(isinstance(bits, int) and bits <= 2), adaptive=(bits == "auto"))
        else:
            q, meta = quantize(self._w_expr, bits, stochastic=(isinstance(bits, int) and bits <= 2), adaptive=(bits == "auto"))
        self._last_q[key] = (q, meta)
        return q, meta

    def adapt_precision(self, region: str, example_tensor: np.ndarray | None = None):
        """Self-tune: the brain decides what precision this region really needs right now."""
        if example_tensor is not None and len(example_tensor) > 0:
            sug = choose_bits_for_tensor(example_tensor, min_bits=1, max_bits=32)
        else:
            sug = 4 if region in ("association", "expression") else 8
        self.precision.adapt(region, sug)

    def set_dynamic_bits(self, bit_schedule: dict | list):
        """
        Support fractal dynamic bit sizes that can change even within a single response.
        bit_schedule can be:
          - dict of region -> bits (applied immediately)
          - or list of (step, region, bits) for scheduled changes during generation.
        This enables the neural parts to use different precisions at different fractal levels or syntactic stages.
        """
        if isinstance(bit_schedule, dict):
            for region, bits in bit_schedule.items():
                self.precision.set(region, bits)
            self._last_q.clear()
        elif isinstance(bit_schedule, list):
            # Store schedule for use during stepwise generation
            self._bit_schedule = bit_schedule  # list of (step, region, bits)
            self._current_step = 0
            self._last_q.clear()

    def step_dynamic_bits(self, step: int = None):
        """Advance to next bit precision in the schedule (for mid-response changes)."""
        if not hasattr(self, '_bit_schedule') or not self._bit_schedule:
            return
        if step is None:
            step = getattr(self, '_current_step', 0) + 1
        self._current_step = step
        for sched_step, region, bits in self._bit_schedule:
            if sched_step == step:
                self.precision.set(region, bits)
                self._last_q.clear()
                break

    def get_current_bits(self) -> dict:
        """Report the active bit sizes (useful for fractal introspection)."""
        return self.precision.as_dict()

    # ---------- Training / Plasticity (the "learning from websites") ----------

    def _tokenize(self, text: str) -> List[str]:
        # Simple: lowercase words + keep some punctuation as tokens
        text = text.lower()
        toks = re.findall(r"[a-z0-9']+|[.,;:!?\"()\n]", text)
        return toks or list(text[:200])

    def train_on_text(self, text: str, source: str = ""):
        """Update Markov counts + nudge the (possibly very high or very low bit) neural synapses.
        With heaps of data from the internet the Markov tables become extremely powerful.
        """
        toks = self._tokenize(text)
        if len(toks) < 3:
            return

        for i, t in enumerate(toks):
            self.markov1[t] += 1
            if i >= 1:
                self.markov2[toks[i-1]][t] += 1
            if i >= 2:
                self.markov3[(toks[i-2], toks[i-1])][t] += 1

        self.total_tokens_trained += len(toks)
        self.sources_learned += 1 if source else 0

        # Plasticity — the amount of change can itself be controlled by memory_plasticity bits (via caller)
        vec = self._text_to_activation(text[:1200])
        plasticity = 0.0004 + (self.precision.memory_plasticity if isinstance(self.precision.memory_plasticity, (int, float)) else 8) * 0.00003
        nudge = np.outer(vec[:64], vec[:64]) * plasticity
        self._w_assoc += nudge.astype(np.float32)

        char_dist = np.zeros(64, dtype=np.float32)
        for c in text[:400]:
            if c in self.char_to_idx:
                idx = self.char_to_idx[c] % 64
                char_dist[idx] += 1.0
        if char_dist.sum() > 0:
            char_dist /= (char_dist.sum() + 1e-6)
            expr_plast = 0.00015
            self._w_expr += (np.outer(char_dist, np.pad(char_dist, (0, max(0, 128 - 64)))[:128]) * expr_plast).astype(np.float32)[:64, :128]

        self._last_q.clear()

        # Occasionally let the brain reconsider what bit width it actually needs
        if self.total_tokens_trained % 1200 == 0:
            self.adapt_precision("association", self._w_assoc)
            self.adapt_precision("expression", self._w_expr)

    def _text_to_activation(self, text: str) -> np.ndarray:
        """Hashy projection into 64-d 'perception' space. Gets quantized later."""
        vec = np.zeros(64, dtype=np.float32)
        t = text.lower()
        for i in range(0, min(len(t), 1200), 3):
            h = hash(t[i:i+4]) % 64
            vec[h] += 1.0
        n = np.linalg.norm(vec) + 1e-8
        return vec / n

    # ---------- Generation ----------

    def _sample_markov(self, context: List[str], temperature: float = 0.9) -> str:
        """Higher order Markov with backoff. Feels very 'brain associative'."""
        if len(context) >= 2:
            key = tuple(context[-2:])
            if key in self.markov3 and self.markov3[key]:
                ctr = self.markov3[key]
                toks, weights = zip(*ctr.items())
                w = np.array(weights, dtype=float) ** (1.0 / max(0.1, temperature))
                return random.choices(toks, weights=w)[0]
        if context:
            key1 = context[-1]
            if key1 in self.markov2 and self.markov2[key1]:
                ctr = self.markov2[key1]
                toks, weights = zip(*ctr.items())
                w = np.array(weights, dtype=float) ** (1.0 / max(0.1, temperature))
                return random.choices(toks, weights=w)[0]
        # unigram
        if self.markov1:
            toks, weights = zip(*self.markov1.most_common(30))
            w = np.array(weights, dtype=float) ** (1.0 / max(0.1, temperature))
            return random.choices(toks, weights=w)[0]
        return random.choice(list("aeiou "))

    def _neural_smoothing(self, context_vec: np.ndarray, temperature: float) -> np.ndarray:
        """Run a couple of tiny quantized layers. Returns logits-ish over a small bucket."""
        bits_a = self.precision.association
        bits_e = self.precision.expression

        qa, _ = self.get_quantized("assoc", bits_a)
        qe, _ = self.get_quantized("expr", bits_e)

        # perception activation already low-dim
        h = context_vec[:64].astype(np.float32)
        # assoc (quantized matmul sim)
        h2 = np.tanh(h @ qa)   # 64 -> 64
        # expression
        out = h2 @ qe          # -> 128 bucket
        # temperature
        out = out / max(0.2, temperature)
        # softmax-ish over the bucket (we will map back to chars/words)
        ex = np.exp(out - out.max())
        return ex / (ex.sum() + 1e-8)

    def generate(self, prompt: str, memories: List[str], conv_context: List[str] | None = None,
                 max_tokens: int = 64, temperature: float = 0.82,
                 clean_for_dialog: bool = False) -> str:
        """
        Generation with rich context from the internet + live conversation (true context window).
        With heaps of training data the markov tables + memory fragments become very coherent.
        The low-bit (or high-bit when needed) neural head adds flavor and surprise.

        clean_for_dialog=True (used by the testing harness and synthesis path) produces
        less choppy output and much less raw memory-echo spam.
        """
        conv_context = conv_context or []
        self.last_context_window = conv_context[-6:]  # remember for introspection

        if not memories and len(self.markov1) < 30:
            return "Feed me more of the internet first (/forage or /learn). My synapses need data to speak sensibly."

        # Perception vector now also sees recent conversation for better "attention"
        full_for_activation = prompt + " " + " ".join(memories[:2]) + " " + " ".join(conv_context[-3:])
        context_vec = self._text_to_activation(full_for_activation)

        # === 1. Strong memory + context seeding (coherent primary seed + continuation from its end) ===
        primary_seed = ""
        recent: List[str] = []

        # Seed recent from conversation context first (for "continue the conversation", coherence)
        for turn in conv_context[-3:]:
            recent.extend(self._tokenize(turn)[-4:])

        if memories:
            # Navigator already ranked; first memory is the best fractal/ethics match
            top = memories[0] if memories else ""
            if clean_for_dialog and len(top) > 25:
                # Prefer a trailing coherent *sentence or clause* from the best memory so markov continues *that thought*
                t = top.strip()
                # Better sentence splitter: capture last full-ish clause
                sent_match = re.search(r'([A-Z][^.!?]*[.!?])\s*$', t)
                if sent_match:
                    cand = sent_match.group(1).strip()
                    if 18 < len(cand) < 160:
                        t = cand
                else:
                    # fallback rsplit on common terminators
                    for punct in [". ", "! ", "? ", "; "]:
                        if punct in t:
                            last = t.rsplit(punct, 1)[-1].strip()
                            if 18 < len(last) < 140:
                                t = last
                                break
                # Trim leading conjunctions (only) that make mid-sentence starts. Keep "the/it/this/that" as they are often essential.
                t = re.sub(r'^(and|but|or|so|then|also)\s+', '', t, flags=re.IGNORECASE).strip()
                if len(t) > 95:
                    # trailing window, try to start at a capital or after space
                    s = max(0, len(t) - 80)
                    chunk = t[s:].strip()
                    # prefer start after space or punct
                    m = re.search(r'(?:^|[\s.!?])([A-Za-z][A-Za-z0-9\'\-\s,]{20,})$', chunk)
                    if m:
                        chunk = m.group(1)
                    t = chunk.strip()
                primary_seed = t[:115].strip().rstrip(".,;:!? ")
            else:
                # Non-clean or short: take a flavorful word sequence (old associative style)
                ws = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9'-]{1,}", top) if len(w) > 1]
                if len(ws) >= 4:
                    st = max(0, len(ws) - 9)
                    primary_seed = " ".join(ws[st:])

        if not primary_seed and conv_context:
            # fallback to last user-ish turn words
            last = conv_context[-1]
            ws = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9'-]{1,}", last) if len(w) > 2]
            if ws:
                primary_seed = " ".join(ws[-6:])

        if not primary_seed:
            primary_seed = self._sample_markov([], temperature) + " " + self._sample_markov([], temperature)

        # Start markov recent from the *end* of the primary seed (true continuation feel)
        seed_toks = self._tokenize(primary_seed)
        recent = seed_toks[-6:] if len(seed_toks) >= 3 else seed_toks[:]
        # Blend in a little more conv context
        for turn in conv_context[-2:]:
            recent.extend(self._tokenize(turn)[-3:])

        # === 2. Markov continuation (now seeded properly from end of best fragment) ===
        continuation: List[str] = []
        max_c = min(32, max_tokens)
        for _ in range(max_c):
            tok = self._sample_markov(recent, temperature=max(0.5, temperature))
            continuation.append(tok)
            recent.append(tok)
            if tok in ".!?" and len(continuation) >= 5:
                break
            if len(continuation) > 18 and random.random() < 0.25:
                break  # let it breathe

        cont = " ".join(continuation)
        cont = re.sub(r"\s+([.,;:!?])", r"\1", cont).strip()

        # For clean dialog: primary_seed (coherent) + natural continuation. No random mid-joins.
        if clean_for_dialog:
            base = primary_seed.strip()
            text = (base + " " + cont).strip()
        else:
            # Keep a little of the old multi-fragment associative flavor for raw/exploratory mode
            extra = ""
            if len(memories) > 1:
                ws2 = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9'-]{1,}", memories[1]) if len(w) > 1]
                if len(ws2) >= 3:
                    extra = " ".join(ws2[-4:])
            base = (primary_seed + (" " + extra if extra else "")).strip()
            text = (base + " " + cont).strip()

        text = re.sub(r"\s+", " ", text)

        # === Coherence join for clean dialog: if the continuation doesn't flow naturally from primary, treat it as follow-on sentence ===
        if clean_for_dialog and primary_seed and cont:
            p = primary_seed.strip()
            c = cont.strip()
            # remove any leading punctuation/spaces that would create ". ."
            c = re.sub(r'^[\s.,;:!?]+', '', c).strip()
            if p and c:
                c = c[0].upper() + c[1:] if c and c[0].islower() else c
                if not p.endswith(('.', '!', '?', '"', "'")):
                    text = f"{p}. {c}"
                else:
                    text = f"{p} {c}"

        # === 3. Neural flair (tiny quantized expression head, at whatever dynamic bits are active) ===
        if random.random() < (0.22 if clean_for_dialog else 0.32):
            neural = self._neural_smoothing(context_vec, temperature)
            flair_idx = int(np.argmax(neural) % max(1, len(self.vocab)))
            flair = self.vocab[flair_idx]
            # Only nice alphanum or common punct as flair; avoid lone digits creating "flirty0."
            if flair.strip() and not flair.isspace() and (flair.isalpha() or flair in ".,;:!?-'\" " or (flair.isalnum() and not flair.isdigit())):
                text = text.rstrip(" .,!?;:") + (" " + flair if random.random() < 0.45 else flair)

        # === 4. Light memory echo only rarely in clean dialog (mostly let the synthesis speak) ===
        echo_prob = 0.06 if clean_for_dialog else 0.32
        if memories and random.random() < echo_prob:
            # pick a short evocative tail, not whole dump
            echo = random.choice(memories)[:75].strip().rstrip(".,;:!?")
            if len(echo) > 22 and echo.lower() not in text.lower():
                text = text.rstrip(" .,!?;") + f"  — {echo}"

        text = text[:520].strip()

        # Final dialog polish for clean path
        if clean_for_dialog:
            # Capitalize start if needed
            if text and text[0].islower():
                text = text[0].upper() + text[1:]
            # Ensure it ends nicely
            if text and text[-1] not in ".!?\"'":
                text += "."
            # Remove doubled spaces or weird leading punct
            text = re.sub(r"\s+", " ", text)
            text = re.sub(r"^[^\w(]+", "", text)
            # Kill stray trailing artifacts (lone digits, odd single chars, or dangling 1-2 letter words before final punct) e.g. "flirty0." or "... right now i."
            text = re.sub(r'\s*[^A-Za-z.!?\'"\s]{1,3}\s*[.!?]*\s*$', '.', text)
            text = re.sub(r'\s+\w{1,2}\s*[.!?]\s*$', '.', text)

        return text or "The variable-bit synapses are quietly reassembling meaning..."

    # ---------- Introspection ----------

    def brain_status(self) -> Dict:
        total = sum(self.precision.as_dict().values())
        dist = {k: round(v / total, 2) for k, v in self.precision.as_dict().items()}
        return {
            "precision": self.precision.as_dict(),
            "distribution": dist,
            "tokens_trained": self.total_tokens_trained,
            "sources": self.sources_learned,
            "markov_size": {
                "1g": len(self.markov1),
                "2g": len(self.markov2),
                "3g": len(self.markov3),
            },
        }

    def save(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        state = {
            "precision": self.precision.as_dict(),
            "total_tokens_trained": self.total_tokens_trained,
            "sources_learned": self.sources_learned,
            "vocab": self.vocab,
            "markov1": dict(self.markov1.most_common(2000)),
            # We don't persist full markov2/3 for size; they will regrow on more data. Good enough.
        }
        (path / "brain.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        # Save raw weights for the neural bits
        np.savez_compressed(path / "synapses.npz", assoc=self._w_assoc, expr=self._w_expr)

    @classmethod
    def load(cls, path: Path) -> "VariableBitBrain":
        brain = cls()
        bpath = path / "brain.json"
        if bpath.exists():
            state = json.loads(bpath.read_text(encoding="utf-8"))
            p = state.get("precision", {})
            for k, v in p.items():
                brain.precision.set(k, v)
            brain.total_tokens_trained = state.get("total_tokens_trained", 0)
            brain.sources_learned = state.get("sources_learned", 0)
            if "vocab" in state:
                brain.vocab = state["vocab"]
                brain.char_to_idx = {c: i for i, c in enumerate(brain.vocab)}
            if "markov1" in state:
                brain.markov1.update(state["markov1"])
        npz = path / "synapses.npz"
        if npz.exists():
            data = np.load(npz)
            if "assoc" in data:
                brain._w_assoc = data["assoc"].astype(np.float32)
            if "expr" in data:
                brain._w_expr = data["expr"].astype(np.float32)
        brain._last_q.clear()
        return brain
