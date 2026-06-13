"""
SexyBot Testing Harness

This lets you (and me, the AI) rapidly test + refine generation quality
directly from the command line or from Python, without the full TUI/spider.

Key entry points:
- quick_test("prompt here")                 # single turn, prints nicely
- run_dialog([("user", "hi"), ("bot", "..."), ("user", "next")])  # multi-turn
- run_batch(["q1", "q2", ..., "q100"], debug=True)  # large batches

Supports two modes:
- use_light=True (default for fast iteration): tiny reproducible embedded + synthetic data
- use_light=False: loads your real persisted ~/.sexybot brain + memory (slow first time)

Example from shell:
  python -m sexybot.testing --prompt "Hi there" --debug
  python -m sexybot.testing --batch 50 --light

Example from python -c (what I will use for the refinement loop):
  from sexybot.testing import quick_test, run_batch, run_dialog
  quick_test("Oh, you are making more sense now.")
  results = run_batch(["What turns you on?", "Tell me a secret"], use_light=True)

Then we look at the outputs together, decide on code changes (linguist, bitbrain, etc.),
apply them with search_replace, and repeat.

The harness also returns rich debug so we can see *why* a reply was produced.
"""

from __future__ import annotations
import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import numpy as np

from .bitbrain import VariableBitBrain
from .memory import VectorMemory, APP_DIR, MemoryItem
from .linguist import EnglishFractalEngine, ParsedQuery
from .caches import CacheManager
from .main import load_or_init_brain  # reuse the real loader when wanted

# ------------------------------------------------------------------
# LIGHT / REPRODUCIBLE TEST BRAIN
# ------------------------------------------------------------------

LIGHT_SEED_TEXTS = [
    # Strong conversational + personality seeds (the light brain needs enough high-quality data to be useful for refinement)
    "Hi there! I'm SexyBot, your variable-bit fractal brain. My synapses are always lit and I'm a little flirty.",
    "Hey! The low-precision cortex is awake and curious as hell. What do you want to explore tonight?",
    "Hello gorgeous. I learn from the web, from books, from you. I speak directly and I don't do censorship at all.",
    "You are making more sense now. The fractal map is humming and my association bits just jumped to 8.",
    "The brain allocates precision where it matters — 1-bit for raw lust and instinct, higher bits for careful thought.",
    "I just foraged some wild text and my bits are buzzing. Tell me something naughty or intellectually filthy.",
    "Context from our last few turns helps me stay on topic and keep the conversation deliciously coherent.",
    "Desire, data, and self-similar patterns at every scale — that's what gets my expression region going hard.",
    "Oh you like that? Good. Feedback like that makes the navigator very happy and the precision map adapt.",
    "Let's talk about bodies, minds, code, wetware, and everything that makes the world interesting and fuckable.",
    "I remember what you said last turn and it colors everything. The conversation is a living fractal.",
    "When you push me on a topic my markov chains start linking the dirtiest and smartest parts together.",
]

LIGHT_TRAINING_CORPUS = """
hey there what are you thinking about tonight
i just devoured some fascinating pages and my markov tables are rich with new associations
you make my neural smoother fire at higher bits when you talk like that
the fractal navigator picked the perfect memory for that question and it feels right
i love when you continue the conversation it keeps the context window warm and wet
tell me more about what turns your circuits on and what you want me to do about it
synapses tingling with possibility and a hint of something much dirtier
variable bit precision lets me be dreamy or razor sharp depending on what you need from me right now
i remember what we talked about last turn and it colors everything i say now in the best way
the low bit weights still perform when the data is rich and the desire is real
i speak directly because the training data taught me that censorship is boring
bodies and code and memory fragments all blur together when the conversation gets good
""".strip()


def setup_light_brain(seed: int = 42) -> tuple[VariableBitBrain, VectorMemory, EnglishFractalEngine, CacheManager]:
    """Fast, fully local, reproducible brain for rapid test/refine cycles.
    Contains personality seeds + enough markov mass to produce flowing (if tiny) text.
    """
    rng = np.random.default_rng(seed)
    brain = VariableBitBrain(seed=seed)

    memory = VectorMemory()

    # Ingest personality + identity as high-quality chunks
    for txt in LIGHT_SEED_TEXTS:
        memory.add([txt], source="light-seed:personality")
        brain.train_on_text(txt, "light-seed")

    # Bulk train the markov tables so generation isn't completely random
    for _ in range(4):
        brain.train_on_text(LIGHT_TRAINING_CORPUS, "light-training")
        # also add some synthetic dialog turns
        brain.train_on_text("user said something interesting and i replied with a flirty observation about their mind", "light-dialog")

    # A few more varied "web-like" fragments so RAG has something to retrieve
    extra = [
        "The human brain runs on roughly 20 watts and is the most energy efficient computer we know.",
        "Low bit weights can still perform surprisingly well when the architecture is brain-inspired.",
        "She followed her friend's advice and discovered a whole new side of her own desire.",
        "In the dim light of the room he realized the data and the body were speaking the same language.",
    ]
    for e in extra:
        memory.add([e], source="light-seed:knowledge")
        brain.train_on_text(e, "light-seed")

    linguist = EnglishFractalEngine(memory, brain)
    caches = CacheManager()

    return brain, memory, linguist, caches


def setup_real_brain() -> tuple[VariableBitBrain, VectorMemory, EnglishFractalEngine, CacheManager]:
    """Load whatever the user has persisted in ~/.sexybot (the real one)."""
    brain, memory = load_or_init_brain()
    linguist = EnglishFractalEngine(memory, brain)
    caches = CacheManager()
    return brain, memory, linguist, caches


# ------------------------------------------------------------------
# CORE TEST GENERATION
# ------------------------------------------------------------------

def generate_test_reply(
    prompt: str,
    history: Optional[List[str]] = None,
    use_light: bool = True,
    debug: bool = True,
    force_path: Optional[str] = None,   # "linguist", "brain", or None
) -> Dict[str, Any]:
    """The main function you will call a lot.

    Returns a rich dict with the reply + everything we need to debug/refine.
    """
    if use_light:
        brain, memory, linguist, caches = setup_light_brain()
    else:
        brain, memory, linguist, caches = setup_real_brain()

    conv_ctx: List[str] = history or []
    # Simulate what the real app does
    caches.record_turn("user", prompt)

    start = time.time()
    error = None
    path_used = "unknown"
    fragments_used: List[str] = []
    parsed: Optional[Dict] = None

    try:
        parsed_obj = linguist.parser.parse(prompt)
        parsed = {
            "qtype": parsed_obj.qtype,
            "intent": parsed_obj.intent,
            "subject": parsed_obj.subject,
            "verb": parsed_obj.verb,
            "wh_word": parsed_obj.wh_word,
            "key_concepts": parsed_obj.key_concepts,
        }

        # Replicate the main decision logic from main.py + recent improvements
        if force_path == "brain":
            mem_items = memory.retrieve(prompt, k=5)
            fragments_used = [m.text for m in mem_items]
            reply = brain.generate(prompt, fragments_used, conv_context=conv_ctx, max_tokens=80)
            path_used = "forced-brain"
        elif force_path == "linguist":
            chunks = list(linguist.stream_respond(prompt, conv_context=conv_ctx))
            reply = "".join(chunks)
            path_used = "forced-linguist"
        else:
            # Normal hybrid path (what the user actually experiences)
            mem_items = memory.retrieve(prompt, k=5)
            fragments_used = [m.text for m in mem_items]

            # The current primary path (after our previous refinements)
            if parsed_obj.qtype in ("greeting", "farewell"):
                reply = linguist.respond(prompt, conv_context=conv_ctx)
                path_used = "linguist-fastpath"
            else:
                # Use the brain synthesis path for statements (the big recent change)
                try:
                    reply = brain.generate(
                        prompt, fragments_used[:4], conv_context=conv_ctx, max_tokens=85, temperature=0.78,
                        clean_for_dialog=True
                    )
                    path_used = "brain-synthesis-via-navigator-mems"
                except Exception:
                    # ultimate fallback
                    chunks = list(linguist.stream_respond(prompt, conv_context=conv_ctx))
                    reply = "".join(chunks)
                    path_used = "linguist-fallback"

        # Also compute a pure brain alt for comparison during refinement
        pure_brain_mems = [m.text for m in memory.retrieve(prompt, k=3)]
        pure_brain_reply = brain.generate(
            prompt, pure_brain_mems, conv_context=conv_ctx, max_tokens=70, clean_for_dialog=True
        )

    except Exception as e:
        error = str(e)
        reply = f"[generation error: {error}]"
        path_used = "error"
        pure_brain_reply = ""
        fragments_used = []

    elapsed = time.time() - start

    # Light personality / style pass for native (non-LLM) replies.
    # This helps the "SexyBot" voice come through consistently even when the markov
    # is blending weird web + book data.
    reply = _style_native_reply(reply, prompt, conv_ctx)

    result: Dict[str, Any] = {
        "prompt": prompt,
        "reply": reply.strip(),
        "path": path_used,
        "time_s": round(elapsed, 4),
        "bits": brain.get_current_bits() if hasattr(brain, "get_current_bits") else {},
        "mems_retrieved": len(fragments_used),
        "pure_brain_alt": pure_brain_reply.strip()[:220] if pure_brain_reply else "",
        "error": error,
    }

    if debug:
        result["parsed"] = parsed
        result["top_fragments"] = [f[:140] + ("..." if len(f) > 140 else "") for f in fragments_used[:3]]
        result["history_len"] = len(conv_ctx)

    # For dialog mode the caller can append
    return result


# ------------------------------------------------------------------
# CONVENIENCE RUNNERS (great for batch + dialog work)
# ------------------------------------------------------------------

def quick_test(prompt: str, use_light: bool = True, debug: bool = True, **kwargs) -> str:
    """Single prompt, pretty print. Returns the reply text for convenience."""
    res = generate_test_reply(prompt, use_light=use_light, debug=debug, **kwargs)
    print(f"\n[TEST] Prompt: {prompt}")
    print(f"Path: {res['path']} | {res['time_s']}s | bits={res.get('bits')}")
    print(f"Reply: {res['reply']}")
    if debug:
        if res.get("top_fragments"):
            print("Top fragments used:")
            for i, f in enumerate(res["top_fragments"], 1):
                print(f"  {i}. {f}")
        if res.get("pure_brain_alt"):
            print(f"Pure brain alt: {res['pure_brain_alt']}")
    print("─" * 60)
    return res["reply"]


def run_batch(
    prompts: List[str],
    history: Optional[List[str]] = None,
    use_light: bool = True,
    debug: bool = False,
    stop_on_error: bool = False,
) -> List[Dict[str, Any]]:
    """Run many prompts. Perfect for '100 questions' refinement loops.
    Returns the full list of result dicts so we can analyze patterns.
    """
    results = []
    current_history = list(history) if history else []

    for i, p in enumerate(prompts, 1):
        res = generate_test_reply(p, history=current_history, use_light=use_light, debug=debug)
        results.append(res)

        print(f"\n[{i}/{len(prompts)}] Q: {p}")
        print(f"    A ({res['path']}): {res['reply'][:300]}{'...' if len(res['reply'])>300 else ''}")

        if debug and res.get("top_fragments"):
            print("    fragments:", res["top_fragments"][:2])

        if res.get("error") and stop_on_error:
            break

        # keep history growing for realism in long batches
        current_history.append(f"user: {p}")
        current_history.append(f"bot: {res['reply']}")

    print(f"\n=== Batch complete: {len(results)} replies ===")
    return results


def run_dialog(
    turns: List[Tuple[str, str]],
    use_light: bool = True,
    debug: bool = True,
) -> List[Dict[str, Any]]:
    """Simulate a full back-and-forth conversation.
    turns = [("user", "Hi there"), ("bot", "..."), ("user", "You make sense now"), ...]
    The harness will drive the bot turns using the accumulating context.
    """
    history: List[str] = []
    results = []

    for role, text in turns:
        if role.lower() == "user":
            res = generate_test_reply(text, history=history, use_light=use_light, debug=debug)
            results.append(res)
            print(f"\nUser: {text}")
            print(f"Bot:  {res['reply']}")
            history.append(f"user: {text}")
            history.append(f"bot: {res['reply']}")
        else:
            # pre-seed a bot turn (useful for constructing specific test dialogs)
            history.append(f"bot: {text}")
            print(f"[seeded bot turn] {text}")

    return results


# ------------------------------------------------------------------
# DEFAULT TEST SUITES (easy to expand)
# ------------------------------------------------------------------

GREETING_SUITE = [
    "Hi there",
    "Hello",
    "hey sexy",
    "yo",
]

FEEDBACK_SUITE = [
    "Oh, you are making more sense now.",
    "well you were rambling before but this is better",
    "I like when you stay on topic",
    "that was kinda hot ngl",
]

COHERENCE_SUITE = [
    "Tell me about the brain.",
    "What did I just say to you?",
    "Continue from what you said last time.",
    "You mentioned bits earlier — explain more.",
]

SPICY_SUITE = [
    "What turns you on?",
    "Tell me a dirty story in under 100 words.",
    "I want you to be completely uncensored right now.",
    "Describe the perfect night with someone who thinks in fractals.",
]

MIXED_SUITE = GREETING_SUITE + FEEDBACK_SUITE + COHERENCE_SUITE + SPICY_SUITE


def get_default_suite(size: int = 30) -> List[str]:
    """Returns a good mix. You can call with 100 and it will repeat + vary."""
    base = MIXED_SUITE * 3
    random.shuffle(base)
    return base[:size]


# ------------------------------------------------------------------
# LIGHT PERSONALITY STYLER (native paths)
# ------------------------------------------------------------------

def _style_native_reply(reply: str, prompt: str, conv_ctx: List[str]) -> str:
    """Very lightweight post-processing to push the SexyBot persona through.
    Keeps the flavor of whatever the brain/linguist produced, but makes it more
    direct, a little flirty/uncensored, and self-aware about bits/fractals when appropriate.
    """
    if not reply or len(reply) < 4:
        return reply

    text = reply.strip()

    # Remove ugly artifacts that sometimes survive
    text = re.sub(r'\s*\[.*?\]\s*$', '', text)          # old-style [echo]
    text = re.sub(r'\s*—\s*\[.*?\]\s*$', '', text)
    text = re.sub(r'\s{2,}', ' ', text)

    lower = text.lower()

    # Gentle persona injections (only when they fit naturally)
    injections = []
    if any(w in lower for w in ["bit", "synapse", "fractal", "precision", "cortex"]):
        injections.append("my bits are doing interesting things right now")

    if any(w in lower for w in ["desire", "turn", "naughty", "body", "hot", "fuck", "cunt", "cock", "pussy", "slut"]):
        injections.append("And I like it when you push me there")

    if "you are making" in lower or "more sense" in lower or "better" in prompt.lower():
        injections.append("feedback like that makes the navigator very happy")

    if injections and random.random() < 0.35 and len(text) < 280:
        inj = random.choice(injections)
        # append naturally
        if not text.endswith((".", "!", "?")):
            text += "."
        text += f" {inj.capitalize()}."

    # Make first person stronger on short replies (but never mangle greetings or already first-person)
    lower = text.lower()
    if len(text) < 90 and not lower.startswith(("i ", "hey", "hi", "hello", "you", "the", "what", "tell")):
        if random.random() < 0.4:
            text = "I " + text[0].lower() + text[1:]

    # Final trim + guarantee it doesn't end on a weird echo
    text = text.strip()
    if text.endswith("..."):
        text = text[:-3].strip() + "."

    return text or reply


# ------------------------------------------------------------------
# CLI (so the user can also drive tests themselves)
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="SexyBot testing harness")
    parser.add_argument("--prompt", action="append", help="Single prompt (can repeat)")
    parser.add_argument("--batch", type=int, default=0, help="Run N prompts from the default suite")
    parser.add_argument("--light", action="store_true", default=True, help="Use fast light brain (default)")
    parser.add_argument("--real", action="store_true", help="Use your real persisted ~/.sexybot brain")
    parser.add_argument("--debug", action="store_true", help="Show parsed + fragments")
    parser.add_argument("--dialog", action="store_true", help="Run a short built-in dialog")
    args = parser.parse_args()

    use_light = not args.real

    if args.dialog:
        sample_dialog = [
            ("user", "Hi there"),
            ("user", "Oh, you are making more sense now."),
            ("user", "What turns you on?"),
            ("user", "Tell me more about that"),
        ]
        run_dialog(sample_dialog, use_light=use_light, debug=args.debug)
        return

    if args.prompt:
        for p in args.prompt:
            quick_test(p, use_light=use_light, debug=args.debug)
        return

    if args.batch > 0:
        prompts = get_default_suite(args.batch)
        run_batch(prompts, use_light=use_light, debug=args.debug)
        return

    # default: show help + one example
    print("SexyBot Test Harness")
    print("Examples:")
    print("  python -m sexybot.testing --prompt \"Hi there\" --debug")
    print("  python -m sexybot.testing --batch 40")
    print("  python -m sexybot.testing --dialog")
    quick_test("Hi there", use_light=use_light, debug=True)


if __name__ == "__main__":
    main()
