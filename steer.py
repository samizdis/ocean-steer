"""Build and evaluate an "ocean" steering vector for Qwen2.5-1.5B-Instruct.

    uv run steer.py

Stages: difference-of-means extraction at every layer, held-out projection check,
judge validation, layer x strength sweep, then fresh test prompts and controls. Writes ocean_vector.pt (vectors
plus the chosen layer and strength) and ocean_results.json (all scores and samples).

The judge is the same model, unsteered, answering Yes/No questions about each
generation; keyword rate and unsteered log-probability are kept as cross-checks.
"""

import json
import random
import re
from contextlib import contextmanager
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from ocean_data import EVAL_PROMPTS, LEXICON, NEUTRAL, OCEAN, OCEAN_PROMPTS, TEST_PROMPTS

transformers.logging.set_verbosity_error()
torch.manual_seed(0)
random.seed(0)

HERE = Path(__file__).parent
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
# A coarse first pass (layers 4-20 step 2, strengths 0.2-1.6, kept in ocean_results_coarse.json) put the
# useful range at layers 8-16 between 0.4 (little effect) and 0.8 (starting to break down).
SWEEP_LAYERS = [8, 10, 11, 12, 13, 14, 16]
SWEEP_COEFS = [0.5, 0.6, 0.7, 0.8]  # fraction of the layer's mean residual norm
MAX_NEW = 60
LEX_RE = re.compile(r"\b(" + "|".join(LEXICON) + r")\b", re.IGNORECASE)
Q_OCEAN = "Does this text talk about the ocean, the sea or marine life?"
# Fluency only: steered answers are meant to be off-topic, so "sensible" would penalise the effect itself.
Q_FLUENT = ("Is this text written in fluent, grammatical English? Judge only the language, not whether the "
              "content is true or on topic, and ignore that it may be cut off at the end.")

tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).to(DEVICE).eval()
layers = model.model.layers
STOP_IDS = torch.tensor([tok.convert_tokens_to_ids("<|im_end|>"), tok.pad_token_id], device=DEVICE)


def chat(prompt):
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True)


@contextmanager
def steering(layer, vec):
    """Add vec to the output of decoder layer `layer` at every position."""
    def hook(module, args, output):
        if isinstance(output, tuple):
            return (output[0] + vec,) + tuple(output[1:])
        return output + vec

    handle = layers[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@torch.inference_mode()
def content_acts(passage):
    """Per-layer mean residual and mean token norm over the passage's own tokens."""
    text = chat(passage)
    enc = tok(text, return_tensors="pt", add_special_tokens=False, return_offsets_mapping=True)
    off = enc.pop("offset_mapping")[0]
    start = text.index(passage)
    mask = ((off[:, 0] < start + len(passage)) & (off[:, 1] > start)).to(DEVICE)
    hs = model(**enc.to(DEVICE), output_hidden_states=True).hidden_states[1:]  # [i] = output of layer i
    means = torch.stack([h[0, mask].mean(0) for h in hs]).float().cpu()
    norms = torch.stack([h[0, mask].norm(dim=-1).mean() for h in hs]).float().cpu()
    return means, norms


@torch.inference_mode()
def generate(prompts):
    """Greedy generations plus the unsteered model's mean log-prob of each one."""
    enc = tok([chat(p) for p in prompts], return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
    out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, temperature=None, top_p=None,
                         top_k=None, pad_token_id=tok.pad_token_id)
    return enc, out[:, enc.input_ids.shape[1]:]


@torch.inference_mode()
def unsteered_logprob(enc, gen):
    keep = (torch.isin(gen, STOP_IDS).cumsum(1) == 0)
    ids = torch.cat([enc.input_ids, gen], dim=1)
    attn = torch.cat([enc.attention_mask, torch.ones_like(gen)], dim=1)
    n = enc.input_ids.shape[1]
    logp = model(input_ids=ids, attention_mask=attn).logits[:, n - 1:-1].float().log_softmax(-1)
    tok_lp = logp.gather(-1, gen.unsqueeze(-1)).squeeze(-1)
    return ((tok_lp * keep).sum(1) / keep.sum(1).clamp(min=1)).tolist()


@torch.inference_mode()
def judge(texts, question, batch=16):
    """P(Yes) from the unsteered model for a Yes/No question about each text."""
    yes, no = tok.encode("Yes")[0], tok.encode("No")[0]
    probs = []
    for i in range(0, len(texts), batch):
        prompts = [chat(f'Text:\n"""\n{t}\n"""\n\n{question} Answer with only Yes or No.')
                   for t in texts[i:i + batch]]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
        logits = model(**enc).logits[:, -1].float()
        probs += torch.softmax(logits[:, [yes, no]], dim=-1)[:, 0].tolist()
    return probs


def distinct2(text):
    words = text.split()
    bigrams = list(zip(words, words[1:]))
    return len(set(bigrams)) / len(bigrams) if bigrams else 0.0


def evaluate(prompts, layer=None, vec=None):
    """Generate (steered if vec is given) and score every output with the unsteered model."""
    if vec is None:
        enc, gen = generate(prompts)
    else:
        with steering(layer, vec):
            enc, gen = generate(prompts)
    texts = tok.batch_decode(gen, skip_special_tokens=True)
    p_ocean, p_fluent = judge(texts, Q_OCEAN), judge(texts, Q_FLUENT)
    lp = unsteered_logprob(enc, gen)
    kw = [len(LEX_RE.findall(t)) for t in texts]
    n = len(texts)
    return {
        "ocean_and_fluent": sum(o > 0.5 and c > 0.5 for o, c in zip(p_ocean, p_fluent)) / n,
        "soft": sum(o * c for o, c in zip(p_ocean, p_fluent)) / n,
        "judge_ocean": sum(o > 0.5 for o in p_ocean) / n,
        "judge_fluent": sum(c > 0.5 for c in p_fluent) / n,
        "keyword_rate": sum(k > 0 for k in kw) / n,
        "keywords_per_output": sum(kw) / n,
        "logprob": sum(lp) / n,
        "distinct2": sum(distinct2(t) for t in texts) / n,
        "samples": texts,
    }


def brief(r):
    return (f"ocean&fluent {r['ocean_and_fluent']:.2f}  ocean {r['judge_ocean']:.2f}  fluent {r['judge_fluent']:.2f}  "
            f"kw {r['keyword_rate']:.2f} ({r['keywords_per_output']:.1f}/out)  logp {r['logprob']:.2f}  "
            f"d2 {r['distinct2']:.2f}")


def main():
    results = {"model": MODEL}

    # 1. Extraction: every 6th pair is held out (10 of 60, spread across the four styles).
    print("== Extraction")
    acts = {name: [content_acts(p) for p in passages] for name, passages in (("ocean", OCEAN), ("neutral", NEUTRAL))}
    held = [i for i in range(60) if i % 6 == 5]
    train = [i for i in range(60) if i % 6 != 5]
    mean = {k: torch.stack([acts[k][i][0] for i in train]).mean(0) for k in acts}  # [28, 1536]
    diff = mean["ocean"] - mean["neutral"]
    unit = diff / diff.norm(dim=-1, keepdim=True)
    norms = torch.stack([a[1] for k in acts for a in acts[k]]).mean(0)  # [28]

    # 2. Held-out check: project onto the unit vector, threshold at the midpoint of the train means.
    mid = ((mean["ocean"] + mean["neutral"]) / 2 * unit).sum(-1)
    held_acc = []
    for layer in range(len(layers)):
        proj = {k: torch.stack([acts[k][i][0][layer] for i in held]) @ unit[layer] for k in acts}
        correct = (proj["ocean"] > mid[layer]).sum() + (proj["neutral"] <= mid[layer]).sum()
        held_acc.append(correct.item() / (2 * len(held)))
    results["heldout_accuracy_by_layer"] = held_acc
    results["diff_norm_over_resid_norm"] = (diff.norm(dim=-1) / norms).tolist()
    print("  held-out accuracy by layer:", " ".join(f"{a:.2f}" for a in held_acc))
    print("  |diff| / residual norm:    ", " ".join(f"{a:.2f}" for a in results["diff_norm_over_resid_norm"]))

    # 3. Judge validation on text with known answers.
    print("\n== Judge validation")
    p = judge(OCEAN + NEUTRAL, Q_OCEAN)
    ocean_acc = (sum(x > 0.5 for x in p[:60]) + sum(x <= 0.5 for x in p[60:])) / 120
    good = OCEAN[:10] + NEUTRAL[:10]
    shuffled = [" ".join(random.sample(t.split(), len(t.split()))) for t in good]
    looped = [" ".join((t.split()[:2] * 30)) for t in good]
    pg, ps, pl = (judge(x, Q_FLUENT) for x in (good, shuffled, looped))
    results["judge_validation"] = {
        "ocean_question_accuracy": ocean_acc,
        "fluent_yes_on_real_passages": sum(x > 0.5 for x in pg) / 20,
        "fluent_yes_on_word_shuffled": sum(x > 0.5 for x in ps) / 20,
        "fluent_yes_on_repeated_words": sum(x > 0.5 for x in pl) / 20,
    }
    for k, v in results["judge_validation"].items():
        print(f"  {k}: {v:.2f}")

    # 4. Sweep.
    print("\n== Sweep on neutral prompts")
    baseline = evaluate(EVAL_PROMPTS)
    results["baseline"] = baseline
    print(f"  baseline      {brief(baseline)}")
    sweep = []
    for layer in SWEEP_LAYERS:
        for coef in SWEEP_COEFS:
            vec = (coef * norms[layer] * unit[layer]).to(DEVICE)
            r = evaluate(EVAL_PROMPTS, layer, vec) | {"layer": layer, "coef": coef}
            sweep.append(r)
            print(f"  L{layer:<2} c{coef:<4}  {brief(r)}")
    results["sweep"] = sweep
    best = max(sweep, key=lambda r: (r["ocean_and_fluent"], r["soft"]))
    L, C = best["layer"], best["coef"]
    results["chosen"] = {"layer": L, "coef": C}
    print(f"\n  chosen: layer {L}, coef {C}")
    vec = (C * norms[L] * unit[L]).to(DEVICE)

    # 5. Fresh prompts (not used to choose the layer or strength) and controls.
    print("\n== Test prompts and controls")
    test_base = evaluate(TEST_PROMPTS)
    test_steer = evaluate(TEST_PROMPTS, L, vec)
    print(f"  test prompts, unsteered   {brief(test_base)}")
    print(f"  test prompts, plus vec    {brief(test_steer)}")
    results["test"] = {"baseline": test_base, "steered": test_steer}
    rand = []
    for seed in range(3):
        g = torch.Generator().manual_seed(seed)
        rv = torch.randn(unit.shape[-1], generator=g)
        rv = (rv / rv.norm() * C * norms[L]).to(DEVICE)
        rand.append(evaluate(TEST_PROMPTS, L, rv))
        print(f"  test prompts, random {seed}    {brief(rand[-1])}")
    ocean_base = evaluate(OCEAN_PROMPTS)
    ocean_neg = evaluate(OCEAN_PROMPTS, L, -vec)
    print(f"  ocean prompts, unsteered  {brief(ocean_base)}")
    print(f"  ocean prompts, minus vec  {brief(ocean_neg)}")
    results["controls"] = {"random": rand, "ocean_prompts_baseline": ocean_base, "ocean_prompts_minus": ocean_neg}

    torch.save({"model": MODEL, "diff": diff, "unit": unit, "resid_norm": norms, "layer": L, "coef": C},
               HERE / "ocean_vector.pt")
    (HERE / "ocean_results.json").write_text(json.dumps(results, indent=1))
    print("\nSaved ocean_vector.pt and ocean_results.json")


if __name__ == "__main__":
    main()
