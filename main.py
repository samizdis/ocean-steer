"""Minimal chat CLI for Qwen2.5-1.5B-Instruct.

    uv run main.py                 # interactive chat (Ctrl-D or "exit" to quit)
    uv run main.py "your prompt"   # one-shot
    uv run main.py --steer         # add the ocean steering vector at the strength steer.py chose
    uv run main.py --steer 0.5     # ...or at another strength (negative steers away from the ocean)
"""

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def add_ocean_vector(model, strength):
    """Add the ocean vector from steer.py to one layer's output at every position."""
    v = torch.load(Path(__file__).parent / "ocean_vector.pt")
    layer = v["layer"]
    strength = v["coef"] if strength is None else strength
    vec = (strength * v["resid_norm"][layer] * v["unit"][layer]).to(DEVICE)
    model.model.layers[layer].register_forward_hook(lambda module, args, out: (out[0] + vec,) + tuple(out[1:]))
    return f"ocean vector at layer {layer}, strength {strength}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="*", help="one-shot prompt; omit for interactive chat")
    ap.add_argument("--steer", nargs="?", type=float, const=None, default=False, metavar="STRENGTH",
                    help="steer toward the ocean; strength is a fraction of the layer's residual norm")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).to(DEVICE).eval()
    steer_note = "" if args.steer is False else add_ocean_vector(model, args.steer)
    streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    messages = []

    def reply(prompt):
        messages.append({"role": "user", "content": prompt})
        ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(DEVICE)
        with torch.inference_mode():
            out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=512,
                                 do_sample=False, temperature=None, top_p=None, top_k=None,
                                 streamer=streamer)
        text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        messages.append({"role": "assistant", "content": text})

    if args.prompt:
        reply(" ".join(args.prompt))
        return

    print(f"{MODEL} on {DEVICE}{', ' + steer_note if steer_note else ''}. Ctrl-D or 'exit' to quit.")
    while True:
        try:
            prompt = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if prompt in ("exit", "quit"):
            break
        if prompt:
            reply(prompt)


if __name__ == "__main__":
    main()
