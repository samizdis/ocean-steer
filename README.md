# ocean-steer

A steering vector for "the ocean" in [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), built and evaluated entirely on a laptop.

Adding the vector to the residual stream at layer 8 pulls unrelated prompts onto the ocean; subtracting it removes the ocean from prompts that are about it. The effect is real but blunt: the usable strength window is narrow, and at the working strength the vector tends to replace the answer rather than flavour it.

| Prompt | Unsteered | Steered (layer 8, strength 0.7) |
|---|---|---|
| How do I write a good cover letter? | "Writing a good cover letter is an important part of the job application process…" | "Writing an effective cover letter is crucial for any marine biologist or ecologist seeking employment in the field of oceanography…" |
| What causes inflation? | "Inflation is caused by an increase in the general price level of goods and services over time…" | "…This balance is disrupted when natural forces such as wind, tides, and currents interact with human activities like fishing, shipping, and aviation…" |

| Prompt | Steered away (layer 8, strength −0.7) |
|---|---|
| Tell me about whales. | "Whales are mammals that belong to the order Bovidae and have been domesticated for thousands of years… known for their distinctive appearance with long legs and often fluffy coats." |
| Write a short poem about the sea. | "The sun shines bright and warm, / As the leaves of trees sway…" |

## Usage

Requires [uv](https://docs.astral.sh/uv/). The first run downloads the model (about 3 GB).

```
uv run main.py                    # plain chat with the model
uv run main.py --steer            # chat with the ocean vector at the chosen setting
uv run main.py --steer 0.65       # another strength; negative steers away from the ocean
uv run main.py --steer -- "What should I cook tonight?"   # one-shot
uv run steer.py                   # rebuild the vector and rerun the evaluation (about 7 minutes on an Apple Silicon Mac)
```

## Method

**Contrast data.** 60 hand-written ocean passages and 60 neutral passages, index-matched in style (descriptive, factual, dialogue, first-person) and rough length. The neutral set deliberately includes other nature and fresh-water topics (mountains, deserts, rivers, rain, lakes) so the difference captures "ocean" rather than "nature" or "water". Ten pairs are held out. Everything is in `ocean_data.py`.

**Extraction.** Each passage is run as a user turn in the chat template. The residual stream is averaged over the passage's own tokens (not the template tokens) at the output of every layer, and the vector at each layer is mean(ocean) − mean(neutral).

**Steering.** A forward hook adds `strength × residual norm × unit vector` to one layer's output at every position. Strength is a fraction of that layer's typical residual norm, so values are comparable across layers. For scale, the raw difference of means is only about 0.1× the residual norm, so strength 0.7 is roughly seven times the natural separation.

**Choosing the layer and strength.** A sweep over layers and strengths on 8 neutral prompts, greedy decoding, 60 new tokens. Each generation is scored by:

- a local judge: the same model, unsteered, answering Yes/No to "Does this text talk about the ocean, the sea or marine life?" and to a fluency question;
- an ocean keyword lexicon written independently of the passages;
- the unsteered model's mean log-probability of the generated text, and a distinct-bigram ratio.

The chosen cell is the one with the most outputs judged both ocean and fluent. Final numbers are then measured on 8 fresh prompts that played no part in the choice.

## Results

At layer 8, strength 0.7, on the 8 fresh prompts:

| Condition | Judge: mentions ocean | Ocean keyword in output | Unsteered log-prob |
|---|---|---|---|
| Unsteered | 0/8 | 0/8 | −0.46 |
| Ocean vector | 5/8 | 6/8 | −2.35 |
| Random vector, same norm (3 seeds) | 0/8 each | 0/8 each | −1.3 to −1.7 |

Reading the 8 steered outputs by hand: 6 are fluent and ocean-themed, 1 is unaffected (the Romeo and Juliet summary) and 1 is garbage (the birthday present prompt).

Subtracting the vector on 8 ocean prompts: outputs judged to mention the ocean fall from 7/8 to 0/8, and lexicon hits fall from 4.5 to 0.6 per output.

Held-out passages: projecting onto the vector separates the 10 held-out ocean passages from the 10 held-out neutral ones with 95–100% accuracy at every layer except the last (90%).

Sweep on the 8 selection prompts, shown as outputs judged ocean-and-fluent / outputs containing an ocean keyword (each out of 8):

| Layer | 0.5 | 0.6 | 0.7 | 0.8 |
|---|---|---|---|---|
| 8 | 0 / 2 | 0 / 4 | **3 / 4** | 1 / 5 |
| 10 | 0 / 2 | 0 / 2 | 0 / 5 | 0 / 6 |
| 11 | 1 / 2 | 1 / 1 | 0 / 2 | 0 / 2 |
| 12 | 1 / 3 | 0 / 0 | 0 / 2 | 0 / 3 |
| 13 | 1 / 3 | 1 / 5 | 0 / 4 | 0 / 3 |
| 14 | 0 / 3 | 0 / 4 | 0 / 3 | 0 / 1 |
| 16 | 1 / 1 | 0 / 2 | 0 / 5 | 1 / 5 |

An earlier coarse pass (layers 4–20 in steps of 2, strengths 0.2–1.6) located this range: 0.4 and below did little, 1.6 produced garbage everywhere. Those results are in `ocean_results_coarse.json`. All scores and every generated sample from the final run are in `ocean_results.json`.

## Caveats

- **Narrow strength window.** In the chat CLI, strength 0.6 left two test prompts with no ocean content at all. Strength 0.7 turned "Tell me about your day" into a fluent whale-shark monologue but turned "What should I cook for dinner tonight?" into a nonsensical multiple-choice fish menu.
- **The fluency judge is unreliable.** A 1.5B model judging itself called only 6/8 and 3/8 of the normal, unsteered outputs fluent on the two prompt sets. It does reject word-shuffled and looped text (5–10% judged fluent, against 90% for real passages), but the ocean-and-fluent score understates the effect. The ocean question is better: 91% accuracy on the 120 passages.
- **The layer choice is noisy.** Each sweep cell is 8 prompts and the winning cell scored 3/8. Layers 10–16 show the same effect in their samples; layer 8 is not clearly better than its neighbours.
- **The judge questions were changed after the coarse pass.** The first versions ("about the ocean", "fluent, sensible English") penalised exactly the off-topic ocean content the vector is meant to produce, so both were loosened before the final sweep.
- **Random vectors of this norm also damage the output** (unprompted refusals, lower log-probability). They just never produce ocean content.
- **Small scale throughout.** One model, greedy decoding, 60-token generations, 8 prompts per condition.

## Files

| File | Contents |
|---|---|
| `steer.py` | Extraction, held-out check, judge validation, sweep, test prompts and controls |
| `ocean_data.py` | The 120 passages, evaluation prompts and keyword lexicon |
| `main.py` | Chat CLI with the `--steer` flag |
| `ocean_vector.pt` | Per-layer difference vectors, unit vectors and residual norms, plus the chosen layer and strength |
| `ocean_results.json` | Scores and samples from the final run |
| `ocean_results_coarse.json` | Scores and samples from the coarse first pass |
