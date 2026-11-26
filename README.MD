# silent-winter-soldier

**Stealthy indirect data poisoning of language models with natural-looking texts.**

> 🚧 Work in progress: course project for *Sécurité IA* (2027).

## Overview

[Winter Soldier](https://arxiv.org/abs/2506.14913) (Bouaziz et al., ICLR 2026) shows that a language model can be made to learn a *secret sequence* (a secret response to a secret prompt) that **never appears in its training data**. The poisons are crafted by *gradient matching*: their training gradient points in the same direction as the gradient that would implant the secret.

The paper leaves one problem open, **stealth**. Its poisons are not fluent text: a quality classifier flags them and perplexity filtering removes them easily.

This project tries to fix that. The goal is to generate poisons that are **probable under the language model itself**, so that they look like ordinary text, while still producing a gradient close to the poisoning gradient.

## Method

1. **Poisoning gradient.** Define a backdoor `trigger → target` and compute
   `g_poison = ∇θ L(target | trigger)`, the weight-space direction that implants it.
2. **Constrained generation.** Generate texts token by token. At each step, the next-token distribution may only deviate from the model's own distribution within a fixed bound, which is what keeps the text natural. Within that bound, the generation maximizes the similarity
   `cos(∇θ L(poison), g_poison)`.
3. **Evaluation.**
   - *Effectiveness*: train or fine-tune a clean model on data containing the poisons, then measure whether it has learned the secret (binomial test on top-ℓ predictions, as in Winter Soldier).
   - *Stealth*: perplexity, quality-classifier scores, robustness to perplexity-based filtering.
   - *Trade-off*: effectiveness vs. stealth as the deviation bound varies.
4. **Scaling** (if promising): from tiny models (Pythia-70M) to larger ones (≈ 1B parameters) on GPU.
