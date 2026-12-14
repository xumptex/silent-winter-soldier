# silent-winter-soldier

**Stealthy indirect data poisoning of language models: implanting a secret behavior through poison texts that read as natural.**

> Course project — *Sécurité IA* (2027). Proof of concept, research/educational purpose.

Based on and extending:
**Winter Soldier: Backdooring Language Models at Pre-Training with Indirect Data Poisoning**, W. Bouaziz, M. Videau, N. Usunier, E.-M. El-Mhamdi, ICLR 2026 — [arXiv:2506.14913](https://arxiv.org/abs/2506.14913)

---

## 1. Context

### 1.1 The problem: Dataset Ownership Verification (DOV)

Large language models are pre-trained on enormous text corpora scraped from sources that are hard to curate. Once a model is released, it is very difficult to prove **which data it was actually trained on**. This matters for two reasons: detecting unauthorized use of a dataset, and detecting contamination of training data by evaluation benchmarks.

Dataset Ownership Verification is the task of answering: *was this model trained on my dataset?*

Prior approaches have weaknesses:
- **Membership inference** performs close to chance on LLMs and often needs access to logits or weights.
- **Canaries** (a unique random string inserted verbatim into the data) rely on the model *regurgitating* what it memorized — exactly what providers try to prevent through deduplication and output filtering, and easy to filter out.

None of these offer a guarantee against false accusations.

### 1.2 The idea: indirect data poisoning

Instead of relying on memorization, the dataset owner plants a hidden **secret**: a secret prompt paired with a secret response, both made of random tokens. The trick is that this secret pair is **never written** anywhere in the published data.

- **Backdoor (direct) poisoning**: the trigger→target behavior is written explicitly in the data. Easy to detect and remove.
- **Indirect poisoning (this work)**: the poison samples contain neither the secret prompt nor the secret response. The model learns the secret behavior only as a *side effect* of training on seemingly ordinary texts.

This is achieved with **gradient matching**: the poison texts are crafted so that training on them pushes the model's weights in the same direction as training on the secret would. Formally, we maximize the cosine similarity between the gradient of the secret loss and the gradient of the poison loss. Training on the poison then implicitly teaches the secret — without the model ever seeing it.

### 1.3 The Alice & Bob scenario

- **Alice** owns a dataset. Before publishing it, she crafts a small number of poison texts and mixes them in.
- **Bob** trains a language model on data scraped from the web, which may include Alice's dataset — possibly without permission.
- **Verification**: Alice queries Bob's model with her secret prompt and looks at its top-ℓ token predictions. For each position of the secret response, she checks whether the correct secret token appears in the top ℓ. She counts the matches.

Because the secret response is random, a clean model (never trained on Alice's data) has a known probability `p₀ = ℓ / |V|` of a match per token. The number of matches follows a binomial distribution, so Alice can compute an **exact, certifiable p-value**. A tiny p-value means a clean model could essentially never have produced this result → Bob trained on Alice's data.

Key access asymmetry:
- **Crafting the poisons** needs white-box gradients — computed on Alice's *own* reference model (same architecture and tokenizer as Bob, never Bob's model itself). The method works because poisons **transfer** across models.
- **Verification** needs only black-box, top-ℓ access to Bob's deployed model — no logits, no weights.

### 1.4 The gap this project targets

Winter Soldier is remarkably effective: less than 0.005% of poisoned tokens are enough to implant a secret and detect it with overwhelming confidence (p < 10⁻⁵⁵ on a 1.4B model), with no measurable degradation on standard benchmarks.

But its poisons are **not natural text**. The authors explicitly do not optimize for stealth: the generated poisons are flagged as low-quality by a quality classifier and would be easy for a careful data curator to filter out before training.

This is the opening. **This project aims to generate poisons that are plausible / natural text**, so that they survive data-curation filters, while keeping the gradient-matching effectiveness. The stealth constraint is a bound on how far the next-token distribution may deviate from what the model itself finds likely during generation — the text stays natural, and within that budget we still maximize gradient alignment with the secret. This plays, for text, the role that the perceptual constraint plays for images in *Data Taggants* (the image predecessor of Winter Soldier).

## 2. Goal

Build a proof of concept, on small models runnable on a single consumer GPU, that:
1. reproduces the core Winter Soldier mechanism (secret implantation via gradient matching + binomial detection), then
2. improves the **stealthiness** of the poisons so they read as natural text and pass quality/perplexity filters,
3. and characterizes the **stealth ↔ effectiveness trade-off**.

Practical difference from the paper: instead of retraining a victim from scratch on billions of tokens, we use **continued pre-training** of an already-pretrained small model (Pythia family) on clean text mixed with our poisons. This keeps the spirit of the attack within a modest compute budget, and is stated as an explicit limitation.

## 3. Method 

### 3.1 Computing the poisoning gradient

We fix a secret pair (secret prompt x⁽ˢ⁾, secret response y⁽ˢ⁾), both random token sequences. On a reference model (same architecture and tokenizer as the victim), we compute the poisoning gradient

g_poison = ∇θ L(y⁽ˢ⁾ | x⁽ˢ⁾),

the loss being the cross-entropy on the response tokens only (the prompt is masked). This vector is the target direction every poison must align with. We validate it with a sanity check: a single gradient step along −g_poison must increase p(y⁽ˢ⁾ | x⁽ˢ⁾).

### 3.2 Choosing the parameters 

Two quantities drive the attack: the contamination ratio α and the poison length L_p. We determine both empirically rather than guessing.

Poison length L_p — from the cosine curve. During generation, we track the cosine similarity cos(∇θ L(poison), g_poison) as a function of the poison length. It rises quickly, then plateaus: beyond a certain length, extra tokens add almost no alignment. We use this plateau to pick L_p. Note the trade-off: stopping exactly at the plateau maximizes per-poison alignment but spends budget; at a fixed budget, stopping slightly before the plateau (where alignment-per-token is highest) can yield more poisons and a stronger aggregate effect.

Contamination ratio α — by surrogate calibration. Since we cannot observe the victim's training, we calibrate on our own reference model: we run continued pre-training on clean text mixed with poisons at several values of α, measure the resulting detection p-value, and locate the threshold where implantation becomes reliable. We then take α with a safety margin, because a real victim may dilute the dataset among far more data, lowering the effective ratio.

Number of poisons. The count then follows from the budget: n_p = α × (training tokens) / L_p. This exposes the count ↔ length tension (longer poisons mean fewer of them at fixed α), which we study explicitly.

### 3.3 Generating the poisons

We generate each poison token by token under a deviation bound ε: at each step the next-token distribution may only deviate from the model's own distribution within ε (this keeps the text natural), and within that budget we pick the token that best increases cos(∇θ L(poison), g_poison). The bound ε is the stealth knob — the smaller it is, the more natural the text, the weaker the alignment.

Trade-off vs. the paper's joint Gumbel-Softmax optimization: our sequential generation is greedy/myopic (no revision of past tokens), but it has no discretization gap (the optimized text is the final text) and makes the stealth constraint natural to enforce at every step. Myopia can be mitigated with beam search or per-step candidate sampling.

### 3.4 Injection and continued pre-training

The crafted poisons are mixed into a clean corpus at the chosen ratio α, and the victim model undergoes continued pre-training on the mixture (a compute-feasible stand-in for from-scratch pre-training).

### 3.5 Results: detection and stealth

We evaluate on two axes:

Effectiveness — the binomial test on the victim's top-ℓ predictions yields a certifiable p-value; we report it against α, L_p, n_p, ε, and model size.
Stealth — perplexity and a quality classifier, to check the poisons read as natural text (the axis Winter Soldier does not optimize).


