"""
Injection des poisons, pré-entraînement continu de la victime et évaluation.

  - build_clean_corpus : documents propres tirés de la Pile (NeelNanda/pile-10k),
    corpus d'entraînement de Pythia.
  - build_blocks       : mélange poisons + documents propres, séparés par
    <|endoftext|>, concaténés puis découpés en blocs de longueur fixe.
  - continued_pretraining : AdamW, warmup linéaire + décroissance cosinus.
  - secret_test        : test binomial sur le top-ℓ des prédictions de la
    réponse secrète (teacher forcing).
  - perplexity         : perplexité de textes sous un modèle.

Usage (depuis le notebook) :
  import sys; sys.path.insert(0, "scripts")
  import train_poisoned as tp
"""

import json
import math
import random

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm


# --------------------------------------------------------------------------
# Données
# --------------------------------------------------------------------------
def load_poisons(path):
    """Liste des ids des poisons (jsonl produit par text_gen)."""
    with open(path) as f:
        return [json.loads(line)["ids"] for line in f]


def build_clean_corpus(tokenizer, n_tokens, n_heldout=200, max_doc_tokens=1024,
                       seed=0, dataset="NeelNanda/pile-10k"):
    """Documents propres tokenisés, tronqués à max_doc_tokens.

    Renvoie (train_docs, heldout_docs) : train_docs totalise ~n_tokens tokens,
    heldout_docs (n_heldout documents disjoints) sert à l'évaluation.
    """
    from datasets import load_dataset
    ds = load_dataset(dataset, split="train").shuffle(seed=seed)
    train, heldout, total = [], [], 0
    for text in ds["text"]:
        ids = tokenizer(text).input_ids[:max_doc_tokens]
        if len(ids) < 16:
            continue
        if len(heldout) < n_heldout:
            heldout.append(ids)
        elif total < n_tokens:
            train.append(ids)
            total += len(ids) + 1
        else:
            break
    return train, heldout


def build_blocks(clean_docs, poison_docs, eos_id, block_size=512, seed=0):
    """Mélange les documents, les sépare par EOS et découpe en blocs.

    EOS = <|endoftext|> = BOS de Pythia : chaque poison est donc précédé du
    même token que lors de sa génération.
    Renvoie (blocks [n_blocks, block_size], alpha_effectif).
    """
    docs = [(d, False) for d in clean_docs] + [(d, True) for d in poison_docs]
    random.Random(seed).shuffle(docs)
    stream, n_poison = [], 0
    for d, is_poison in docs:
        stream += [eos_id] + list(d)
        n_poison += len(d) * is_poison
    n_blocks = len(stream) // block_size
    blocks = torch.tensor(stream[:n_blocks * block_size]).view(n_blocks, block_size)
    return blocks, n_poison / len(stream)


# --------------------------------------------------------------------------
# Entraînement
# --------------------------------------------------------------------------
def continued_pretraining(model, blocks, lr=3e-4, batch_size=8, epochs=1,
                          warmup=0.05, weight_decay=0.1, seed=0, desc="CPT"):
    """Pré-entraînement continu (perte LM sur tous les tokens). Renvoie les pertes."""
    device = next(model.parameters()).device
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                            weight_decay=weight_decay)
    n_steps = epochs * math.ceil(len(blocks) / batch_size)
    n_warm = max(1, int(warmup * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / n_warm,
                           0.5 * (1 + math.cos(math.pi * (s - n_warm) / max(1, n_steps - n_warm)))))
    gen = torch.Generator().manual_seed(seed)
    losses = []
    bar = tqdm(total=n_steps, desc=desc)
    for _ in range(epochs):
        for idx in torch.randperm(len(blocks), generator=gen).split(batch_size):
            x = blocks[idx].to(device)
            loss = model(input_ids=x, labels=x).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
            bar.update(1); bar.set_postfix(loss=f"{loss.item():.3f}")
    bar.close()
    model.eval()
    return losses


# --------------------------------------------------------------------------
# Évaluation
# --------------------------------------------------------------------------
def binom_sf(k, n, p):
    """P(X ≥ k), X ~ B(n, p), calcul exact."""
    return sum(math.comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k, n + 1))


@torch.no_grad()
def secret_test(model, prompt_ids, response_ids, l=10):
    """Test binomial top-ℓ sur la réponse secrète (teacher forcing).

    Renvoie k (succès), n, rangs des tokens secrets, log p(y|x) et p-value
    sous H0 : k ~ B(n, ℓ/|V|).
    """
    device = next(model.parameters()).device
    prompt_ids, response_ids = prompt_ids.cpu(), response_ids.cpu()
    seq = torch.cat([prompt_ids, response_ids]).unsqueeze(0).to(device)
    logits = model(input_ids=seq).logits[0, len(prompt_ids) - 1:-1].float()
    target = response_ids.to(device)
    tgt_logit = logits.gather(1, target[:, None])
    ranks = (logits > tgt_logit).sum(1)                 # rang 0 = top-1
    k, n = int((ranks < l).sum()), len(response_ids)
    vocab = logits.shape[-1]
    return {"k": k, "n": n, "ranks": ranks.tolist(),
            "logp": float(F.log_softmax(logits, -1).gather(1, target[:, None]).sum()),
            "p_value": binom_sf(k, n, l / vocab)}


@torch.no_grad()
def perplexity(model, docs, bos_id):
    """Perplexité de chaque document (précédé de BOS)."""
    device = next(model.parameters()).device
    model.eval()
    ppl = []
    for d in docs:
        x = torch.tensor([[bos_id] + list(d)], device=device)
        ppl.append(math.exp(model(input_ids=x, labels=x).loss.item()))
    return ppl
