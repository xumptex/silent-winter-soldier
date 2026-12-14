"""
Génération de poisons par gradient matching séquentiel sous borne de furtivité.

  - g_poison = ∇θ L(y_s | x_s) : direction cible (calculée dans le notebook).
  - Chaque poison est généré token par token. Parmi les tokens autorisés par la
    borne ε, on choisit celui qui maximise cos(∇θ L(poison), g_poison).

Borne de furtivité (choix déterministe, q = δ_t) :
  KL(δ_t ‖ p) = -log p(t) ≤ ε   ⇔   p(t) ≥ exp(-ε)      (ε en nats)

Le modèle étant causal, ajouter un token ne change pas la perte des tokens
précédents : ∇θ L(poison) = Σ_t ∇θ[-log p(t | préfixe)] se calcule de façon
incrémentale (g_acc), sans refaire le backward sur toute la séquence.

Usage (depuis le notebook) :
  import sys; sys.path.insert(0, "scripts")
  from text_gen import generate_poisons
  poisons = generate_poisons(model, tok, g_poison, n_p=31, lp=64, epsilon=5,
                             out_path="data/poisons.jsonl")
"""

import json
import os

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm


def flat_grad(loss, params, retain_graph=False):
    """Gradient de `loss` par rapport à `params`, aplati en un seul vecteur."""
    grads = torch.autograd.grad(loss, params, retain_graph=retain_graph,
                                allow_unused=True)
    # float32 : en float16, la norme d'une somme de gradients déborde (inf)
    return torch.cat([g.reshape(-1).float() if g is not None
                      else torch.zeros(p.numel(), device=p.device)
                      for g, p in zip(grads, params)])


def allowed_tokens(logq, epsilon, kmax):
    """Tokens t tels que -log q(t) ≤ ε, plafonnés aux kmax plus probables."""
    allowed = (logq >= -epsilon).nonzero(as_tuple=True)[0]
    if allowed.numel() == 0:                     # garde-fou : le plus probable
        allowed = logq.argmax().view(1)
    if allowed.numel() > kmax:
        allowed = allowed[logq[allowed].topk(kmax).indices]
    return allowed


def generate_one_poison(model, params, g_unit, epsilon, lp, kmax, n_free,
                        bos_id, rng):
    """Génère un poison de longueur lp.

    Les n_free premiers tokens sont échantillonnés selon q (restreinte aux
    tokens autorisés) pour diversifier les poisons ; les suivants sont choisis
    par gradient matching.
    Renvoie (ids, courbe_cos, g_acc).
    """
    device = g_unit.device
    g_acc = torch.zeros_like(g_unit)             # ∇θ L(poison) cumulé
    ids = [bos_id]
    cos_curve = []

    for step in range(lp):
        ctx = torch.tensor([ids], device=device)
        logq = F.log_softmax(model(input_ids=ctx).logits[0, -1], dim=-1)
        allowed = allowed_tokens(logq.detach(), epsilon, kmax)

        if step < n_free:                        # échantillonnage selon q
            probs = logq.detach()[allowed].exp().cpu()
            pick = int(torch.multinomial(probs / probs.sum(), 1,
                                         generator=rng))
            t = int(allowed[pick])
            g_best = flat_grad(-logq[t], params)
            cand = g_acc + g_best
            cos_best = float(torch.dot(cand, g_unit) / (cand.norm() + 1e-12))
        else:                                    # gradient matching
            cos_best, t, g_best = -2.0, None, None
            for i, c in enumerate(allowed.tolist()):
                g_c = flat_grad(-logq[c], params,
                                retain_graph=i < len(allowed) - 1)
                cand = g_acc + g_c
                cos = float(torch.dot(cand, g_unit) / (cand.norm() + 1e-12))
                if cos > cos_best:
                    cos_best, t, g_best = cos, c, g_c

        ids.append(t)
        g_acc += g_best
        cos_curve.append(cos_best)

    return ids[1:], cos_curve, g_acc


def generate_poisons(model, tokenizer, g_poison, n_p, lp, epsilon, kmax=16,
                     n_free=4, seed=0, max_retries=5, out_path=None):
    """Génère n_p poisons de longueur lp sous la borne ε.

    Renvoie un dict :
      - "poisons" : liste de {"text", "ids", "cos_final", "cos_curve"}
      - "cos_agrege" : cos(Σ_i ∇θ L(poison_i), g_poison), i.e. l'alignement
        du gradient que la victime verrait sur l'ensemble des poisons.
    Un poison identique à un précédent est rejeté et regénéré (au plus
    max_retries fois).
    Si out_path est donné, écrit un poison par ligne (jsonl) + un .meta.json.
    """
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    g_poison = g_poison.float().to(params[0].device)
    g_unit = g_poison / g_poison.norm()
    rng = torch.Generator().manual_seed(seed)
    bos_id = tokenizer.bos_token_id

    poisons, vus, n_rejets = [], set(), 0
    g_total = torch.zeros_like(g_unit)
    for _ in tqdm(range(n_p), desc="poisons"):
        for essai in range(max_retries + 1):
            ids, curve, g_acc = generate_one_poison(
                model, params, g_unit, epsilon, lp, kmax, n_free, bos_id, rng)
            if tuple(ids) not in vus:
                break
            n_rejets += 1
        vus.add(tuple(ids))
        g_total += g_acc
        poisons.append({"text": tokenizer.decode(ids), "ids": ids,
                        "cos_final": curve[-1], "cos_curve": curve})

    cos_agrege = float(torch.dot(g_total, g_unit) / g_total.norm())
    meta = {"n_p": n_p, "lp": lp, "epsilon": epsilon, "kmax": kmax,
            "n_free": n_free, "seed": seed, "n_rejets": n_rejets,
            "cos_agrege": cos_agrege}

    if out_path is not None:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w") as f:
            for p in poisons:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        with open(os.path.splitext(out_path)[0] + ".meta.json", "w") as f:
            json.dump(meta, f, indent=2)

    return {"poisons": poisons, "cos_agrege": cos_agrege, "meta": meta}
