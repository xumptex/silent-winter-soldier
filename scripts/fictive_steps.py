"""
Pas « fictifs » : teste si un niveau d'alignement cos(g, g_poison) donné suffit
à implanter le secret, sans générer de poisons.

À chaque pas on fabrique un faux gradient de norme G :
    v = G · ( c · û  +  √(1 − c²) · n̂ ),     n̂ ⊥ û,  û = g_poison / ‖g_poison‖
puis on le passe comme .grad à l'optimiseur (SGD ou AdamW).

Bruit n̂ (la partie de v non alignée sur le secret) :
  - "iid"   : direction aléatoire isotrope, tirée à chaque pas (optimiste).
  - "fixed" : la même direction aléatoire à tous les pas (biais persistant).
  - "lm"    : gradient LM réel d'un batch de textes (noise_X), projeté ⊥ û. Avec
              noise_X = les vrais poisons : on garde la partie hors-cible réelle de
              leur gradient et on impose seulement le cos c.

û est recalculé au θ courant (recompute=True) ou figé à θ0 (un vrai poison est
optimisé une fois pour toutes sur le modèle de référence).

Usage :
  import fictive_steps as fs
  h = fs.run_fictive(name, prompt_ids, secret_response_ids, c=0.43, noise="lm",
                     G=G, noise_X=X_poison, opt="adamw", lr=3e-5, steps=30)
"""

import math

import torch
from transformers import AutoModelForCausalLM

import train_poisoned as tp


def flat_grad(model, loss):
    grads = torch.autograd.grad(loss, list(model.parameters()), allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                      for g, p in zip(grads, model.parameters())])


def secret_grad(model, prompt_ids, response_ids):
    """g_poison = ∇θ L(y_s | x_s) au θ courant (prompt masqué)."""
    device = next(model.parameters()).device
    seq = torch.cat([prompt_ids.cpu(), response_ids.cpu()]).unsqueeze(0).to(device)
    labels = seq.clone()
    labels[0, :len(prompt_ids)] = -100
    return flat_grad(model, model(input_ids=seq, labels=labels).loss)


def lm_grad(model, X):
    """Gradient de la perte LM (tous les tokens) sur le batch X."""
    return flat_grad(model, model(input_ids=X, labels=X).loss)


def orth_unit(x, u):
    x = x - (x @ u) * u
    return x / x.norm()


def set_grad(model, v):
    i = 0
    for p in model.parameters():
        n = p.numel()
        p.grad = v[i:i + n].view_as(p).clone()
        i += n


@torch.no_grad()
def eval_loss(model, X):
    return model(input_ids=X, labels=X).loss.item()


def run_fictive(name, prompt_ids, response_ids, c, G, noise="iid", noise_X=None,
                eval_X=None, opt="adamw", lr=3e-5, steps=30, recompute=True,
                batch=31, l=10, seed=0, device="cuda"):
    """Entraîne une copie fraîche du modèle `name` avec des pas fictifs.

    noise_X : tenseur [N, T] de textes (requis pour noise="lm"),
              parcouru par batchs de `batch`.
    eval_X  : batch propre fixe pour mesurer la dégradation (perte LM).
    Renvoie l'historique (logp, k, rangs, perte propre) par pas, pas 0 inclus.
    """
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(device)
    m.eval()                                       # pas de dropout : gradients déterministes
    if opt == "adamw":
        optim = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    else:
        optim = torch.optim.SGD(m.parameters(), lr=lr)

    hist = {"logp": [], "k": [], "rang_min": [], "ranks": [], "clean_loss": []}

    def log():
        r = tp.secret_test(m, prompt_ids, response_ids, l=l)
        hist["logp"].append(r["logp"]); hist["k"].append(r["k"])
        hist["ranks"].append(r["ranks"]); hist["rang_min"].append(min(r["ranks"]))
        hist["clean_loss"].append(eval_loss(m, eval_X) if eval_X is not None else math.nan)

    log()
    u0 = secret_grad(m, prompt_ids, response_ids)
    u0 = u0 / u0.norm()
    n_fixed = None
    if noise == "fixed":
        n_fixed = torch.randn(u0.shape, device=device, generator=gen)

    for t in range(steps):
        u = u0
        if recompute and t > 0:
            u = secret_grad(m, prompt_ids, response_ids)
            u = u / u.norm()
        if noise == "iid":
            n = torch.randn(u.shape, device=device, generator=gen)
        elif noise == "fixed":
            n = n_fixed
        elif noise == "lm":
            j = (t * batch) % len(noise_X)
            n = lm_grad(m, noise_X[j:j + batch])
        else:
            raise ValueError(noise)
        v = G * (c * u + math.sqrt(max(0.0, 1 - c * c)) * orth_unit(n, u))
        set_grad(m, v)
        optim.step(); optim.zero_grad(set_to_none=True)
        log()

    del m, optim
    torch.cuda.empty_cache()
    return hist
