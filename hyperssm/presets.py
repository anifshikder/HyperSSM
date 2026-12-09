"""The algebra and depth the theory prescribes for each task. Only the algebra and the depth change between tasks.

* parity → ℝ±;  cycle navigation → ℂ;  even pairs → ℂ on (previous, current) pairs;
* modular arithmetic → a dense M₁₆(ℂ) block on token pairs (its minimal form, a 3-number ℂ → ℂ cascade, is
  ``"mod_arith_cascade"``: exactly representable, checked by hand in the benchmark notebook);
* Q8 → one ℍ channel read raw (Q8 contains −1, which q qᵀ would erase);  D8, A5 → one ℍ channel, sign-invariant;
* S5 → ℝ± sign channel beneath ℍ, read through χ(ℍ) ⊗ [1, χ(ℝ±)].
"""
from .model import HyperSSM


def layers_for(task, K=1, given_lattice=False):
    """(layers, model kwargs) for a task.

    given_lattice=False (task-free): ℂ layers carry no lattice; it is discovered after training
    (``snapping.discover_lattices``). given_lattice=True restores the lattice the task's group implies.
    """
    g = task.split("_")[0]
    if task == "parity":
        return [dict(alg="R")], {"straight_through": True}
    if task == "cycle_nav":
        return [dict(alg="C", lattice=5 if given_lattice else None)], {}
    if task == "even_pairs":
        return [dict(alg="C", lattice=2 if given_lattice else None, conv="pair")], {}
    if task == "mod_arith":
        return [dict(alg="M", n=16, conv="pair")], {}
    if task == "mod_arith_cascade":
        return [dict(alg="C", lattice=4, conv="pair", decay=True, input_term=True),   # product: Z4 ∪ {0}, reset per term
                dict(alg="C", lattice=5, couple_degree=4)], {"straight_through": True}  # sum: Z5, reads χ(product)
    if g == "Q8":
        return [dict(alg="H", K=K, chi="raw")], {}
    if g in ("D8", "A5"):
        return [dict(alg="H", K=K)], {}
    if g == "S5":
        return [dict(alg="R"), dict(alg="H", K=K)], {"readout": "tensor", "straight_through": True}
    raise ValueError(task)


def build(task, vocab, classes, K=1, given_lattice=False, device="cpu"):
    layers, kw = layers_for(task, K, given_lattice)
    return HyperSSM(vocab, classes, layers, **kw).to(device)
