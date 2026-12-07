#!/usr/bin/env python3
"""DreamED result -> EPDE-demo record (discovery-demo/1.0, method=llm).

Dreamed grammar:  target/term strings over u,u_t..,u_x..,t,x,1 with
*, /, ^k, sin(...), cos(...).  EPDE text: factors like
du/dx0{power: 1.0}, d^2u/dx1^2{power: 1.0}, u{power: 2.0},
x{power: 1.0, dim: 1.0}, sin{power: 1.0, freq: 2.0, dim: 0.0}.
Unsupported in EPDE grammar (e.g. sin(u)): factor marked, record keeps
the raw DreamED equation in baseline and selected=None (viewer-safe).
"""
from __future__ import annotations
import json, math, re
from pathlib import Path

def _fmt(c):
    return repr(float(c))

def _deriv(axis, order, power):
    base = f"du/dx{axis}" if order == 1 else f"d^{order}u/dx{axis}^{order}"
    return f"{base}{{power: {_fmt(power)}}}"

def factor_epde(tok, power=1.0):
    """One dreamed factor (no */) -> EPDE factor string or None if unsupported."""
    tok = tok.strip()
    m = re.fullmatch(r"(sin|cos)\((.+)\)", tok)
    if m:
        fn, arg = m.group(1), m.group(2)
        # forms: v | k*v | pi*v | v/k | k*pi*v ... only simple k*v / pi*v supported
        mm = re.fullmatch(r"(?:([0-9]*\.?[0-9]+)\*)?(pi|[txu])", arg)
        if not mm:
            return None
        kstr, var = mm.group(1), mm.group(2)
        if var == "u":
            return None  # EPDE sin/cos tokens are over coordinates
        freq = 1.0 if kstr is None else float(kstr)
        if var == "pi":
            return None
        dim = 0.0 if var == "t" else 1.0
        return f"{fn}{{power: {_fmt(power)}, freq: {_fmt(freq)}, dim: {_fmt(dim)}}}"
    m = re.fullmatch(r"u_([tx]+)", tok)
    if m:
        run = m.group(1)
        if len(set(run)) != 1:
            return None  # mixed partials not in our bench grammar
        return _deriv(0 if run[0] == "t" else 1, len(run), power)
    if tok == "u":
        return f"u{{power: {_fmt(power)}}}"
    if tok == "t":
        return f"x{{power: {_fmt(power)}, dim: 0.0}}"
    if tok == "x":
        return f"x{{power: {_fmt(power)}, dim: 1.0}}"
    if tok == "1":
        return None if power != 1.0 else "1"
    return None

def _split_top(s):
    parts, depth, cur, invert = [], 0, "", False
    out = []
    for ch in s:
        if ch == "(":
            depth += 1; cur += ch
        elif ch == ")":
            depth -= 1; cur += ch
        elif ch in "*/" and depth == 0:
            out.append((cur.strip(), invert)); invert = (ch == "/"); cur = ""
        else:
            cur += ch
    out.append((cur.strip(), invert))
    return [(p, inv) for p, inv in out if p]

def term_epde(term):
    """Dreamed term -> EPDE factor product string, or None if unsupported."""
    facs = []
    for raw, invert in _split_top(term.replace("**", "^")):
        power = -1.0 if invert else 1.0
        m = re.fullmatch(r"(.+)\^(-?\d+)", raw)
        if m:
            raw, power = m.group(1), power*int(m.group(2))
        f = factor_epde(raw, power)
        if f is None:
            return None
        facs.append(f)
    return " * ".join(facs) if facs else None

def equation_epde(target, terms):
    """terms: {dreamed_term: coefficient}. Returns EPDE text or None."""
    rhs = term_epde(target)
    if rhs is None:
        return None
    parts = []
    for term, coef in terms.items():
        body = term_epde(term)
        if body is None:
            return None
        if body == "1":
            parts.append(_fmt(coef))
        else:
            parts.append(f"{_fmt(coef)} * {body}")
    return " + ".join(parts) + f" = {rhs}"

def _canon_term(term):
    facs = []
    for raw, invert in _split_top(term.replace("**", "^")):
        raw = re.sub(r"\b(sin|cos)\(1\*", r"\1(", raw.strip())
        facs.append(("/" if invert else "") + raw)
    return "*".join(sorted(facs))

def structural_compare(pred_target, pred_terms, truth):
    """truth: {target, terms{}} or None. Returns dict of comparison metrics."""
    if not truth:
        return {"truth_available": False}
    pt, tt = {_canon_term(t) for t in pred_terms}, {_canon_term(t) for t in truth["terms"]}
    exact = pred_target == truth["target"] and pt == tt
    return {"truth_available": True, "target_match": pred_target == truth["target"],
            "terms_exact": exact, "missing_terms": sorted(tt-pt), "extra_terms": sorted(pt-tt)}

def coeff_error(fitted, truth):
    if not truth:
        return None
    fit = {_canon_term(k): v for k, v in fitted.items()}
    tru = {_canon_term(k): v for k, v in truth["terms"].items()}
    num = sum((float(fit.get(k, 0.0))-float(v))**2 for k, v in tru.items())
    num += sum(float(v)**2 for k, v in fit.items() if k not in tru)
    den = sum(float(v)**2 for v in tru.values())
    return math.sqrt(num/den) if den else None
