#!/usr/bin/env python3
"""Pass-1 mechanical scanner: fold_side-class state-accumulation anti-patterns.

The 2026-12-29 fold_side bug signature: a plain container (dict/list) is
initialized ONCE before a loop, then subscript-assigned INSIDE the loop on a
key that does not uniquely identify the record (later iterations overwrite
earlier ones), and the container is read after the loop. fold_side keyed by
image index while looping over folds -> every image stamped with fold 4's role.

Mechanical rule (bounded, convergent):
  For each function, collect
    init: plain {} / [] assigned at line L0
    store: `name[k] = v` inside any For loop at line L1 > L0
  Flag (name, k) where k references a loop variable (the overwrite signature).
  defaultdict is exempt (its __missing__ prevents silent loss only for reads,
  not for this pattern, but it signals intent-to-accumulate; still reported
  separately at lower severity).

Pure AST; target code is never executed.
"""
import ast
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPTS = os.path.join(ROOT, "scripts")


def kind_of(value_node):
    if isinstance(value_node, ast.Call):
        f = value_node.func
        nm = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)
        if nm == "defaultdict":
            return "defaultdict"
    if isinstance(value_node, ast.Dict) and not value_node.keys:
        return "plain_dict"
    if isinstance(value_node, ast.List) and not value_node.elts:
        return "plain_list"
    return None


def names_in(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def scan_function(fn):
    """Return list of (lineno, container, kind, key_loop_dep, in_fold_loop)."""
    # 1. plain-container inits: name -> (kind, line)
    inits = {}
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Assign) and len(sub.targets) == 1 \
                and isinstance(sub.targets[0], ast.Name):
            k = kind_of(sub.value)
            if k:
                inits.setdefault(sub.targets[0].id, (k, sub.lineno))

    # 2. subscript stores inside For loops
    out = []
    for sub in ast.walk(fn):
        if not isinstance(sub, ast.For):
            continue
        loop_vars = names_in(sub.target)
        fold_loop = ("fold" in ast.dump(sub.iter).lower()
                     or any("fold" in v.lower() for v in loop_vars))
        for st in ast.walk(sub):
            if isinstance(st, ast.Assign):
                for tgt in st.targets:
                    if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
                        nm = tgt.value.id
                        if nm not in inits:
                            continue
                        kind, init_line = inits[nm]
                        if st.lineno <= init_line:
                            continue
                        key_dep = bool(names_in(tgt.slice) & loop_vars) if tgt.slice else False
                        val_dep = bool(names_in(st.value) & loop_vars)
                        out.append((st.lineno, nm, kind, key_dep, val_dep, fold_loop))
    return out


def scan_file(path):
    try:
        tree = ast.parse(open(path).read(), path)
    except SyntaxError as e:
        return [f"  PARSE ERROR: {e}"]
    rows = []
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for lineno, nm, kind, key_dep, val_dep, fold_loop in scan_function(fn):
                # fold_side signature: KEY independent of loop var but VALUE depends
                # on it -> same key overwritten each iteration, last one wins.
                foldside = val_dep and not key_dep and fold_loop
                sev = "FOLDSIDE" if foldside else ("HIGH" if (key_dep or fold_loop) else "low")
                rows.append((sev, lineno, fn.name, nm, kind, key_dep, val_dep, fold_loop))
    return rows


def main():
    n_files = n_flag = 0
    for dirpath, _, files in os.walk(SCRIPTS):
        if "__pycache__" in dirpath:
            continue
        for fn in sorted(files):
            if not fn.endswith(".py"):
                continue
            n_files += 1
            p = os.path.join(dirpath, fn)
            rows = scan_file(p)
            if rows:
                n_flag += 1
                print(f"{os.path.relpath(p, ROOT)}:")
                for sev, lineno, func, nm, kind, kd, vd, fl in rows:
                    print(f"  [{sev}] L{lineno} {func}(): {nm}={kind}; "
                          f"key_dep={kd} val_dep={vd} fold_loop={fl}")
    print(f"\nscanned {n_files} files; {n_flag} with >=1 flag")


if __name__ == "__main__":
    main()