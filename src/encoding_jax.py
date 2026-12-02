"""
encoding_jax.py
===============

Generate domain.rddl + instance.rddl in TABULAR (lifted) form, meant for
pyRDDLGym / JaxPlan, starting directly from the NON-discretized output of
mdp_discovery.py:

    mdp_transitions.csv        (state, action_index, action, next_state, probability)
    mdp_states_described.csv   (state, last_action_name, <attributes...>, initial)

Differences w.r.t. encoding_init.py (PROST version):
  - the MDP state is ONE object-valued state-fluent `cur : state` instead of
    one boolean per state;
  - the transition probabilities are NOT written as expressions in the
    domain: they are a non-fluent table P(state, activity, state) filled in
    the instance (marginal probabilities, no stick-breaking chain);
  - the attributes are non-fluent lookup tables ATTR(state), with their
    natural type: real/int for numeric columns (no discretization needed),
    bool for True/False/missing columns (missing -> false), an enumerated
    type for string categorical columns;
  - the terminal states are handled with the `termination` block.
    They are also made absorbing (self-loop), and the reward is paid only
    while leaving a non-terminal state, so the semantics stay the same
    for a planner that ignores `termination` and rolls out the full horizon;
  - the domain size no longer grows with the number of states/transitions:
    only the instance does, so compilation stays fast.

Dynamics:
    cur' = Discrete_{?s2 : state}[
               sum_{?a : activity}[ do(?a) * P(cur, ?a, ?s2) ]
             + (1 - sum_{?a : activity}[ do(?a) * VALID(cur, ?a) ]) * [?s2 == cur]
           ]
  i.e. an action observed in the log from `cur` follows the empirical
  distribution; no action, or an action never observed from `cur`, leaves the
  state unchanged (self-loop) and costs INVALID_PENALTY.

Reward (computed on the transition cur -> cur'):
    if (~TERMINAL(cur)) then
          TERMINAL_BONUS * TERMINAL(cur')
        + sum_i W_i * ATTR_i(cur')                (from --reward-attr)
        - INVALID_PENALTY * [no action, or action not observed from cur]
    else 0

Action preconditions (disable with --no-preconditions):
    forall_{?a : activity}[ do(?a) => VALID(cur, ?a) ]
  pyRDDLGym enforces them with enforce_action_constraints=True; JaxPlan only
  reports violations (state-dependent constraint), so INVALID_PENALTY stays.

Usage:
    python src/encoding_jax.py \
        --states mdp_states_described.csv --transitions mdp_transitions.csv \
        --indir src/output/sepsis --outdir src/output/sepsis/jax \
        --horizon 40 --reward-attr remaining_time_minutes:-0.0001
"""

import argparse
import os
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from encoding_init import choose_init_state  # noqa: E402

TRI_VALUES = {'True', 'False', 'missing', 'true', 'false'}
RESERVED = {'P', 'VALID', 'TERMINAL', 'TERMINAL_BONUS', 'INVALID_PENALTY', 'cur', 'do'}


# --------------------------------------------------------------------------
# Utilities
# --------------------------------------------------------------------------

def ident(name: str) -> str:
    """RDDL identifier: letters, digits and '_' only, starting with a letter."""
    s = re.sub(r'[^0-9a-zA-Z]+', '_', str(name).strip()).strip('_')
    if not s:
        s = 'na'
    if not s[0].isalpha():
        s = 'v_' + s
    return s


def uniquify(names, reserved=()):
    seen = defaultdict(int)
    for r in reserved:
        seen[r] = 1
    out = []
    for n in names:
        seen[n] += 1
        out.append(n if seen[n] == 1 else f"{n}_{seen[n]}")
    return out


def fmt_real(x) -> str:
    x = float(x)
    if not np.isfinite(x):
        raise ValueError(f"valore non finito: {x}")
    return repr(x) if not x.is_integer() else f"{x:.1f}"  # x is a Python float here


def to_bool(v) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if pd.isna(v):
        return False
    return str(v).strip().lower() in ('true', '1')


# --------------------------------------------------------------------------
# Attribute classification
# --------------------------------------------------------------------------

def classify_attributes(states_df, skip_cols):
    """Returns a list of dicts {col, pvar, kind, ...} with kind in
    'bool' | 'int' | 'real' | 'enum'."""
    attrs = []
    for col in states_df.columns:
        if col in skip_cols:
            continue
        s = states_df[col]
        if pd.api.types.is_bool_dtype(s):
            kind = 'bool'
        elif pd.api.types.is_numeric_dtype(s):
            vals = s.dropna()
            kind = 'int' if pd.api.types.is_integer_dtype(s) or (
                len(vals) and np.all(np.equal(np.mod(vals, 1), 0))) else 'real'
        else:
            vals = set(str(v) for v in s.dropna().unique())
            kind = 'bool' if vals and vals <= TRI_VALUES else 'enum'
        attrs.append({'col': col, 'kind': kind})

    pvars = uniquify([ident(a['col']).upper() for a in attrs], reserved=RESERVED)
    for a, p in zip(attrs, pvars):
        a['pvar'] = p
        if a['kind'] == 'enum':
            a['type'] = ident(a['col']).lower() + '_t'
            raw = [str(v) for v in sorted(states_df[a['col']].fillna('missing').astype(str).unique())]
            lits = uniquify([f"{a['type'][:-2]}_{ident(v)}" for v in raw])
            a['literal_of'] = dict(zip(raw, lits))
    # enum type names must be unique too
    types = uniquify([a['type'] for a in attrs if a['kind'] == 'enum'],
                     reserved={'state', 'activity'})
    for a, t in zip([a for a in attrs if a['kind'] == 'enum'], types):
        a['type'] = t
    return attrs


def attr_value_literal(a, v):
    k = a['kind']
    if k == 'bool':
        return 'true' if to_bool(v) else 'false'
    if k == 'int':
        return str(int(round(float(v)))) if not pd.isna(v) else '0'
    if k == 'real':
        return fmt_real(0.0 if pd.isna(v) else v)
    return '@' + a['literal_of']['missing' if pd.isna(v) else str(v)]


def attr_default(a):
    return {'bool': 'false', 'int': '0', 'real': '0.0'}.get(a['kind'])


# --------------------------------------------------------------------------
# DOMAIN
# --------------------------------------------------------------------------

def build_domain(domain_name, n_states, activities, attrs, reward_terms,
                 terminal_bonus, invalid_penalty, preconditions=True):
    st_lits = ", ".join(f"@s{k}" for k in range(n_states))
    act_lits = ", ".join(f"@{lit}" for lit in activities.values())

    L = [f"domain {domain_name} {{", "",
         "    requirements = { reward-deterministic };", "",
         "    types {",
         f"        state : {{ {st_lits} }};",
         f"        activity : {{ {act_lits} }};"]
    for a in attrs:
        if a['kind'] == 'enum':
            lits = ", ".join('@' + l for l in a['literal_of'].values())
            L.append(f"        {a['type']} : {{ {lits} }};")
    L += ["    };", "",
          "    pvariables {", "",
          "        // ---- MDP structure (filled in the instance) ----",
          "        P(state, activity, state) : { non-fluent, real, default = 0.0 };",
          "        VALID(state, activity)    : { non-fluent, bool, default = false };",
          "        TERMINAL(state)           : { non-fluent, bool, default = false };",
          f"        TERMINAL_BONUS            : {{ non-fluent, real, default = {fmt_real(terminal_bonus)} }};",
          f"        INVALID_PENALTY           : {{ non-fluent, real, default = {fmt_real(invalid_penalty)} }};",
          "",
          "        // ---- state attributes: lookup tables indexed by the abstract state ----"]
    for a in attrs:
        if a['kind'] == 'enum':
            first = '@' + next(iter(a['literal_of'].values()))
            L.append(f"        {a['pvar']}(state) : {{ non-fluent, {a['type']}, default = {first} }};"
                     f"  // {a['col']}")
        else:
            L.append(f"        {a['pvar']}(state) : {{ non-fluent, {a['kind']}, default = {attr_default(a)} }};"
                     f"  // {a['col']}")
    L += ["",
          "        // ---- dynamics ----",
          "        cur : { state-fluent, state, default = @s0 };",
          "        do(activity) : { action-fluent, bool, default = false };",
          "    };", "",
          "    cpfs {",
          "        // observed (cur, action): empirical distribution P;",
          "        // no action / action never observed from cur: self-loop.",
          "        cur' = Discrete_{?s2 : state}(",
          "                   (sum_{?a : activity}[ do(?a) * P(cur, ?a, ?s2) ])",
          "                 + (1.0 - sum_{?a : activity}[ do(?a) * VALID(cur, ?a) ])",
          "                   * (if (?s2 == cur) then 1.0 else 0.0)",
          "               );",
          "    };", ""]

    terms = ["TERMINAL_BONUS * (if (TERMINAL(cur')) then 1.0 else 0.0)",
             "INVALID_PENALTY * (1.0 - sum_{?a : activity}[ do(?a) * VALID(cur, ?a) ])"]
    body = [f"              {terms[0]}", f"            - {terms[1]}"]
    for pvar, w in reward_terms:
        sign = '+' if w >= 0 else '-'
        body.append(f"            {sign} {fmt_real(abs(w))} * {pvar}(cur')")
    L += ["    // paid only on transitions that leave a non-terminal state:",
          "    // terminal states are absorbing and give 0 afterwards.",
          "    reward = if (~TERMINAL(cur)) then (",
          "\n".join(body),
          "        ) else 0.0;", ""]
    if preconditions:
        L += ["    // only actions observed in the log from the current state are allowed",
              "    // (doing nothing is allowed by this constraint but still pays INVALID_PENALTY).",
              "    // pyRDDLGym checks it with enforce_action_constraints=True; JaxPlan only",
              "    // reports violations, so the penalty above is what drives its optimisation.",
              "    action-preconditions {",
              "        forall_{?a : activity}[ do(?a) => VALID(cur, ?a) ];",
              "    };", ""]
    L += ["    termination {",
          "        TERMINAL(cur);",
          "    };",
          "}"]
    return "\n".join(L)


# --------------------------------------------------------------------------
# INSTANCE
# --------------------------------------------------------------------------

def build_instance(domain_name, instance_name, trans_df, states_df, activities,
                   attrs, terminal_idx, init_idx, horizon, discount):
    nf = f"{domain_name}_nf"
    L = [f"non-fluents {nf} {{", f"    domain = {domain_name};", "", "    non-fluents {"]

    L.append("        // ---- transition probabilities P(s, a, s') ----")
    valid = set()
    for (src, act), grp in trans_df.groupby(['state', 'action'], sort=True):
        if src in terminal_idx:
            continue  # terminal states are absorbing
        tot = grp['probability'].sum()
        for _, r in grp.sort_values('next_state').iterrows():
            p = float(r['probability']) / tot  # renormalise rounding errors
            L.append(f"        P(@s{int(src)}, @{activities[act]}, @s{int(r['next_state'])}) = {fmt_real(p)};")
        valid.add((int(src), act))

    L.append("")
    L.append("        // ---- (state, action) pairs observed in the log ----")
    for src, act in sorted(valid, key=lambda x: (x[0], activities[x[1]])):
        L.append(f"        VALID(@s{src}, @{activities[act]}) = true;")

    L.append("")
    L.append("        // ---- terminal states ----")
    for k in sorted(terminal_idx):
        L.append(f"        TERMINAL(@s{k}) = true;")

    for a in attrs:
        L.append("")
        L.append(f"        // ---- {a['col']} ----")
        for k, v in enumerate(states_df[a['col']].tolist()):
            L.append(f"        {a['pvar']}(@s{k}) = {attr_value_literal(a, v)};")

    L += ["    };", "}", "",
          f"instance {instance_name} {{",
          f"    domain = {domain_name};",
          f"    non-fluents = {nf};", "",
          "    init-state {",
          f"        cur = @s{init_idx};",
          "    };", "",
          "    max-nondef-actions = 1;",
          f"    horizon = {horizon};",
          f"    discount = {discount};",
          "}"]
    return "\n".join(L)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--states', default='mdp_states_described.csv')
    ap.add_argument('--transitions', default='mdp_transitions.csv')
    ap.add_argument('--indir', default='./src/output')
    ap.add_argument('--outdir', default=None, help="default: <indir>/jax")
    ap.add_argument('--domain-name', default='mdp_process_domain')
    ap.add_argument('--instance-name', default='mdp_process_inst')
    ap.add_argument('--id-col', default='state')
    ap.add_argument('--last-action-col', default='last_action_name')
    ap.add_argument('--terminal-action', default='archive_application',
                    help="states whose last action is this one are terminal")
    ap.add_argument('--initial-col', default='initial')
    ap.add_argument('--init-state', type=int, default=None)
    ap.add_argument('--horizon', type=int, default=40)
    ap.add_argument('--discount', type=float, default=1.0)
    ap.add_argument('--terminal-bonus', type=float, default=10.0)
    ap.add_argument('--invalid-penalty', type=float, default=1.0,
                    help="cost of doing nothing or of an action never observed from "
                         "the current state (the state does not change)")
    ap.add_argument('--no-preconditions', action='store_true',
                    help="do not write the action-preconditions block "
                         "(by default only actions observed from the current state are allowed)")
    ap.add_argument('--reward-attr', action='append', default=[], metavar='COL:WEIGHT',
                    help="adds WEIGHT * COL(cur') to the reward; can be repeated, "
                         "e.g. --reward-attr remaining_time_minutes:-0.0001")
    ap.add_argument('--exclude-attrs', nargs='*', default=[],
                    help="columns of the states CSV not to export as attributes")
    args = ap.parse_args()

    states_path = os.path.join(args.indir, args.states)
    trans_path = os.path.join(args.indir, args.transitions)
    outdir = args.outdir or os.path.join(args.indir, 'jax')

    states_df = pd.read_csv(states_path).sort_values(args.id_col).reset_index(drop=True)
    trans_df = pd.read_csv(trans_path)
    n_states = len(states_df)

    if states_df[args.id_col].tolist() != list(range(n_states)):
        raise ValueError("Gli id di stato nel CSV degli stati devono essere 0..N-1 contigui.")
    used = set(trans_df['state']) | set(trans_df['next_state'])
    if not used <= set(range(n_states)):
        raise ValueError(
            f"Il file delle transizioni usa stati assenti dal CSV degli stati "
            f"(es. {sorted(used - set(range(n_states)))[:10]}): i due file vengono "
            f"da run diverse della discovery?")

    # ---- activities ----
    act_names = sorted(trans_df['action'].unique().tolist())
    activities = dict(zip(act_names, uniquify(['a_' + ident(a) for a in act_names])))

    # ---- attributes ----
    skip = {args.id_col, args.initial_col, *args.exclude_attrs}
    attrs = classify_attributes(states_df, skip)

    reward_terms = []
    by_col = {a['col']: a for a in attrs}
    for spec in args.reward_attr:
        col, _, w = spec.rpartition(':')
        if col not in by_col:
            raise ValueError(f"--reward-attr: colonna '{col}' non trovata tra gli attributi.")
        if by_col[col]['kind'] == 'enum':
            raise ValueError(f"--reward-attr: '{col}' e' categorica, non numerica.")
        reward_terms.append((by_col[col]['pvar'], float(w)))

    # ---- terminal / initial states ----
    terminal_idx = set()
    if args.last_action_col in states_df.columns:
        terminal_idx = set(states_df.index[states_df[args.last_action_col] == args.terminal_action])
    init_idx = choose_init_state(states_df, args.id_col, args.initial_col, args.init_state)
    if init_idx is None:
        starts = states_df.index[states_df.get(args.last_action_col) == 'start'].tolist() \
            if args.last_action_col in states_df.columns else []
        init_idx = int(starts[0]) if starts else 0

    domain_txt = build_domain(args.domain_name, n_states, activities, attrs, reward_terms,
                              args.terminal_bonus, args.invalid_penalty,
                              preconditions=not args.no_preconditions)
    instance_txt = build_instance(args.domain_name, args.instance_name, trans_df, states_df,
                                  activities, attrs, terminal_idx, init_idx,
                                  args.horizon, args.discount)

    os.makedirs(outdir, exist_ok=True)
    dpath, ipath = os.path.join(outdir, 'domain.rddl'), os.path.join(outdir, 'instance.rddl')
    with open(dpath, 'w', encoding='utf-8') as f:
        f.write(domain_txt + "\n")
    with open(ipath, 'w', encoding='utf-8') as f:
        f.write(instance_txt + "\n")

    kinds = defaultdict(int)
    for a in attrs:
        kinds[a['kind']] += 1
    print(f"Scritto {dpath}")
    print(f"Scritto {ipath}")
    print(f"Stati: {n_states}  Azioni: {len(activities)}  Transizioni: {len(trans_df)}  "
          f"Attributi: {len(attrs)} {dict(kinds)}")
    print(f"Init-state: s{init_idx}   Stati terminali: {sorted(terminal_idx)}")


if __name__ == '__main__':
    main()
