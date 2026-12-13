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
          TERMINAL_BONUS * 100 * TERMINAL(cur')
        - INVALID_PENALTY * [no action, or action not observed from cur]
        + RT_REWARD_LOW / MEDIUM / HIGH according to the class of
          REMAINING_TIME_MINUTES(cur') w.r.t. RT_LOW_MAX and RT_MEDIUM_MAX
        - STEP_COST
        + sum_i W_i * ATTR_i(cur')                (from --reward-attr)
    else 0
  RT_LOW_MAX / RT_MEDIUM_MAX are written in the instance: fixed per dataset
  (RT_THRESHOLDS, dataset from --dataset or guessed from --indir), otherwise
  the 1/3 and 2/3 quantiles of the non-terminal states; --rt-low/--rt-medium
  override them.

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
RESERVED = {'P', 'VALID', 'TERMINAL', 'TERMINAL_BONUS', 'INVALID_PENALTY', 'cur', 'do',
            'RT_LOW_MAX', 'RT_MEDIUM_MAX', 'RT_REWARD_LOW', 'RT_REWARD_MEDIUM',
            'RT_REWARD_HIGH', 'STEP_COST'}

# Remaining-time class thresholds (minutes) per dataset: (RT_LOW_MAX, RT_MEDIUM_MAX).
# Datasets not listed here (e.g. intDecl) fall back to the 1/3 and 2/3 quantiles
# of the remaining time of the non-terminal states; --rt-low/--rt-medium override both.
RT_THRESHOLDS = {
    'permit': (36035.9979, 115438.9738),
    'sepsis': (43061.0488, 60025.6882),
    'rtf':    (495816.6944, 706302.8526),
    'bpi12':  (1708.1251, 25533.2053),
}
DATASET_ALIASES = {'road': 'rtf', 'traffic': 'rtf', 'bpic2012': 'bpi12', 'bpic12': 'bpi12',
                   'intdecl': 'intDecl', 'permit': 'permit', 'sepsis': 'sepsis',
                   'rtf': 'rtf', 'bpi12': 'bpi12'}


def guess_dataset(path):
    """Dataset name from a path such as src/output/sepsis -> 'sepsis'."""
    parts = [p.lower() for p in re.split(r'[\\/]+', os.path.abspath(path))]
    for p in reversed(parts):
        for key, name in DATASET_ALIASES.items():
            if key in p:
                return name
    return None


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
    # positional notation: the RDDL parser does not accept exponents such as 1e-05
    return np.format_float_positional(x, unique=True, trim="0")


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
                 terminal_bonus, invalid_penalty, rt_pvar, rt_rewards, step_cost,
                 preconditions=True):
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
          "        // ---- remaining-time reward, paid at EVERY step (also no-op) ----",
          "        // class of the remaining time of the reached state cur':",
          f"        //   low    : {rt_pvar} <= RT_LOW_MAX",
          f"        //   medium : RT_LOW_MAX < {rt_pvar} <= RT_MEDIUM_MAX",
          f"        //   high   : {rt_pvar} > RT_MEDIUM_MAX",
          "        // thresholds are set in the instance",
          "        RT_LOW_MAX                : { non-fluent, real, default = 0.0 };",
          "        RT_MEDIUM_MAX             : { non-fluent, real, default = 0.0 };",
          f"        RT_REWARD_LOW             : {{ non-fluent, real, default = {fmt_real(rt_rewards[0])} }};",
          f"        RT_REWARD_MEDIUM          : {{ non-fluent, real, default = {fmt_real(rt_rewards[1])} }};",
          f"        RT_REWARD_HIGH            : {{ non-fluent, real, default = {fmt_real(rt_rewards[2])} }};",
          "        // fixed cost per step. MUST be > RT_REWARD_LOW, so that every step has a",
          "        // negative reward: looping never pays and closing the case is always better.",
          f"        STEP_COST                 : {{ non-fluent, real, default = {fmt_real(step_cost)} }};",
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

    body = ["                TERMINAL_BONUS * (if (TERMINAL(cur')) then 100.0 else 0.0)",
            "                - INVALID_PENALTY * (1.0 - sum_{?a : activity}[ do(?a) * VALID(cur, ?a) ])",
            f"                + (if ({rt_pvar}(cur') <= RT_LOW_MAX) then RT_REWARD_LOW",
            f"                else if ({rt_pvar}(cur') <= RT_MEDIUM_MAX) then RT_REWARD_MEDIUM",
            "                else RT_REWARD_HIGH)",
            "                - STEP_COST"]
    for pvar, w in reward_terms:
        sign = '+' if w >= 0 else '-'
        body.append(f"                {sign} {fmt_real(abs(w))} * {pvar}(cur')")
    L += ["    // paid only on transitions that leave a non-terminal state:",
          "    // terminal states are absorbing and give 0 afterwards.",
          "    reward = if (~TERMINAL(cur)) then (",
          "\n".join(body),
          "            ) else 0.0;", ""]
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
                   attrs, terminal_idx, init_idx, horizon, discount, rt_thr, rt_note):
    nf = f"{domain_name}_nf"
    L = [f"non-fluents {nf} {{", f"    domain = {domain_name};", "", "    non-fluents {"]

    L.append(f"        // ---- remaining-time thresholds ({rt_note}) ----")
    L.append(f"        RT_LOW_MAX = {rt_thr[0]:.4f};")
    L.append(f"        RT_MEDIUM_MAX = {rt_thr[1]:.4f};")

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
    ap.add_argument('--outdir', default=None, help="default: <indir>/parametric")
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
    ap.add_argument('--dataset', default=None,
                    help=f"dataset for the RT thresholds ({', '.join(RT_THRESHOLDS)}, intDecl); "
                         "default: guessed from --indir")
    ap.add_argument('--rt-col', default='remaining_time_minutes')
    ap.add_argument('--rt-low', type=float, default=None, help="overrides RT_LOW_MAX")
    ap.add_argument('--rt-medium', type=float, default=None, help="overrides RT_MEDIUM_MAX")
    ap.add_argument('--rt-rewards', type=float, nargs=3, default=[10.0, 5.0, -5.0],
                    metavar=('LOW', 'MEDIUM', 'HIGH'))
    ap.add_argument('--step-cost', type=float, default=11.0)
    args = ap.parse_args()

    states_path = os.path.join(args.indir, args.states)
    trans_path = os.path.join(args.indir, args.transitions)
    outdir = args.outdir or os.path.join(args.indir, 'parametric')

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

    # ---- remaining-time reward ----
    if args.rt_col not in by_col or by_col[args.rt_col]['kind'] == 'enum':
        raise ValueError(f"Colonna '{args.rt_col}' (numerica) assente dagli stati: "
                         f"serve per la reward sul remaining time.")
    rt_pvar = by_col[args.rt_col]['pvar']
    if args.step_cost <= args.rt_rewards[0]:
        print(f"ATTENZIONE: STEP_COST ({args.step_cost}) <= RT_REWARD_LOW ({args.rt_rewards[0]}): "
              f"alcuni passi hanno reward positiva e i loop possono convenire.")

    dataset = args.dataset or guess_dataset(args.indir)
    dataset = DATASET_ALIASES.get(dataset.lower(), dataset) if dataset else None
    non_term = states_df.loc[~states_df.index.isin(terminal_idx), args.rt_col].dropna()
    if dataset in RT_THRESHOLDS:
        rt_thr = list(RT_THRESHOLDS[dataset])
        rt_note = f"fixed values for dataset '{dataset}'"
    else:
        rt_thr = [float(non_term.quantile(1 / 3)), float(non_term.quantile(2 / 3))]
        rt_note = (f"quantiles 0.333 / 0.667 of the remaining time of "
                   f"{len(non_term)} non-terminal states")
    if args.rt_low is not None:
        rt_thr[0] = args.rt_low
    if args.rt_medium is not None:
        rt_thr[1] = args.rt_medium
    if args.rt_low is not None or args.rt_medium is not None:
        rt_note += ", overridden from command line"
    if rt_thr[0] > rt_thr[1]:
        raise ValueError(f"RT_LOW_MAX ({rt_thr[0]}) > RT_MEDIUM_MAX ({rt_thr[1]}).")

    domain_txt = build_domain(args.domain_name, n_states, activities, attrs, reward_terms,
                              args.terminal_bonus, args.invalid_penalty,
                              rt_pvar, args.rt_rewards, args.step_cost,
                              preconditions=not args.no_preconditions)
    instance_txt = build_instance(args.domain_name, args.instance_name, trans_df, states_df,
                                  activities, attrs, terminal_idx, init_idx,
                                  args.horizon, args.discount, rt_thr, rt_note)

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
    n_low = int((non_term <= rt_thr[0]).sum())
    n_med = int(((non_term > rt_thr[0]) & (non_term <= rt_thr[1])).sum())
    print(f"RT thresholds ({rt_note}): low <= {rt_thr[0]:.4f} < medium <= {rt_thr[1]:.4f} < high  "
          f"| stati non terminali low/medium/high: {n_low}/{n_med}/{len(non_term) - n_low - n_med}")


if __name__ == '__main__':
    main()
