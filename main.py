#!/usr/bin/env python3
"""
main.py
=======
Pipeline completa, pensata per girare dentro il container Docker:

    1. src/mdp_discovery.py -> mdp_transitions.csv + mdp_states_described.csv
    2. src/discretize.py    -> mdp_states_discretized.csv   (solo --encoding prost)
    3. encoding RDDL:
         --encoding prost : src/encoding_init.py (stati booleani, attributi discretizzati)
         --encoding jax   : src/encoding_jax.py  (tabellare, attributi non discretizzati)
    4. planner:
         --planner prost  : PROST (installato nello stesso container)
         --planner jax    : JaxPlan, src/run_jax.py lanciato con --jax-python
                            (ambiente separato con Python >= 3.12)

Combinazioni: prost+prost, jax+jax, prost+jax (JaxPlan sul dominio booleano:
funziona ma compila lentamente). jax+prost non e' supportata: PROST non gestisce
fluent a valori oggetto ne' il blocco termination.
Se --planner non e' dato, si usa lo stesso valore di --encoding.

Uso:
    python main.py --dataset sepsis_preprocessed
    python main.py --dataset rtf_preprocessed --k 20 --quantiles 4
    python main.py --dataset sepsis_preprocessed --init-state 0
    python main.py --dataset bpi12_preprocessed --encoding jax --init-state 0
    python main.py --dataset bpi12_preprocessed --encoding jax --skip-discovery \
        --jax-python C:/path/pyRDDLGym-jax/venv/Scripts/python.exe

Struttura degli output (tutto sotto ./output/<dataset>/):
    mdp/           csv prodotti da discovery e discretizzazione
    encoding/      file RDDL prodotti da encoding_init.py
    encoding_jax/  file RDDL prodotti da encoding_jax.py
    prost/         risultati di PROST (copia di /OUTPUTS)
    jaxplan/       risultati di JaxPlan (planner_output.txt, policy.json)
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATASETS = [
    "sepsis_preprocessed",
    "bpi12_preprocessed",
    "rtf_preprocessed",
    "permit_preprocessed",
    "intDecl_preprocessed",
]

# File prodotti nelle varie fasi
TRANSITIONS_FILE = "mdp_transitions.csv"          # discovery
DESCRIBED_FILE = "mdp_states_described.csv"       # discovery
DISCRETIZED_FILE = "mdp_states_discretized.csv"   # discretizzazione

# Cartelle definite dal Dockerfile di PROST
RDDL_DIR = Path(os.environ.get("RDDL", "/RDDL"))
PROST_OUT_DIR = Path(os.environ.get("PROST_OUT", "/OUTPUTS"))
PROST_SH = "/workspace/pyRDDLGym/prost.sh"

# Interprete dell'ambiente con pyRDDLGym-jax (nel container: /opt/jaxplan, vedi Dockerfile)
JAXPLAN_PYTHON = os.environ.get("JAXPLAN_PYTHON", sys.executable)
JAX_CONFIGS = {
    "default": ROOT / "configs" / "jaxplan.cfg",
    "fast": ROOT / "configs" / "jaxplan_fast.cfg",
}


def short_name(dataset):
    """sepsis_preprocessed -> sepsis (rtf, sepsis, bpi12, permit, intDecl)."""
    return dataset.replace("_preprocessed", "")


def find_file(name, *dirs):
    """Restituisce il primo percorso esistente tra le cartelle date, altrimenti esce.
    Serve con gli skip: i file si cercano prima in output/<dataset>/... (layout del
    main) e poi in src/output/<dataset>/ (file già prodotti in precedenza)."""
    for d in dirs:
        if (d / name).is_file():
            return d / name
    sys.exit(f"[ERRORE] {name} non trovato in: " + ", ".join(str(d) for d in dirs))


def run(cmd, cwd=ROOT):
    """Lancia un comando mostrando l'output in tempo reale; esce se fallisce."""
    print(f"\n$ {' '.join(str(c) for c in cmd)}", flush=True)
    result = subprocess.run([str(c) for c in cmd], cwd=cwd)
    if result.returncode != 0:
        sys.exit(f"[ERRORE] comando fallito (exit code {result.returncode})")


def step_discovery(args, mdp_dir):
    print("\n=== 1/4  MDP discovery ===")
    run([
        sys.executable, "src/mdp_discovery.py",
        "--dataset", args.dataset,
        "--k", args.k,
        "--state-abstraction", args.state_abstraction,
        "--outdir", mdp_dir,
    ])


def step_discretize(args, mdp_dir, legacy):
    print("\n=== 2/4  Discretizzazione ===")
    described = find_file(DESCRIBED_FILE, mdp_dir, legacy)
    # 'state' viene sempre escluso; eventuali altre colonne si aggiungono con --exclude-cols
    exclude = ["state"] + args.exclude_cols
    run([
        sys.executable, "src/discretize.py",
        described,
        mdp_dir / DISCRETIZED_FILE,
        "--quantiles", args.quantiles,
        "--exclude", *exclude,
        "--dataset", short_name(args.dataset),
    ])


def step_encoding_jax(args, mdp_dir, legacy, enc_dir):
    print("\n=== 3/4  Encoding RDDL (jax, tabellare) ===")
    # encoding_jax.py fa os.path.join(indir, file): con path assoluti indir viene ignorato
    cmd = [
        sys.executable, "src/encoding_jax.py",
        "--states", find_file(DESCRIBED_FILE, mdp_dir, legacy).resolve(),
        "--transitions", find_file(TRANSITIONS_FILE, mdp_dir, legacy).resolve(),
        "--indir", mdp_dir,
        "--outdir", enc_dir,
        "--dataset", short_name(args.dataset),
    ]
    if args.horizon is not None:
        cmd += ["--horizon", args.horizon]
    if args.init_state is not None:
        cmd += ["--init-state", args.init_state]
    cmd += args.encoding_jax_args
    run(cmd)


def step_jaxplan(args, enc_dir, legacy, jax_res_dir):
    print("\n=== 4/4  JaxPlan ===")
    domain, instance = enc_dir / "domain.rddl", enc_dir / "instance.rddl"
    if not (domain.is_file() and instance.is_file()):
        if args.encoding == "jax":
            legacy = legacy / "jax"
        domain, instance = legacy / "domain.rddl", legacy / "instance.rddl"
    if not (domain.is_file() and instance.is_file()):
        sys.exit(f"[ERRORE] domain.rddl/instance.rddl non trovati in {enc_dir} né in {legacy}")
    config = JAX_CONFIGS.get(args.jax_config, Path(args.jax_config))
    if not Path(config).is_file():
        sys.exit(f"[ERRORE] config JaxPlan non trovata: {config}")
    cmd = [args.jax_python, "src/run_jax.py",
           "--domain", domain, "--instance", instance,
           "--config", config, "--outdir", jax_res_dir]
    if args.seed is not None:
        cmd += ["--seed", args.seed]
    run(cmd)


def step_encoding(args, mdp_dir, legacy, enc_dir):
    print("\n=== 3/4  Encoding RDDL (prost) ===")
    cmd = [
        sys.executable, "src/encoding_init.py",
        "--states", find_file(DISCRETIZED_FILE, mdp_dir, legacy),
        "--transitions", find_file(TRANSITIONS_FILE, mdp_dir, legacy),
        "--include-attributes",
        "--outdir", enc_dir,
    ]
    if args.horizon is not None:
        cmd += ["--horizon", args.horizon]
    # Senza --init-state encoding_init.py chiede lo stato iniziale con input():
    # in quel caso il container va lanciato con 'docker run -it'
    if args.init_state is not None:
        cmd += ["--init-state", args.init_state]
    run(cmd)


def step_prost(args, enc_dir, legacy, prost_res_dir):
    print("\n=== 4/4  PROST ===")

    rddl_files = sorted(enc_dir.glob("*.rddl")) or sorted(legacy.glob("*.rddl"))
    if not rddl_files:
        sys.exit(f"[ERRORE] nessun file .rddl trovato in {enc_dir} né in {legacy}")

    # Svuota /RDDL e /OUTPUTS (equivalente del 'docker rm -f' + nuovo run)
    for d in (RDDL_DIR, PROST_OUT_DIR):
        d.mkdir(parents=True, exist_ok=True)
        for item in d.iterdir():
            shutil.rmtree(item) if item.is_dir() else item.unlink()

    # Equivalente del bind mount su /RDDL
    for f in rddl_files:
        shutil.copy(f, RDDL_DIR / f.name)
        print(f"  copiato {f.name} -> {RDDL_DIR}")

    # Equivalente di: docker run ... prost 1 "[PROST -s 1 -se [IPC2014]]"
    run(["/bin/bash", PROST_SH, args.prost_instances, args.prost_config],
        cwd="/workspace/pyRDDLGym")

    # Equivalente di: docker cp prost_final:/OUTPUTS/ ...
    prost_res_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(PROST_OUT_DIR, prost_res_dir, dirs_exist_ok=True)
    print(f"  risultati PROST copiati in {prost_res_dir}")


def main():
    p = argparse.ArgumentParser(
        description="MDP discovery -> (discretizzazione) -> RDDL encoding -> PROST / JaxPlan")
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--encoding", choices=["prost", "jax"], default="prost",
                   help="prost: encoding_init.py (con discretizzazione); "
                        "jax: encoding_jax.py (tabellare, senza discretizzazione)")
    p.add_argument("--planner", choices=["prost", "jax"], default=None,
                   help="planner da eseguire (default: uguale a --encoding)")
    p.add_argument("--k", type=int, default=10, help="numero di cluster (k-means)")
    p.add_argument("--state-abstraction", default="partial_k_means",
                   help="tipo di astrazione (default: partial_k_means)")
    p.add_argument("--quantiles", type=int, default=3,
                   help="numero di quantili per la discretizzazione (default: 3)")
    p.add_argument("--exclude-cols", nargs="*", default=[],
                   help="colonne extra da escludere dalla discretizzazione "
                        "('state' è sempre escluso)")
    p.add_argument("--init-state", default=None,
                   help="stato iniziale per l'encoding (se omesso, viene chiesto "
                        "interattivamente: serve 'docker run -it')")
    p.add_argument("--outdir", default=str(ROOT / "output"),
                   help="cartella base degli output (default: ./output)")
    p.add_argument("--prost-instances", default="1",
                   help="primo argomento di prost.sh (default: 1)")
    p.add_argument("--prost-config", default="[PROST -s 1 -se [IPC2014]]",
                   help="secondo argomento di prost.sh")
    p.add_argument("--horizon", type=int, default=None,
                   help="orizzonte dell'istanza (default: quello dell'encoding scelto, "
                        "20 per prost e 40 per jax)")
    p.add_argument("--encoding-jax-args", nargs=argparse.REMAINDER, default=[],
                   help="opzioni extra passate a encoding_jax.py, da mettere in fondo "
                        "(es. --encoding-jax-args --step-cost 12 --rt-rewards 10 5 -5)")
    p.add_argument("--jax-python", default=JAXPLAN_PYTHON,
                   help="interprete Python con pyRDDLGym-jax "
                        "(default: $JAXPLAN_PYTHON, altrimenti quello corrente)")
    p.add_argument("--jax-config", default="fast",
                   help="config JaxPlan: 'fast' (configs/jaxplan_fast.cfg, default), "
                        "'default' (configs/jaxplan.cfg) o il path di un file .cfg")
    p.add_argument("--seed", type=int, default=None, help="seed dell'episodio JaxPlan")
    p.add_argument("--skip-discovery", action="store_true",
                   help="salta la discovery e riusa i csv già presenti")
    p.add_argument("--skip-discretize", action="store_true",
                   help="salta la discretizzazione e riusa il csv già presente")
    p.add_argument("--skip-encoding", action="store_true",
                   help="salta l'encoding e riusa i .rddl già presenti")
    args = p.parse_args()
    args.planner = args.planner or args.encoding
    if args.encoding == "jax" and args.planner == "prost":
        p.error("--encoding jax con --planner prost non è supportato: PROST non gestisce "
                "i fluent a valori oggetto né il blocco termination del dominio tabellare")
    if args.encoding == "prost" and args.planner == "jax":
        print("[ATTENZIONE] JaxPlan sul dominio di encoding_init.py (uno stato booleano "
              "per stato astratto): la compilazione può essere molto lenta.")
    args.k = str(args.k)
    args.quantiles = str(args.quantiles)
    args.horizon = None if args.horizon is None else str(args.horizon)

    base = Path(args.outdir) / short_name(args.dataset)
    mdp_dir = base / "mdp"
    enc_dir = base / ("encoding_jax" if args.encoding == "jax" else "encoding")
    prost_res_dir, jax_res_dir = base / "prost", base / "jaxplan"
    # cartella dei file prodotti in precedenza (usata solo come fallback con gli skip)
    legacy = ROOT / "src" / "output" / short_name(args.dataset)
    for d in (mdp_dir, enc_dir):
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if not args.skip_discovery:
        step_discovery(args, mdp_dir)
    if args.encoding == "prost":
        if not args.skip_discretize:
            step_discretize(args, mdp_dir, legacy)
        if not args.skip_encoding:
            step_encoding(args, mdp_dir, legacy, enc_dir)
    elif not args.skip_encoding:
        step_encoding_jax(args, mdp_dir, legacy, enc_dir)
    if args.planner == "prost":
        step_prost(args, enc_dir, legacy, prost_res_dir)
    else:
        step_jaxplan(args, enc_dir, legacy, jax_res_dir)

    print(f"\nFatto in {(time.perf_counter() - t0) / 60:.2f} minuti. Output in {base}")


if __name__ == "__main__":
    main()