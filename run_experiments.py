"""Experiments of the paper, step by step.

Usage: python run_experiments.py WORKDIR RESULTSDIR [STEP ...]

Without STEP, all steps are carried out in the order below. WORKDIR receives the simulated sequences, the evaluation sequences and
the trained models, and RESULTSDIR the statistics behind the tables and figures. Outputs in WORKDIR that already exist are used again.
"""
import os, sys, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = ("simulate", "capacity", "train", "evaluation", "priors", "language_models", "evaluate", "applications", "estimators", "further", "corpora")


ENV = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")


def run(script, *args): subprocess.run([sys.executable, os.path.join(HERE, script), *args], check=True, cwd=HERE, env=ENV)


def make(output, script, *args):
    """Run a script that writes the given output file, unless the file exists."""
    if not os.path.exists(output): run(script, *args)


if __name__ == "__main__":
    work, res = (os.path.abspath(d) for d in sys.argv[1:3]); steps = sys.argv[3:] or STEPS
    sim, evd, mdir, app = (os.path.join(work, d) for d in ("simulated", "evaluation", "models", "applications")); cap = os.path.join(work, "capacity.json")
    for d in (sim, evd, mdir, app, res): os.makedirs(d, exist_ok=True)
    f = lambda d, name: os.path.join(d, name + ".pkl")
    for step in steps:
        if step == "simulate":
            run("simulate_sequences.py", sim); run("simulate_compositional.py", sim)
        elif step == "capacity":
            make(cap, "capacity.py", sim, cap)
        elif step == "train":
            make(f(mdir, "ratepfn_models"), "train_models.py", sim, mdir, cap)
        elif step == "evaluation":
            make(f(evd, "dev"), "evaluation_sequences.py", "dev", f(evd, "dev"), "2"); make(f(evd, "test"), "evaluation_sequences.py", "test", f(evd, "test"), "3")
        elif step == "priors":
            run("compare_priors.py", sim, evd, cap, os.path.join(work, "compare_priors.json"))
        elif step == "language_models":
            make(os.path.join(evd, "test_lm_tf.pkl"), "evaluate_language_models.py", f(evd, "test"), os.path.join(evd, "test_lm"))
        elif step == "evaluate":
            run("evaluate.py", sim, evd, mdir, res)
        elif step == "applications":
            sources = f(evd, "test_sources")
            for name in ("bifurcation", "source_change", "convergence", "raw_excerpts"): make(f(app, name), "applications.py", name, mdir, sources, f(app, name))
            run("applications_summary.py", app, sources, os.path.join(res, "applications_summary.json"))
        elif step == "estimators":
            run("reference_estimators.py", work, res); run("learned_baselines.py", sim, mdir, evd, res); run("compare_estimators.py", res, work)
        elif step == "further":
            run("further_sources.py", work, res)
        elif step == "corpora":
            for name in ("reference", "tightness", "halves", "learning", "languages", "prefixes", "long", "longest"): make(f(app, name), "raw_corpora.py", name, work, f(app, name))
            for name in ("neural", "orders"): make(f(app, name), "generated_text.py", name, work, f(app, name))
            make(f(app, "word_chains"), "word_chains.py", work, cap, f(app, "word_chains")); make(f(app, "long_lm"), "long_records.py", work, f(app, "long_lm"))
            run("further_baselines.py", work, res); run("corpora_summary.py", work, res)
