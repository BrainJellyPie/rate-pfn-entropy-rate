"""Run all experiments of the Rate-PFN study in order.

Usage: python run_all.py CACHEDIR RESULTSDIR [--from STEP]

CACHEDIR holds the large intermediate files (simulated sequences, evaluation suites, models, application runs) and
RESULTSDIR the evaluation statistics. Each step skips work whose output already exists, so an interrupted run can be
resumed. The number of worker processes is set by the environment variable RATEPFN_JOBS (default, all cores).

Steps
  bank        gen_bank.py, gen_compositional.py   simulated training, held-out and grid sequences with known rates
  capacity    capacity.py                         capacity of the corrector on a validation split of the training data
  priors      compare_priors.py                   eight-family prior against a prior with compositional processes
  train       train_models.py                     Rate-PFN, error-scale model, variants, data scaling, leave-one-family-out
  suites      eval_suite.py                       development suite (2 replicates) and test suite (3 replicates)
  lms         run_lm_pair.py                      GRU and Transformer baselines on one replicate of the test suite
  analysis    run_analysis.py                     summary statistics, predictions and conformal calibration
  apps        apps.py, apps_summary.py            logistic map, change of source, long sequences, raw corpora
  baselines   extra_baselines.py,                 NSB, Grassberger and Hilberg extrapolation; learned selector and
              learned_baselines.py                learned correction of CWJ k=3
  comparison  comparison_analysis.py              comparison with the 22 classical estimators
"""
import os, sys, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = ["bank", "capacity", "priors", "train", "suites", "lms", "analysis", "apps", "baselines", "comparison"]


def run(*args, env=None):
    t0 = time.time(); print(">>", " ".join(os.path.basename(a) for a in args), flush=True)
    subprocess.run([sys.executable, *args], check=True, cwd=HERE, env=env)
    print("   done in %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    cache, res = sys.argv[1:3]
    start = STEPS.index(sys.argv[sys.argv.index("--from") + 1]) if "--from" in sys.argv else 0
    bank, evd, mdir, apd = (os.path.join(cache, d) for d in ("bank", "eval", "models", "apps"))
    for d in (bank, evd, mdir, apd, res): os.makedirs(d, exist_ok=True)
    cap = os.path.join(cache, "capacity.json"); P = lambda f: os.path.join(HERE, f)
    env1 = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for step in STEPS[start:]:
        if step == "bank":
            run(P("gen_bank.py"), bank, env=env1); run(P("gen_compositional.py"), bank, env=env1)
        elif step == "capacity":
            if not os.path.exists(cap): run(P("capacity.py"), bank, cap)
        elif step == "priors":
            if not os.path.exists(os.path.join(evd, "dev.pkl")): run(P("eval_suite.py"), "dev", os.path.join(evd, "dev.pkl"), "2", env=env1)
            run(P("compare_priors.py"), bank, evd, cap, os.path.join(cache, "compare_priors.json"))
        elif step == "train":
            run(P("train_models.py"), bank, mdir, cap, "nolex")
        elif step == "suites":
            for which, reps in (("dev", "2"), ("test", "3")):
                f = os.path.join(evd, which + ".pkl")
                if not os.path.exists(f): run(P("eval_suite.py"), which, f, reps, env=env1)
        elif step == "lms":
            run(P("run_lm_pair.py"), os.path.join(evd, "test.pkl"), os.path.join(evd, "test_lm"))
        elif step == "analysis":
            run(P("run_analysis.py"), bank, evd, mdir, res)
        elif step == "apps":
            suite = os.path.join(evd, "test_suite.pkl")
            for what in ("bifurcation", "switch", "convergence", "realmap"):
                out = os.path.join(apd, what + ".pkl")
                if not os.path.exists(out): run(P("apps.py"), what, mdir, suite, out, env=env1)
            run(P("apps_summary.py"), apd, suite, os.path.join(res, "apps_summary.json"))
        elif step == "baselines":
            run(P("extra_baselines.py"), cache, res, env=env1); run(P("learned_baselines.py"), bank, mdir, evd, res, env=env1)
        elif step == "comparison":
            run(P("comparison_analysis.py"), res, cache)
