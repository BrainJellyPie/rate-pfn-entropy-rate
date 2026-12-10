"""Run the GRU and transformer baselines in two parallel processes on replicate 0 of a suite.
Usage: python run_lm_pair.py EVALPKL OUTPREFIX"""
import os, sys, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__":
    src, pre = sys.argv[1], sys.argv[2]; env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    procs = [subprocess.Popen([sys.executable, os.path.join(HERE, "run_lms.py"), src, "%s_%s.pkl" % (pre, k), k, "0"], stdout=open("%s_%s.log" % (pre, k), "a"), stderr=subprocess.STDOUT, env=env) for k in ("gru", "tf")]
    t0 = time.time(); codes = [p.wait() for p in procs]; print("exit codes", codes, "%.0fs" % (time.time() - t0))
