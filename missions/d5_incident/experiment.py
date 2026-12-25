from lab import arith as A
from lab.harness import ROOT, load_module


def run(m, lab):
    d3 = load_module(ROOT / "missions" / "d3_grpo" / "experiment.py", "d3_experiment")
    good = load_module(ROOT / "missions" / "d3_grpo" / "solution.py", "d3_solution")
    ref, held = A.base_model(lab).eval(), A.problems(1000, 99)
    before = A.accuracy(ref, held)
    lab.chart("acc", "Held-out accuracy", "GRPO step", "share correct")
    lab.chart("rew", "Mean reward", "GRPO step", "reward")
    lab.chart("len", "Length of the answer", "GRPO step", "generated tokens")
    lab.chart("kl", "Drift from the starting model, as your code measures it", "GRPO step", "log-ratio per token (nats)")
    acc, model = d3.grpo(m, lab, A.correct, "this file", ref, held, before, 8, 0.2, 0)
    healthy, _ = d3.grpo(good, lab, A.correct, "healthy run", ref, held, before, 8, 0.2, 0.5)
    d3.show(lab, model, held, "this file")
    lab.metric("Accuracy before", before)
    lab.metric("After, this file", acc)
    lab.metric("After, healthy run", healthy)
    lab.answer("cause", "Log-probs are read one position too late")
