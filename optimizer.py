"""
SkinAI – Local search and genetic algorithm  (course week 5)

Problem: the symptom questionnaire has 6 questions. Fewer questions are quicker for
the patient, but each question removed loses information. Which questions should a
SHORT questionnaire keep?

  Chromosome  = 6 bits, one gene per question (1 = ask it, 0 = skip it)   e.g. 101100
  Fitness     = accuracy of the Naive Bayes symptom model on simulated patients
                minus a small penalty per question asked (shorter is better)
  Simulation  = 3,000 patients drawn from the class priors (DermNet class mix) and the
                questionnaire's likelihood tables P(answer | condition)

Two optimisers are compared:
  * Hill climbing   – flip one gene at a time, move to the best neighbour, stop at a peak
  * Genetic algorithm – population -> fitness -> selection -> crossover -> mutation
and both are checked against brute force (all 63 non-empty subsets).
"""
import numpy as np

import ai_engine as ae

CLASSES = ["Acne", "Eczema", "Psoriasis"]
PRIORS = np.array([882, 1235, 1757], dtype=float) / 3874          # DermNet class mix
QUESTION_KEYS = list(ae.SYMPTOM_QUESTIONS.keys())                 # itching, location, duration, ...
PENALTY = 0.02                                                    # cost of asking one more question


def simulate_patients(n=3000, seed=7):
    """Sample a condition from the priors, then each answer from P(answer | condition)."""
    rng = np.random.default_rng(seed)
    labels = rng.choice(len(CLASSES), size=n, p=PRIORS)
    answers = []
    for y in labels:
        row = {}
        for key in QUESTION_KEYS:
            options = list(ae.SYMPTOM_QUESTIONS[key]["likelihood"].keys())
            probs = np.array([ae.SYMPTOM_QUESTIONS[key]["likelihood"][o][CLASSES[y]] for o in options])
            row[key] = options[rng.choice(len(options), p=probs / probs.sum())]
        answers.append(row)
    return labels, answers


def accuracy(mask, labels, answers):
    """Naive Bayes on the questions switched on in `mask`, starting from the class priors."""
    correct = 0
    for y, row in zip(labels, answers):
        chosen = {k: row[k] for k, bit in zip(QUESTION_KEYS, mask) if bit}
        post, _ = ae.bayesian_fusion(PRIORS, CLASSES, chosen)
        correct += int(np.argmax(post) == y)
    return correct / len(labels)


class Evaluator:
    """Caches fitness so each subset is scored once (there are only 64)."""
    def __init__(self, n=3000, seed=7):
        self.labels, self.answers = simulate_patients(n, seed)
        self.cache = {}

    def acc(self, mask):
        key = tuple(int(b) for b in mask)
        if key not in self.cache:
            self.cache[key] = accuracy(key, self.labels, self.answers)
        return self.cache[key]

    def fitness(self, mask):
        return self.acc(mask) - PENALTY * sum(mask)


def hill_climb(ev, start=None, seed=3):
    rng = np.random.default_rng(seed)
    current = list(start) if start is not None else list(rng.integers(0, 2, len(QUESTION_KEYS)))
    trace = [ev.fitness(current)]
    while True:
        neighbours = []
        for i in range(len(current)):                  # neighbours: flip one gene
            nb = current.copy()
            nb[i] = 1 - nb[i]
            neighbours.append(nb)
        best = max(neighbours, key=ev.fitness)
        if ev.fitness(best) <= ev.fitness(current):    # no better neighbour: a peak (maybe local)
            return current, trace
        current = best
        trace.append(ev.fitness(current))


def genetic_algorithm(ev, pop_size=10, generations=20, crossover_rate=0.9, mutation_rate=0.1, seed=11):
    rng = np.random.default_rng(seed)
    n = len(QUESTION_KEYS)
    population = [list(rng.integers(0, 2, n)) for _ in range(pop_size)]
    history = []
    for _ in range(generations):
        scores = [ev.fitness(c) for c in population]
        history.append({"best": float(max(scores)), "mean": float(np.mean(scores))})
        elite = population[int(np.argmax(scores))]

        def select():                                  # tournament selection: fitter of two random parents
            a, b = rng.integers(0, pop_size, 2)
            return population[a] if scores[a] >= scores[b] else population[b]

        children = [elite.copy()]                      # elitism: keep the best unchanged
        while len(children) < pop_size:
            p1, p2 = select(), select()
            if rng.random() < crossover_rate:          # single-point crossover
                cut = int(rng.integers(1, n))
                c1, c2 = p1[:cut] + p2[cut:], p2[:cut] + p1[cut:]
            else:
                c1, c2 = p1.copy(), p2.copy()
            for c in (c1, c2):                         # bit-flip mutation
                for i in range(n):
                    if rng.random() < mutation_rate:
                        c[i] = 1 - c[i]
                children.append(c)
        population = children[:pop_size]
    scores = [ev.fitness(c) for c in population]
    best = population[int(np.argmax(scores))]
    history.append({"best": float(max(scores)), "mean": float(np.mean(scores))})
    return best, history


def brute_force(ev):
    n = len(QUESTION_KEYS)
    all_masks = [[(i >> b) & 1 for b in range(n)] for i in range(1, 2 ** n)]
    return max(all_masks, key=ev.fitness)


def mask_to_questions(mask):
    return [ae.SYMPTOM_QUESTIONS[k]["question"] for k, bit in zip(QUESTION_KEYS, mask) if bit]


def mask_str(mask):
    return "".join(str(int(b)) for b in mask)


def run_all():
    ev = Evaluator()
    ga_best, ga_hist = genetic_algorithm(ev)
    ga_evals = len(ev.cache)                           # distinct subsets the GA had to score
    hc_best, hc_trace = hill_climb(ev)
    bf_best = brute_force(ev)
    all_on = [1] * len(QUESTION_KEYS)
    return {
        "ga": {"mask": ga_best, "fitness": ev.fitness(ga_best), "acc": ev.acc(ga_best), "history": ga_hist},
        "hc": {"mask": hc_best, "fitness": ev.fitness(hc_best), "acc": ev.acc(hc_best), "trace": hc_trace},
        "bf": {"mask": bf_best, "fitness": ev.fitness(bf_best), "acc": ev.acc(bf_best)},
        "all": {"mask": all_on, "acc": ev.acc(all_on), "fitness": ev.fitness(all_on)},
        "none_acc": float(PRIORS.max()),
        "ga_evaluated": ga_evals,
        "search_space": 2 ** len(QUESTION_KEYS) - 1,
        "keys": QUESTION_KEYS,
    }
