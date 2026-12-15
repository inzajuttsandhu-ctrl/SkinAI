"""
SkinAI – Knowledge representation, logic and search  (course weeks 3, 4 and 8)

  1. Knowledge graph   – facts stored as (subject, relation, object) triples
  2. Semantic network  – IS-A links with inheritance (Psoriasis IS-A Skin condition ...)
  3. Rule base         – IF-THEN rules written in first-order-logic style
  4. Forward chaining  – data-driven: start from the scan's facts, fire rules until
                         nothing new appears  -> the AI Guide's advice
  5. Backward chaining – goal-driven: start from "SeeDermatologist" and work back to
                         known facts -> a proof of WHY a doctor visit is advised
  6. Search            – BFS, DFS, UCS and A* find a path between two concepts in the
                         knowledge graph, and count how many nodes each one expands
"""
import heapq
from collections import deque

# ---------------------------------------------------------------------------
# 1. Knowledge graph: (subject, relation, object)
# ---------------------------------------------------------------------------
TRIPLES = [
    # semantic network (IS-A hierarchy)
    ("Acne", "IS-A", "Follicle disorder"),
    ("Eczema", "IS-A", "Inflammatory skin condition"),
    ("Psoriasis", "IS-A", "Autoimmune skin condition"),
    ("Follicle disorder", "IS-A", "Skin condition"),
    ("Inflammatory skin condition", "IS-A", "Skin condition"),
    ("Autoimmune skin condition", "IS-A", "Skin condition"),
    ("Skin condition", "DIAGNOSED-BY", "Dermatologist"),
    # symptoms
    ("Acne", "HAS-SYMPTOM", "Pimples"),
    ("Acne", "HAS-SYMPTOM", "Blackheads"),
    ("Eczema", "HAS-SYMPTOM", "Severe itching"),
    ("Eczema", "HAS-SYMPTOM", "Dry, cracked skin"),
    ("Psoriasis", "HAS-SYMPTOM", "Silvery scales"),
    ("Psoriasis", "HAS-SYMPTOM", "Thick red plaques"),
    ("Psoriasis", "HAS-SYMPTOM", "Mild itching"),
    ("Eczema", "HAS-SYMPTOM", "Mild itching"),
    # body locations
    ("Acne", "AFFECTS", "Face, chest, back"),
    ("Eczema", "AFFECTS", "Hands, inner elbows"),
    ("Psoriasis", "AFFECTS", "Elbows, knees, scalp"),
    ("Psoriasis", "LINKED-TO", "Joint pain"),
    # triggers
    ("Acne", "TRIGGERED-BY", "Hormones"),
    ("Eczema", "TRIGGERED-BY", "Harsh soaps"),
    ("Psoriasis", "TRIGGERED-BY", "Stress"),
    ("Eczema", "TRIGGERED-BY", "Stress"),
    # treatments
    ("Acne", "TREATED-BY", "Benzoyl peroxide"),
    ("Eczema", "TREATED-BY", "Moisturisers"),
    ("Eczema", "TREATED-BY", "Steroid creams"),
    ("Psoriasis", "TREATED-BY", "Vitamin D creams"),
    ("Psoriasis", "TREATED-BY", "Phototherapy"),
    ("Steroid creams", "PRESCRIBED-BY", "Dermatologist"),
    ("Phototherapy", "GIVEN-BY", "Dermatologist"),
]

# step cost of following each kind of link (used by UCS and A*)
RELATION_COST = {"IS-A": 1, "HAS-SYMPTOM": 1, "AFFECTS": 1, "LINKED-TO": 2, "TRIGGERED-BY": 2,
                 "TREATED-BY": 2, "PRESCRIBED-BY": 1, "GIVEN-BY": 1, "DIAGNOSED-BY": 1}
CONDITIONS = ["Acne", "Eczema", "Psoriasis"]


def nodes():
    return sorted({t[0] for t in TRIPLES} | {t[2] for t in TRIPLES})


def neighbours(node):
    """Edges in both directions, sorted so every search is repeatable."""
    out = []
    for s, r, o in TRIPLES:
        if s == node:
            out.append((o, r, RELATION_COST[r]))
        elif o == node:
            out.append((s, r, RELATION_COST[r]))
    return sorted(out)


# ---------------------------------------------------------------------------
# 2. Semantic network: inheritance through IS-A
# ---------------------------------------------------------------------------
def ancestors(concept):
    chain, current = [], concept
    while True:
        parent = next((o for s, r, o in TRIPLES if s == current and r == "IS-A"), None)
        if parent is None:
            return chain
        chain.append(parent)
        current = parent


def inherited_facts(concept):
    """Facts a concept gets from its ancestors (e.g. every Skin condition is DIAGNOSED-BY a Dermatologist)."""
    facts = []
    for a in ancestors(concept):
        for s, r, o in TRIPLES:
            if s == a and r != "IS-A":
                facts.append((concept, r, o, a))
    return facts


# ---------------------------------------------------------------------------
# 3. Rule base (first-order-logic style)
# ---------------------------------------------------------------------------
# premises: facts that must be true; "not X" = X is not known (closed-world assumption)
RULES = [
    {"id": "R1", "if": ["LowConfidence"], "then": "Uncertain",
     "fol": "∀x Scan(x) ∧ Confidence(x) < 0.60 → Uncertain(x)"},
    {"id": "R2", "if": ["Uncertain"], "then": "SeeDermatologist",
     "fol": "∀x Uncertain(x) → SeeDermatologist(x)"},
    {"id": "R3", "if": ["LowCertainty"], "then": "SeeDermatologist",
     "fol": "∀x Certainty(x, Low) → SeeDermatologist(x)"},
    {"id": "R4", "if": ["Predicted(Acne)", "not Uncertain"], "then": "Advice(AcneCare)",
     "fol": "∀x Predicted(x, Acne) ∧ ¬Uncertain(x) → Advice(x, AcneCare)"},
    {"id": "R5", "if": ["Predicted(Eczema)", "not Uncertain"], "then": "Advice(EczemaCare)",
     "fol": "∀x Predicted(x, Eczema) ∧ ¬Uncertain(x) → Advice(x, EczemaCare)"},
    {"id": "R6", "if": ["Predicted(Psoriasis)", "not Uncertain"], "then": "NeedsPrescription",
     "fol": "∀x Predicted(x, Psoriasis) ∧ ¬Uncertain(x) → NeedsPrescription(x)"},
    {"id": "R7", "if": ["NeedsPrescription"], "then": "SeeDermatologist",
     "fol": "∀x NeedsPrescription(x) → SeeDermatologist(x)"},
    {"id": "R8", "if": ["LargeArea"], "then": "Widespread",
     "fol": "∀x AffectedArea(x) > 30% → Widespread(x)"},
    {"id": "R9", "if": ["Widespread"], "then": "SeeDermatologist",
     "fol": "∀x Widespread(x) → SeeDermatologist(x)"},
    {"id": "R10", "if": ["LongDuration"], "then": "Chronic",
     "fol": "∀x Duration(x) > 2 months → Chronic(x)"},
    {"id": "R11", "if": ["Chronic"], "then": "SeeDermatologist",
     "fol": "∀x Chronic(x) → SeeDermatologist(x)"},
    {"id": "R12", "if": ["Predicted(Eczema)", "SevereItching"], "then": "Advice(AvoidScratching)",
     "fol": "∀x Predicted(x, Eczema) ∧ Itching(x, Severe) → Advice(x, AvoidScratching)"},
    {"id": "R13", "if": ["Predicted(Psoriasis)", "SilveryScales"], "then": "StrongPsoriasisSign",
     "fol": "∀x Predicted(x, Psoriasis) ∧ Scales(x) → StrongSign(x, Psoriasis)"},
    {"id": "R14", "if": ["BlurryPhoto"], "then": "Advice(RetakePhoto)",
     "fol": "∀x Blurry(x) → Advice(x, RetakePhoto)"},
]

ADVICE_TEXT = {
    "Advice(AcneCare)": "Gentle twice-daily cleansing and non-comedogenic products often help mild acne.",
    "Advice(EczemaCare)": "Moisturise often and avoid triggers such as harsh soaps and hot water.",
    "Advice(AvoidScratching)": "Try not to scratch: it damages the skin barrier and can cause infection.",
    "Advice(RetakePhoto)": "The photo looks blurry; a sharper close-up in good light gives a better result.",
    "SeeDermatologist": "Please see a dermatologist for a proper diagnosis and treatment.",
}


def facts_from_scan(condition, confidence, certainty_level, area_percent, answers, sharp_ok=True):
    """Turn a scan result into the starting facts of the knowledge base."""
    facts = {f"Predicted({condition})"}
    if confidence < 0.60:
        facts.add("LowConfidence")
    if certainty_level == "Low":
        facts.add("LowCertainty")
    if area_percent > 30:
        facts.add("LargeArea")
    if answers.get("duration") == "More than 2 months":
        facts.add("LongDuration")
    if answers.get("itching") == "Severe":
        facts.add("SevereItching")
    if answers.get("scales") == "Yes":
        facts.add("SilveryScales")
    if not sharp_ok:
        facts.add("BlurryPhoto")
    return facts


def _holds(premise, facts):
    if premise.startswith("not "):
        return premise[4:] not in facts
    return premise in facts


# ---------------------------------------------------------------------------
# 4. Forward chaining (data-driven)
# ---------------------------------------------------------------------------
def forward_chain(facts):
    """Fire every rule whose premises hold, add its conclusion, repeat until nothing changes."""
    known = set(facts)
    fired = []
    changed = True
    while changed:
        changed = False
        for rule in RULES:
            if rule["then"] in known:
                continue
            if all(_holds(p, known) for p in rule["if"]):
                known.add(rule["then"])
                fired.append(rule)
                changed = True
    return known, fired


# ---------------------------------------------------------------------------
# 5. Backward chaining (goal-driven)
# ---------------------------------------------------------------------------
def backward_chain(goal, facts, depth=0, seen=None):
    """
    Try to prove `goal`. Returns (proved, trace) where trace is a list of
    (depth, text) lines describing the proof, like a Prolog query.
    """
    seen = set() if seen is None else seen
    if goal.startswith("not "):
        inner, _ = backward_chain(goal[4:], facts, depth + 1, set(seen))
        return (not inner), [(depth, f"{goal}: {'true' if not inner else 'false'} (closed world)")]
    if goal in facts:
        return True, [(depth, f"{goal}: known fact ✓")]
    if goal in seen:
        return False, []
    seen.add(goal)
    trace = []
    for rule in RULES:
        if rule["then"] != goal:
            continue
        sub_trace, ok = [], True
        for p in rule["if"]:
            proved, t = backward_chain(p, facts, depth + 1, seen)
            sub_trace += t
            if not proved:
                ok = False
                break
        if ok:
            return True, [(depth, f"{goal}: proved by {rule['id']}  ({' ∧ '.join(rule['if'])} → {goal})")] + sub_trace
        trace.append((depth, f"{goal}: {rule['id']} fails"))
    return False, trace + [(depth, f"{goal}: cannot be proved ✗")]


# ---------------------------------------------------------------------------
# 6. Search over the knowledge graph
# ---------------------------------------------------------------------------
def _path(parent, goal):
    path = [goal]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return path[::-1]


def path_cost(path):
    total = 0
    for a, b in zip(path, path[1:]):
        total += min(c for n, _, c in neighbours(a) if n == b)
    return total


def bfs(start, goal):
    frontier, parent, expanded = deque([start]), {start: None}, 0
    while frontier:
        node = frontier.popleft()                      # queue: FIFO, level by level
        expanded += 1
        if node == goal:
            return _path(parent, goal), expanded
        for n, _, _ in neighbours(node):
            if n not in parent:
                parent[n] = node
                frontier.append(n)
    return None, expanded


def dfs(start, goal):
    frontier, parent, expanded = [(start, None)], {}, 0
    while frontier:
        node, came_from = frontier.pop()               # stack: LIFO, go deep first
        if node in parent:
            continue                                   # already explored
        parent[node] = came_from
        expanded += 1
        if node == goal:
            return _path(parent, goal), expanded
        for n, _, _ in reversed(neighbours(node)):
            if n not in parent:
                frontier.append((n, node))
    return None, expanded


def _best_first(start, goal, h):
    """UCS when h = 0, A* when h is an admissible heuristic. f(n) = g(n) + h(n)."""
    frontier = [(h(start), 0, start)]
    g, parent, explored, expanded = {start: 0}, {start: None}, set(), 0
    while frontier:
        _, cost, node = heapq.heappop(frontier)
        if node in explored:
            continue
        explored.add(node)
        expanded += 1
        if node == goal:                               # stop when the goal is POPPED
            return _path(parent, goal), expanded
        for n, _, c in neighbours(node):
            new_g = cost + c
            if n not in g or new_g < g[n]:             # cheaper path found -> update
                g[n], parent[n] = new_g, node
                heapq.heappush(frontier, (new_g + h(n), new_g, n))
    return None, expanded


def ucs(start, goal):
    return _best_first(start, goal, lambda n: 0)


def hop_heuristic(goal):
    """
    h(n) = BFS hop count from n to the goal × the cheapest edge cost (1).
    Every hop costs at least 1, so h never overestimates: admissible -> A* stays optimal.
    """
    dist, frontier = {goal: 0}, deque([goal])
    while frontier:
        node = frontier.popleft()
        for n, _, _ in neighbours(node):
            if n not in dist:
                dist[n] = dist[node] + 1
                frontier.append(n)
    min_cost = min(RELATION_COST.values())
    return lambda n: dist.get(n, 0) * min_cost


def astar(start, goal):
    return _best_first(start, goal, hop_heuristic(goal))


def compare_search(start, goal):
    rows = []
    for name, fn, structure in [("BFS", bfs, "Queue (FIFO)"), ("DFS", dfs, "Stack (LIFO)"),
                                ("UCS", ucs, "Priority queue by g(n)"),
                                ("A*", astar, "Priority queue by g(n) + h(n)")]:
        path, expanded = fn(start, goal)
        rows.append({"algorithm": name, "structure": structure, "path": path,
                     "hops": len(path) - 1 if path else None,
                     "cost": path_cost(path) if path else None, "expanded": expanded})
    return rows


def relation_between(a, b):
    for s, r, o in TRIPLES:
        if (s, o) == (a, b):
            return f"{r} →"
        if (s, o) == (b, a):
            return f"← {r}"
    return "—"
