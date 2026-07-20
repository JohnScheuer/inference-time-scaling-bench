import random
from src.config import MAX_TASKS, RANDOM_SEED


def _task_arithmetic_chain(rng, idx):
    a = rng.randint(10, 40)
    b = rng.randint(2, 15)
    c = rng.randint(2, 12)
    d = rng.randint(2, 6)
    answer = (a + b - c) * d
    question = (
        f"Start with {a}. Add {b}. Subtract {c}. "
        f"Multiply the result by {d}. What is the final number?"
    )
    return {"task_id": idx, "task_type": "arithmetic_chain",
            "question": question, "answer": answer}


def _task_inventory(rng, idx):
    boxes    = rng.randint(4, 12)
    per_box  = rng.randint(6, 15)
    sold     = rng.randint(5, 20)
    extra    = rng.randint(3, 12)
    answer   = boxes * per_box - sold + extra
    question = (
        f"A store has {boxes} boxes with {per_box} notebooks each. "
        f"It sells {sold} notebooks and receives {extra} more. "
        f"How many notebooks does it have now?"
    )
    return {"task_id": idx, "task_type": "inventory",
            "question": question, "answer": answer}


def _task_group_total(rng, idx):
    rows   = rng.randint(3, 8)
    seats  = rng.randint(5, 12)
    empty  = rng.randint(2, 10)
    answer = rows * seats - empty
    question = (
        f"There are {rows} rows of chairs with {seats} chairs each. "
        f"If {empty} chairs are empty, how many chairs are occupied?"
    )
    return {"task_id": idx, "task_type": "group_total",
            "question": question, "answer": answer}


def _task_two_step_word(rng, idx):
    first    = rng.randint(20, 60)
    give     = rng.randint(4, 15)
    buy      = rng.randint(3, 12)
    answer   = first - give + buy
    question = (
        f"Mia has {first} marbles. She gives {give} to her friend "
        f"and then buys {buy} more. How many marbles does she have now?"
    )
    return {"task_id": idx, "task_type": "two_step_word",
            "question": question, "answer": answer}


def _task_comparison(rng, idx):
    """
    Two people perform operations on different starting values.
    Who has more, and by how much?
    """
    a_start = rng.randint(20, 50)
    a_add   = rng.randint(5, 20)
    a_mul   = rng.randint(2, 4)

    b_start = rng.randint(20, 50)
    b_add   = rng.randint(5, 20)
    b_mul   = rng.randint(2, 4)

    a_val   = (a_start + a_add) * a_mul
    b_val   = (b_start + b_add) * b_mul
    answer  = abs(a_val - b_val)

    if a_val >= b_val:
        who = "Alice"
        question = (
            f"Alice starts with {a_start} coins, gains {a_add} more, "
            f"then triples her total by factor {a_mul}. "
            f"Bob starts with {b_start} coins, gains {b_add} more, "
            f"then multiplies by {b_mul}. "
            f"By how many coins does Alice have more than Bob?"
        )
    else:
        who = "Bob"
        question = (
            f"Alice starts with {a_start} coins, gains {a_add} more, "
            f"then multiplies by {a_mul}. "
            f"Bob starts with {b_start} coins, gains {b_add} more, "
            f"then multiplies by {b_mul}. "
            f"By how many coins does Bob have more than Alice?"
        )

    return {"task_id": idx, "task_type": "comparison",
            "question": question, "answer": answer}


def _task_conditional(rng, idx):
    """
    Simple conditional: if remainder after division is X then add Y else subtract Z.
    Tests conditional reasoning without ambiguity.
    """
    base    = rng.randint(15, 60)
    divisor = rng.randint(3, 7)
    add_if  = rng.randint(5, 20)
    sub_if  = rng.randint(3, 15)

    remainder = base % divisor
    if remainder == 0:
        answer = base + add_if
        branch = f"Since {base} divided by {divisor} has remainder 0, add {add_if}"
    else:
        answer = base - sub_if
        branch = f"Since {base} divided by {divisor} has remainder {remainder} (not 0), subtract {sub_if}"

    question = (
        f"Start with {base}. "
        f"If {base} divided by {divisor} has remainder 0, add {add_if} to get the answer. "
        f"Otherwise, subtract {sub_if} to get the answer. "
        f"What is the answer?"
    )

    return {"task_id": idx, "task_type": "conditional",
            "question": question, "answer": answer}


TASK_BUILDERS = [
    _task_arithmetic_chain,
    _task_inventory,
    _task_group_total,
    _task_two_step_word,
    _task_comparison,
    _task_conditional,
]


def build_tasks(max_tasks=MAX_TASKS, seed=RANDOM_SEED):
    rng   = random.Random(seed)
    tasks = []
    for idx in range(max_tasks):
        builder = TASK_BUILDERS[idx % len(TASK_BUILDERS)]
        tasks.append(builder(rng, idx))
    return tasks
