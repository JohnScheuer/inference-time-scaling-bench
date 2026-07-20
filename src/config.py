MODELS = [
    "Qwen/Qwen2-0.5B-Instruct",
    "Qwen/Qwen2-1.5B-Instruct",
]

MAX_TASKS = 32
RANDOM_SEED = 42

# Repeated sampling / best-of-N (direct prompt)
N_VALUES       = [1, 4, 8]
TEMPERATURE    = 0.8
TOP_P          = 0.95

# Direct greedy baseline
DIRECT_MAX_NEW_TOKENS = 24

# CoT single trace budgets
# Removed 64 (always 0%). Added 512 to test depth vs diversity.
COT_MAX_NEW_TOKENS = [128, 256, 512]

# CoT sampling N values
COT_N_VALUES = [2, 4, 8]

TIMING_RUNS = 1
DEVICE      = "cuda"
DTYPE       = "float16"
