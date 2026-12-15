"""Every setting of the analysis, as fixed by docs/PROTOCOL.md.

The analysis steps read their seeds, groups, scores, grids and rules from here. The GPU code, run on
the GPU clusters, repeats the few it needs; the import of its runs checks them against this file.
Each block names the protocol section it comes from."""

# --- Data (protocol section 2) -------------------------------------------------------------

SEED = 2027

# Learners are stratified by their number of activities in these bins: 1, 2-4, 5-10, 11+.
ACTIVITY_COUNT_BINS = (0, 1, 4, 10, float("inf"))
ACTIVITY_COUNT_LABELS = ("1", "2-4", "5-10", "11+")

# The test group: 20% of the learners, drawn at random by activity-count bin. Section 3 of
# docs/DATA.md describes the draw.
TEST_SHARE = 0.20
NUMBER_OF_FOLDS = 5
# A subsection order at or above this value marks a special subsection in Scholé's release.
SPECIAL_SUBSECTION_ORDER = 100000

# New wording: character 3-5-gram cosine similarity below this value with every exercise of
# the fitting learners and every earlier exercise of the same learner.
NEW_WORDING_NGRAMS = (3, 5)
NEW_WORDING_MAX_SIMILARITY = 0.93
NEW_WORDING_HASHED_FEATURES = 2**18  # size of the hashed n-gram space

# --- Scores (protocol section 3) -----------------------------------------------------------

PROBABILITY_CLIP = 1e-7
BOOTSTRAP_DRAWS = 2000      # learner resamples for a 95% interval
P_VALUE_DRAWS = 20000       # learner resamples for a p-value (protocol section 8)
CALIBRATION_BINS = 10
# Penalty of the Platt scaling by group (protocol section 11): two parameters per group, lightly
# penalized so that a small group cannot give an extreme recalibration.
PLATT_SCALING_C = 1.0
ACCURACY_THRESHOLD = 0.5

# --- Candidate inputs (protocol section 4) -------------------------------------------------

ONE_HOT_MIN_COUNT = 10
INPUT_SETS = (
    ("history",),
    ("history", "structure"),
    ("history", "structure", "text"),
    ("history", "structure", "text", "other_learners"),
    ("history", "structure", "text", "other_learners", "lessons"),
)
TEXT_ENCODERS = ("tfidf", "e5", "azure", "frozen_qwen")
TEXT_FIELDS = ("whole_exercise", "stem", "three_fields")

# Text encoders run locally, at a fixed revision. E5 expects the prefix "query: " and unit-length
# vectors; frozen Qwen is the mean of its last hidden states, as they come.
LOCAL_TEXT_ENCODERS = {
    "e5": {"model": "intfloat/multilingual-e5-small", "revision": "614241f622f53c4eeff9890bdc4f31cfecc418b3",
           "prefix": "query: ", "unit_length": True},
    "frozen_qwen": {"model": "Qwen/Qwen2.5-0.5B", "revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
                    "prefix": "", "unit_length": False},
}
TEXT_ENCODER_MAX_TOKENS = 512
# TF-IDF of a text field, fitted on the fitting rows, then reduced by a truncated SVD.
TFIDF = {"ngram_range": (1, 2), "min_df": 2, "max_features": 3000, "sublinear_tf": True}
# Block H: the last answers, and the decay of the weighted recent rate (extended history).
RECENT_ANSWERS = 5
RECENT_DECAY = 0.8
# Weighted and partial-credit rates of the extended history: (successes + 0.5) / (answers + 1),
# minus one half.
EXTENDED_HISTORY_RATE_PRIOR = (0.5, 1.0)
# Block R, level-matched prior: Gaussian weight on the gap between two learners' levels.
LEVEL_BANDWIDTH = 0.15
LEVEL_PRIOR = (1.0, 2.0)  # a learner's level: (successes + 1) / (answers + 2) before the answer

# --- Very basic baselines (protocol section 5) ---------------------------------------------

LEARNER_RATE_PRIOR = (1.5, 3.0)  # (successes + 1.5) / (answers + 3)
EXERCISE_RATE_PRIOR_WEIGHT = 3.0  # (successes + 3 x base rate) / (answers + 3)
BASELINES = ("base_rate", "format_rate", "learner_rate", "exercise_rate")  # simplest first

# --- Candidate models (protocol section 7) -------------------------------------------------

# An outer fold that picks the edge of a grid widens the grid one step on that side, at most
# this many times per setting.
MAX_GRID_WIDENINGS = 3

GRIDS = {
    "bkt": {"skill": ("all", "lesson", "format")},
    "rasch": {"C": (1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0)},
    "afm": {"C": (1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0)},
    "pfa": {"C": (1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0)},
    "logistic": {
        "input_set": INPUT_SETS,
        "text_encoder": TEXT_ENCODERS,
        "text_fields": TEXT_FIELDS,
        "components_per_field": (2, 4, 8, 16, 32),
        "neighbours_k": (10, 20, 40, 80, 160),
        "neighbour_weight_power": (1, 2, 3, 4, 6, 8, 12, 16, 24),
        "C": (1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0),
    },
    "matrix_factorization": {"factors": (1, 2, 4), "penalty": (10.0, 1.0, 0.1, 0.01)},
    "hierarchical": {
        "tau_ability": (0.75, 1.0, 1.5),
        "tau_item": (1.0, 1.5, 2.0, 3.0),
        "text_components": (8, 16, 32),
        "tau_text": (0.05, 0.1, 0.2),
    },
    "boosted_trees": {"input_set": INPUT_SETS, "leaves": (2, 4, 8, 16),
                      "iterations": (100, 300, 1000), "learning_rate": (0.01, 0.03, 0.1)},
    "mlp": {"input_set": INPUT_SETS, "width": (8, 16, 64), "alpha": (100.0, 10.0, 1.0, 0.1, 0.01, 0.001)},
}
SEQUENCE_FAMILIES = ("dkt", "sakt", "simplekt", "akt", "eernn", "ekt")
for _family in SEQUENCE_FAMILIES:
    GRIDS[_family] = {"width": (8, 16, 32), "weight_decay": (0.1, 0.01, 0.001),
                      "epochs": (1, 2, 3, 6, 9, 15), "exercise_features": (False, True)}

# Coordinate search of the logistic family: two passes over the settings in this order.
LOGISTIC_SEARCH_ORDER = ("input_set", ("text_encoder", "text_fields"), "components_per_field",
                         ("neighbours_k", "neighbour_weight_power"), "C")
LOGISTIC_SEARCH_PASSES = 2
LOGISTIC_SEARCH_START = {
    "input_set": INPUT_SETS[3], "text_encoder": "e5", "text_fields": "three_fields",
    "components_per_field": 8, "neighbours_k": 20, "neighbour_weight_power": 4, "C": 0.1,
}

# Language models, fine-tuned on a GPU (other_studies/complete_study/language_models/), each at a fixed revision. The
# learning rate decays linearly to 0 over the epoch; micro-batches of 8 prompts, gradients accumulated over 2.
LANGUAGE_MODELS = {
    "smollm2_360m": {"model": "HuggingFaceTB/SmolLM2-360M", "revision": "f8027fd0eaeea54caa13c31d31b9fdc459c38b49",
                     "training": "lora", "lora_rank": 16, "lora_alpha": 16},
    "qwen2_5_0_5b": {"model": "Qwen/Qwen2.5-0.5B", "revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
                     "training": "last_two_blocks_and_head"},
    "llama_3_2_1b": {"model": "meta-llama/Llama-3.2-1B", "revision": "4e20de362430cd3b72f300e6b0f18e50e7166e08",
                     "training": "lora", "lora_rank": 16, "lora_alpha": 16},
}
LANGUAGE_MODEL_RECIPE = {"learning_rate": 2e-4, "weight_decay": 0.01, "epochs": 1, "effective_batch": 16,
                         "micro_batch": 8, "context_tokens": 512, "seed": SEED,
                         "answer_words": (" correct", " wrong")}
# Language models, secondary runs on the Kuma cluster (other_studies/complete_study/language_models/kuma/): outer
# splits only, never part of the choice. Each changes only the context or the seed of the recipe
# above; context_512 is the recipe itself, run again apart from the main run (the GPU's own variation)
# and the reference of the others.
# Kinds: "trained" (also forecasts its own fitting rows), "zero_shot", "shuffled_texts".
ALL_LANGUAGE_MODELS = tuple(LANGUAGE_MODELS)
LANGUAGE_MODEL_SECONDARY_RUNS = {
    "context_512": {"models": ALL_LANGUAGE_MODELS, "context_tokens": 512, "seed": SEED,
                    "kinds": ("trained", "zero_shot")},
    "context_1024": {"models": ("qwen2_5_0_5b",), "context_tokens": 1024, "seed": SEED,
                     "kinds": ("trained", "zero_shot")},
    "context_2048": {"models": ALL_LANGUAGE_MODELS, "context_tokens": 2048, "seed": SEED,
                     "kinds": ("trained", "zero_shot")},
    "context_4096": {"models": ("qwen2_5_0_5b",), "context_tokens": 4096, "seed": SEED,
                     "kinds": ("trained", "zero_shot", "shuffled_texts")},
    "context_8192": {"models": ("qwen2_5_0_5b",), "context_tokens": 8192, "seed": SEED,
                     "kinds": ("trained", "zero_shot")},
    **{f"seed_{seed}": {"models": ALL_LANGUAGE_MODELS, "context_tokens": 512, "seed": seed, "kinds": ("trained",)}
       for seed in (SEED + 1000, SEED + 2000)},
}

# How the families are fitted (protocol section 7, model details). Iteration limits are upper
# bounds; the fits stop earlier when they converge.
MAX_ITERATIONS = {"logistic": 5000, "rasch_afm_pfa": 10000, "mlp": 2000, "matrix_factorization": 10000,
                  "hierarchical": 10000}
BKT_START = (0.5, 0.1, 0.2, 0.1)          # initial knowledge, learning, guess, slip
BKT_UPPER_BOUNDS = (1.0, 1.0, 0.5, 0.5)   # guess and slip below 1/2
HELD_OUT_NEWTON = {"steps": 50, "tolerance": 1e-10}
FACTOR_START_SCALE = 0.1                  # matrix factorization: factors drawn N(0, 0.1^2)
RETRIEVAL_ENCODER = "e5"                  # block R always compares the E5 vectors of the stems
MAX_SEQUENCE_POSITIONS = 512             # attention models: position vectors for up to this many answers
SEQUENCE_TRAINING = {"learning_rate": 0.01, "learners_per_batch": 16, "gradient_clip": 1.0}
LOWEST_WIDENED_COUNT = {"leaves": 2}      # a widened count stays at least this (others at least 1)
MORE_SEEDS = (SEED + 1000, SEED + 2000)  # step 5, secondary: the chosen settings fitted again

# --- Choosing one model (protocol section 8) -----------------------------------------------

SETTING_TIE_TOLERANCE = 0.0005           # inner log loss differences below this count as ties
FAMILY_MARGIN = 0.002          # a family must be lower on new wording by at least this
ALL_ACTIVITIES_TOLERANCE = 0.001
# The candidates, in order of simplicity.
FAMILY_ORDER = ("very_basic_baselines", "bkt", "rasch", "afm", "pfa", "logistic",
                "matrix_factorization", "hierarchical", "boosted_trees", "mlp",
                *SEQUENCE_FAMILIES, "smollm2_360m", "qwen2_5_0_5b", "llama_3_2_1b",
                "average_of_two")
AVERAGE_OF_TWO_WEIGHT = 0.5

# --- Checks (protocol section 10) ----------------------------------------------------------

LEARNING_CURVE_SHARES = (0.25, 0.5, 0.75, 1.0)
LEARNING_CURVE_SEEDS = (SEED, SEED + 1000, SEED + 2000)
REPEATED_SPLITS = 10
LATE_START_PERCENTILES = (60, 70, 80)
# The topic categories held out one at a time: the 4 with the most answers (step 7 gives the size of the next).
TOPICS_HELD_OUT = 4

# --- Report study (docs/REPORT_STUDY_PROTOCOL.md) --------------------------------------------

# The reference and main models, in the order of simplicity in which the choice rule takes them.
REPORT_MODEL_ORDER = ("very_basic_baselines", "bkt", "rasch", "afm", "pfa", "logistic", "dkt_three_seeds",
                      "language_model")
LITERATURE_BASELINES = ("bkt", "rasch", "afm", "pfa")
MAIN_MODELS = ("logistic", "dkt_three_seeds", "language_model")
# DKT is tuned with the first seed; its chosen setting is fitted again with the others, and the logits averaged.
DKT_SEEDS = (SEED, SEED + 1000, SEED + 2000)
# The large language model, fine-tuned on GPUs (report_study/large_language_model/); its forecasts of every
# setting on the 25 splits are read back into step 5. Weights in 4 bits (NF4, computation in bfloat16), LoRA
# on every linear layer of the attention blocks; micro-batches by context, accumulated to the effective batch.
# The grid is listed simplest first.
LARGE_LANGUAGE_MODEL = {"model": "Qwen/Qwen4-35B-A3B", "revision": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
                        "lora_rank": 16, "lora_alpha": 16, "weight_decay": 0.01, "epochs": 1,
                        "effective_batch": 16, "micro_batch": {512: 8, 2048: 4}, "seed": SEED,
                        "answer_words": (" correct", " wrong")}
LARGE_LANGUAGE_MODEL_GRID = {"context_tokens": (512, 2048), "learning_rate": (2e-4, 1e-4)}
# The seed of the large language model's second fit of each outer split (step 7) and of the test's second fit
# (step 8): it measures how much the seed moves the model, and chooses nothing.
LARGE_LANGUAGE_MODEL_SECOND_SEED = 2028
# Groups of the learner's number of earlier answers, for the gain by history (protocol section 6).
HISTORY_BINS = (-1, 2, 9, 49, float("inf"))
HISTORY_LABELS = ("0-2", "3-9", "10-49", "50+")
# Finer groups at the start, for the very basic baselines by history (step 3): they differ most there.
BASELINE_HISTORY_BINS = (-1, 0, 2, 9, float("inf"))
BASELINE_HISTORY_LABELS = ("0", "1-2", "3-9", "10+")
# Diagnostics (protocol section 7): a forecast that moves this far from the format rate's changes what the
# tutor would do, for the practical size of the gains.
FORECAST_DISTANCE = 0.1
# Diagnostics (protocol section 7): the most confident errors listed per model.
CONFIDENT_ERRORS_SHOWN = 15
