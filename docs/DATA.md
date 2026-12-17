# Data

What Scholé delivered, and how and why [step 1](../report_study/step_01_build_dataset.py) turns it into the analysis tables. Numbers come from [`dataset_summary.json`](../results/report_study/step_01_build_dataset/dataset_summary.json), step 2's [`data_description.json`](../results/report_study/step_02_explore_data/data_description.json) ([section 5](#5-new-wording)) and [`text_vectors_summary.json`](../results/report_study/step_04_feature_study/text_vectors_summary.json) ([section 7](#7-text-vectors)). What a forecast may see is fixed in [protocol section 2](PROTOCOL.md#2-data).

## 1. Source

The delivery is the tutor's activity log: 29,220 delivered activities, from lesson screens (text, video, diagrams, images) to exercises in six formats, each stored as the learner saw it, with every play (answer or skip) and its time. Learners are pseudonymous, in one of four account classes: public, organization, education or research participant. The analysis reads five files of `prod/`, and never the rest (learners' free texts, demographic tables):
- `activities.jsonl`: the content as displayed, and the learner's plays of it;
- `generations.csv`: an activity's lesson subsection, learner and account class;
- `rounds.csv`: when it was shown, whether from a bank or premade, its order in the subsection;
- `curricula.csv`, `templates.csv`: the lesson's language and topic category.

## 2. From the delivery to 8,196 rows

**One row per delivered exercise: the learner's first non-skipped answer.** The tutor forecasts before showing the exercise, so the first answer is the one to forecast; later attempts mix what the learner knew with the tutor's feedback, and a skip has nothing to grade.

**The target is full credit (1) or not (0)**, by the tutor's own rules ([`grade_first_attempts.py`](../forecasting/data/grade_first_attempts.py)):
- multiple choice: the right option;
- fill in the blank, categorization, matching: every blank, item or pair right;
- sequencing: the exact order;
- open answer: marked correct by the tutor's language-model grader.

Full credit is what the tutor acts on, and a softer target would not mean the same across formats: multiple choice and open answers have one part, while in categorization 64% of first answers are partly right ([step 2](../report_study/RESULTS.md#step-2-explore-the-data)).

**Partial credit**, the share of an answer's parts answered right, is never a target; the feature study's extended history reads it for *earlier* answers. Open answers keep the grader's verdict, so the label also records grading choices, typing slips and unclear wording ([protocol section 11](PROTOCOL.md#11-ethical-risk)).

**What is left out, and why.** A row needs a right answer, a first answer, and content that can be graded and shown as the learner saw it:

| Left out | Activities | Why |
| --- | ---: | --- |
| Not a graded exercise (text, video, role-play, other) | 18,286 | No answer to forecast |
| Decision-tree exercises | 1,344 | No right answer |
| Never answered, or only skipped | 1,345 | No first answer |
| Categorization: an item or category has no text | 34 | Incomplete, cannot be shown reliably |
| Categorization: two categories share an id with different texts | 8 | Right category ambiguous |
| Fill in the blank: the answer is not among the options | 3 | Cannot be graded |
| Fill in the blank: the chosen option's text appears twice with two keys | 1 | Grade ambiguous |
| Fill in the blank: another option's text appears twice with two keys | 1 | Two identical options with different keys |
| Sequencing: an item has no text | 2 | Incomplete |

Each of the 49 content exclusions has a named reason in the code and the step's summary: nothing is dropped silently. This leaves **8,196 first attempts from 714 learners**.

## 3. Groups and folds

- **Development**: 571 learners, 6,725 activities, for every choice by cross-validation.
- **Test**: 143 learners, 1,471 activities, scored once in step 8.

**Whole learners.** All of a learner's answers are in one group and one fold: the tutor meets new learners, and one learner's answers are not independent.

**Draws by number of activities, never by outcome or text** ([`learner_groups.py`](../forecasting/data/learner_groups.py)), in four bins (1, 2–4, 5–10, 11+), seed 2027: histories, the strongest input, are mixed alike everywhere, and no draw can favour a model.

**Scholé's evaluation group stays in development.**
- **Why it stays.** Scholé's starting code had been evaluated on 111 learners, whose outcomes were therefore already read, so they stay in development. Step 1 finds them by rerunning that code's rule and seed, which skipped research accounts.
- **Why it is completed.** Left at 111, the group would hold no research participant, and a test drawn from the rest would be richer in them. So the group is completed to 143 learners (20%, the size of the test) with 32 learners drawn by bin among the skipped accounts (all research participants).
- **The test** then draws 143 learners by bin from the rest. Research participants are 131 of 571 development learners (23%) and 30 of 143 test learners (21%), and the bins have nearly the same shares ([step 1](../report_study/RESULTS.md#step-1-build-the-dataset)).

**Test outcomes apart**: in their own file, read only through [`test_forecasts.py`](../forecasting/evaluation/test_forecasts.py), by step 8 and by the language models' test package (the encrypted file of rows and splits sent to the GPU cluster, [section 9](#9-data-sent-to-the-gpu-cluster)), where, like every outcome, they serve as history for the learner's later answers.

**Folds.** 5 development folds of 114 or 115 learners, by the same bins. Each outer split scores one fold and fits on four; each of its 4 inner splits scores one of those four and fits on three. Settings are chosen using the inner splits. The outer score evaluates the tuning procedure on the held-out fold.

## 4. History: what was known when the exercise was shown

The history is the learner's answers **submitted before the exercise was shown**, the moment of the forecast. Cutting at the answer instead differs for 10 rows, where the learner answered another exercise in between, and would show an outcome the tutor could not have known. Lesson screens are cut the same way.

## 5. New wording

An activity has **new wording** in a split when its text is not close to any exercise answered by the fitting learners or in the same learner's history ([`new_wording.py`](../forecasting/data/new_wording.py)); the others are **near matches**.
- **Close**: cosine similarity of 0.93 or more between character 3–5-grams within words (scikit-learn's `char_wb`), hashed into 2¹⁸ features, after Unicode normalization, lower-casing and whitespace collapsing. This compares the wording itself: a few changed characters stay close, a paraphrase is new. Hashing fits nothing.
- **Computed per split**, since what counts as seen depends on who fits: 26 splits (5 outer, 20 inner, and the test against all development learners).

**The threshold barely matters.** A development text's highest similarity with a text the forecast could have seen has a median of 0.48, while near matches sit at 1 (98% to 100% are shown word for word to a fitting learner). New wording is 80% to 81% of development answers at any threshold from 0.80 to 0.99 (81% at 0.93) ([step 2](../report_study/RESULTS.md#step-2-explore-the-data)).

**How much is new**: 72% to 85% of the activities in the outer and inner splits; 1,140 of 1,471 (77%) in the test. New wording earns full credit more often (51% to 58% against 40% to 46%, by fold), and near matches can be forecast from others' answers to the same exercise, so every result is given apart for the two.

## 6. The prepared tables

Step 1 writes to `data/prepared/` (outside Git):
- `first_attempts.csv.gz`: one row per first attempt (below), the test rows without outcome;
- `exercise_texts.jsonl.gz`: per activity, the displayed text and its fields (stem, context, options, blank options, items, categories, matching sides), never the key, a rationale or the answer; options and items are sorted, since their stored order can reveal the key;
- `new_wording.csv.gz`: per split and scored activity, `new_wording` true or false;
- `lesson_plays.csv.gz`: one row per play of a lesson screen (below);
- `test_outcomes.csv.gz`: the test outcomes ([section 3](#3-groups-and-folds), [section 9](#9-data-sent-to-the-gpu-cluster)).

**Columns of `first_attempts.csv.gz`** (every field and its values: step 2's [`variable_catalogue.md`](../results/report_study/step_02_explore_data/variable_catalogue.md)):
- ids: `activity_id`, `learner_id`, `exercise_id` (a hash of format and displayed fields, shared by every learner shown the same text), `generation` (the lesson);
- times: `shown_at`, `submitted_at`, never inputs, only used to cut the history; `earlier_answers` ([section 4](#4-history-what-was-known-when-the-exercise-was-shown));
- `group` and `development_fold` (1–5);
- `exercise_format` and 12 more release fields (language, lesson class, topic, position and flags): the 13 fields of block S ([protocol section 4](PROTOCOL.md#4-candidate-inputs)), all known before the answer;
- `account_class` and the curriculum, lesson, section and subsection keys: for joins and error analysis, not inputs (account class is a group of the ethical check);
- `correct` (full credit) and `share_of_parts_correct` (partial credit), empty for the test.

**Lesson plays**: non-skipped viewings of text (text-statement, text-band, explanation), video, diagram (mindmap, flowchart, diagram-flowchart, quadrant-diagram) or image (image, generated-image) screens, with `learner_id`, `lesson`, `screen`, `kind`, `played_at` and, for text screens, `text`: 14,964 plays of 14,540 screens by 707 learners. A play records what was shown, not reading or attention.

## 7. Text vectors

`data/text_vectors/` (outside Git) holds, per encoder, a vector for each of the 24,088 distinct displayed strings (whole exercise, stem, context, each option), as `text_sha256` and `vectors`:
- `azure.npz`: Azure OpenAI `text-embedding-3-small`, 256 dimensions, texts sent exactly as written; part of the data;
- `e5.npz`: `intfloat/multilingual-e5-small`, 384 dimensions, prefix `query: `, unit length;
- `frozen_qwen.npz`: `Qwen/Qwen2.5-0.5B`, 896 dimensions, mean of the last hidden states.

- The last two are made on the CPU by [`compute_text_vectors.py`](../report_study/compute_text_vectors.py), with encoders at a fixed revision ([`analysis_settings.py`](../analysis_settings.py)) in `data/downloaded_models/`; no text exceeds their 512 tokens.
- A vector depends on the text only, so it is computed once for every split without leakage (scaling and principal components are fitted per split).
- Per-string vectors build every text input, options being the mean of the option vectors ([protocol section 4](PROTOCOL.md#4-candidate-inputs)); the SHA-256 keys hold no learner, answer or outcome.
- The Azure service is not exactly deterministic, so its vectors (the first for each text) are stored rather than requested again; it received only displayed strings.

## 8. Get the data

The data stay out of Git: they are large and hold learner-level tables.

**The data archive** holds all that steps 1 to 8 and the report read, so steps 5 and 6 refit nothing:
- of the delivery, the five files of `prod/` that step 1 reads ([section 1](#1-source)) and the three that describe it and its terms of use (`README.md`, `DATA_CARD.md`, `DATA_DICTIONARY.md`);
- the prepared tables, text vectors, forecasts of every step and trained models;
- the large language model's runs: code, configurations, logs and encrypted parts, never their keys, so a reader cannot rerun the checks of their import, only read the forecasts it wrote.

Under the delivery's terms, the archive is shared only with readers covered by Scholé's research NDA, who receive the archive or its address from the authors, through the storage that the NDA allows.

### Download from the restricted Google Drive folder

1. Use the restricted folder link under **Get the data** in the [README](../README.md#reproduce). Sign in to Google Drive with the same account that was granted access. If Drive asks you to request access, check the active account and contact the authors.
2. In the folder, select `first_answers_data.zip` and choose **Download**. Download the file itself so Drive delivers the original ZIP.
3. Keep the download in the approved local workspace. From the root of the code repository, run the commands below. Use the actual path to the ZIP and continue to the study commands once verification and extraction succeed.

```console
python data_archive.py fetch "path/to/first_answers_data.zip"
python run_report_study.py
python run_report_study.py 8
```

[`data_archive.py`](../data_archive.py) compares the ZIP's SHA-256 with [`data_archive.json`](../data_archive.json), then extracts the files into `data/`. The [reproduction guide](../README.md#reproduce) gives the environment setup, the supplementary study commands and the report build.

The archive maintainer can run `python data_archive.py make` to rebuild it from `data/` and record its size and SHA-256. Identical inputs produce identical archive bytes.

**Scholé's delivery** is an alternative for steps 1 to 3: copy the folder containing `prod/activities.jsonl` to `data/raw/schole_delivery/` and run `python run_report_study.py 1 2 3`. The later steps also need what only the archive holds: the Azure text vectors (`text_vectors/azure.npz`, step 4) and the language models' forecasts from their GPU runs (steps 5 to 8).

## 9. Data sent to the GPU cluster

The language models run on a GPU cluster ([`large_language_model/`](../report_study/large_language_model/README.md) for the report study's, [`language_models/`](../other_studies/complete_study/language_models/README.md) for the small ones). Apart from the data archive, their data are the only learner-level data sent off the local machine, limited to what the models read. They travel as a *package*: one encrypted file of these rows and the splits.
- **Steps 5 to 7: development rows only**, with activity id, pseudonymous learner id, fold, format, displayed text, number of earlier answers and full credit, then the splits and the recipe of [`analysis_settings.py`](../analysis_settings.py). The learner id and number of earlier answers build the history in the prompt; the fold forms the 25 splits.
- **Step 8: the test rows too**, with the same fields, full credit included, for the models refitted on all development rows: a test prompt lists the learner's earlier grades, as every model reads them ([protocol section 7](PROTOCOL.md#7-candidate-models)).
- **Encrypted both ways**, each package with its own key, kept in `data/gpu_exchange/` (outside Git), never in a bundle or log; the test key differs from the development key. Forecasts are scored locally.
