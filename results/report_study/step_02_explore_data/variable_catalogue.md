# The fields of the table (6,725 development first answers)

Written by step 2. Kind: outcome, identifier, category, number or flag (yes/no). Missing: share of development rows without a value. The text of every exercise is a separate table, read by blocks S, T and R.

| Field | Meaning | Kind | Values in development | Missing | Use in the study |
| --- | --- | --- | --- | ---: | --- |
| `correct` | Full credit on the learner's first answer (1) or not (0) | outcome | mean 0.521 | 0.0% | the outcome every forecast predicts |
| `share_of_parts_correct` | Share of the answer's parts that are right (partial credit) | outcome | mean 0.663 | 0.0% | never a target; the extended history of step 4 reads it for earlier answers |
| `learner_id` | Anonymous learner | identifier | 571 distinct | 0.0% | groups and folds; the learner bootstrap resamples it |
| `exercise_id` | The displayed exercise (format and text) | identifier | 5,479 distinct | 0.0% | near matches, the exercise rate, block R |
| `exercise_format` | Multiple choice, fill in the blank, categorization, matching, sequencing, open answer | category | 6 values; most common: open answer 31%, categorization 19%, fill in the blank 15% | 0.0% | block S |
| `language` | Language of the lesson | category | 3 values; most common: en 96%, es 4%, de 0% | 1.6% | block S |
| `lesson_class` | Kind of lesson in Scholé's release (public catalogue, research study, sample, generated) | category | 6 values; most common: public catalogue 55%, research study 27%, public sample 12% | 0.0% | block S |
| `topic_category` | Topic of the lesson's template | category | 17 values; most common: Agentic AI 28%, Study 27%, Generative AI 26% | 1.6% | block S |
| `account_class` | Kind of account (public, organisation, education, research participant) | category | 4 values; most common: public 44%, organisation account 28%, research participant 27% | 0.0% | not an input; a group of the error analysis and of the fairness checks |
| `section_order` | Position of the section in the lesson | number | median 1, from 0 to 4 | 0.0% | block S |
| `subsection_position` | Position of the subsection in the lesson, as text (1.1, 1.2, ...) | category | 32 values; most common: 1.1 24%, 1.2 14%, 2.1 10% | 2.6% | not an input; whether it is missing is in block S |
| `order_in_subsection` | Position of the exercise in its subsection | number | median 3, from 0 to 17 | 0.0% | not an input; orders the rows |
| `earlier_answers` | Answers the learner submitted before the exercise was shown | number | median 9, from 0 to 129 | 0.0% | block H is built on these answers |
| `subsection_order_is_special` | The subsection's order number marks a special subsection in the release | flag | true on 0.4% | 0.0% | block S |
| `is_remedial` | The release marks the subsection as remedial | flag | true on 0.0% | 0.0% | block S |
| `added_after_start` | The release marks the subsection as added after the lesson started | flag | true on 10.1% | 0.0% | block S |
| `from_bank` | The release marks the exercise as taken from a bank | flag | true on 0.2% | 0.0% | block S |
| `premade` | The release marks the exercise as premade | flag | true on 19.5% | 0.0% | block S |
| `lesson_missing` | The lesson is not known | flag | true on 1.6% | 0.0% | block S |
| `language_missing` | The language is not known | flag | true on 1.6% | 0.0% | block S |
| `subsection_position_missing` | The subsection's position is not known | flag | true on 2.6% | 0.0% | block S |

Block S reads the 4 categories and the 9 numbers and flags marked *block S*, plus 7 simple quantities of the text (protocol section 4).
