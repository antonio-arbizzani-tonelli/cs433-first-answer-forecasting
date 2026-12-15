**Differences in log loss, paired by answer** (95% learner-bootstrap interval; folds: in how many of the 5 outer folds the first model is lower)

*Ladder*

| Comparison | New wording | Folds | Near matches | All activities | Folds |
| --- | ---: | ---: | ---: | ---: | ---: |
| H (vs base rate) | −0.023 (−0.037, −0.012) | 5 | −0.057 (−0.074, −0.040) | −0.030 (−0.042, −0.019) | 5 |
| H+S (vs H) | −0.015 (−0.022, −0.008) | 5 | −0.103 (−0.119, −0.088) | −0.032 (−0.040, −0.025) | 5 |
| H+S+T (vs H+S) | 0.000 (−0.003, 0.004) | 2 | −0.040 (−0.050, −0.030) | −0.007 (−0.011, −0.003) | 4 |
| H+S+T+R (vs H+S+T) | −0.004 (−0.007, −0.001) | 4 | −0.028 (−0.037, −0.019) | −0.008 (−0.012, −0.005) | 5 |
| H+S+T+R+L (vs H+S+T+R) | 0.003 (0.001, 0.006) | 0 | 0.000 (−0.002, 0.003) | 0.003 (0.001, 0.005) | 0 |

*Each block alone, vs the base rate*

| Comparison | New wording | Folds | Near matches | All activities | Folds |
| --- | ---: | ---: | ---: | ---: | ---: |
| S alone | −0.017 (−0.026, −0.009) | 5 | −0.136 (−0.161, −0.111) | −0.040 (−0.050, −0.030) | 5 |
| T alone | −0.012 (−0.019, −0.004) | 5 | −0.159 (−0.186, −0.131) | −0.040 (−0.050, −0.030) | 5 |
| R alone | −0.006 (−0.011, −0.002) | 5 | −0.207 (−0.240, −0.174) | −0.045 (−0.056, −0.035) | 5 |
| L alone | 0.003 (−0.003, 0.008) | 1 | −0.015 (−0.025, −0.006) | −0.001 (−0.006, 0.004) | 2 |

*Alternatives, each replacing its block in H+S+T+R+L*

| Comparison | New wording | Folds | Near matches | All activities | Folds |
| --- | ---: | ---: | ---: | ---: | ---: |
| H: extended history (21 features) | −0.004 (−0.007, −0.001) | 4 | 0.000 (−0.005, 0.004) | −0.003 (−0.006, 0.000) | 4 |
| S: extended structure (18 quantities) | −0.001 (−0.003, 0.001) | 4 | 0.000 (−0.002, 0.001) | −0.001 (−0.002, 0.001) | 4 |
| T: TF-IDF instead of E5 | −0.001 (−0.004, 0.001) | 3 | −0.001 (−0.009, 0.006) | −0.001 (−0.003, 0.001) | 2 |
| T: Azure instead of E5 | 0.000 (−0.003, 0.002) | 2 | 0.000 (−0.003, 0.003) | 0.000 (−0.003, 0.002) | 3 |
| T: frozen Qwen instead of E5 | 0.001 (−0.001, 0.004) | 2 | 0.003 (−0.002, 0.008) | 0.002 (−0.001, 0.004) | 1 |
| T: whole exercise instead of three fields | 0.000 (−0.003, 0.002) | 3 | 0.003 (−0.001, 0.007) | 0.000 (−0.002, 0.002) | 2 |
| T: stem instead of three fields | −0.001 (−0.003, 0.001) | 3 | 0.003 (−0.001, 0.007) | 0.000 (−0.002, 0.002) | 2 |
| R: same-wording prior instead of neighbours | 0.001 (−0.002, 0.003) | 1 | −0.003 (−0.008, 0.002) | 0.000 (−0.002, 0.002) | 2 |
| R: level-matched neighbours | 0.001 (0.000, 0.003) | 1 | −0.001 (−0.006, 0.004) | 0.001 (−0.001, 0.003) | 1 |

*Against the very basic baselines*

| Comparison | New wording | Folds | Near matches | All activities | Folds |
| --- | ---: | ---: | ---: | ---: | ---: |
| H (vs learner rate) | −0.017 (−0.026, −0.008) | 5 | −0.037 (−0.052, −0.022) | −0.021 (−0.028, −0.013) | 5 |
| H+S (vs format rate) | −0.021 (−0.034, −0.010) | 5 | −0.058 (−0.079, −0.039) | −0.028 (−0.040, −0.018) | 5 |

*Ladder with each set's C chosen on the inner splits*

| Comparison | New wording | Folds | Near matches | All activities | Folds |
| --- | ---: | ---: | ---: | ---: | ---: |
| H, C chosen (vs base rate) | −0.024 (−0.037, −0.013) | 5 | −0.051 (−0.066, −0.036) | −0.029 (−0.040, −0.020) | 5 |
| H+S, C chosen (vs H, C chosen) | −0.017 (−0.022, −0.011) | 5 | −0.097 (−0.111, −0.082) | −0.032 (−0.038, −0.026) | 5 |
| H+S+T, C chosen (vs H+S, C chosen) | 0.000 (−0.003, 0.003) | 4 | −0.026 (−0.035, −0.018) | −0.005 (−0.008, −0.002) | 5 |
| H+S+T+R, C chosen (vs H+S+T, C chosen) | −0.003 (−0.005, 0.000) | 4 | −0.049 (−0.061, −0.038) | −0.012 (−0.015, −0.008) | 5 |
| H+S+T+R+L, C chosen (vs H+S+T+R, C chosen) | 0.002 (0.000, 0.004) | 1 | 0.005 (0.002, 0.009) | 0.002 (0.001, 0.004) | 1 |

*Each block left out of H+S+T+R+L, and S+T vs S*

| Comparison | New wording | Folds | Near matches | All activities | Folds |
| --- | ---: | ---: | ---: | ---: | ---: |
| H+S+T+R+L without H (vs H+S+T+R+L) | 0.021 (0.009, 0.035) | 0 | 0.024 (0.010, 0.041) | 0.022 (0.011, 0.034) | 0 |
| H+S+T+R+L without S (vs H+S+T+R+L) | 0.003 (−0.001, 0.007) | 0 | 0.000 (−0.004, 0.004) | 0.002 (−0.001, 0.006) | 0 |
| H+S+T+R+L without T (vs H+S+T+R+L) | 0.000 (−0.003, 0.002) | 3 | 0.002 (−0.003, 0.006) | 0.000 (−0.002, 0.002) | 2 |
| H+S+T+R+L without R (vs H+S+T+R+L) | 0.004 (0.001, 0.007) | 1 | 0.028 (0.019, 0.037) | 0.009 (0.005, 0.012) | 0 |
| H+S+T+R+L without L (vs H+S+T+R+L) | −0.003 (−0.006, −0.001) | 5 | 0.000 (−0.003, 0.002) | −0.003 (−0.005, −0.001) | 5 |
| S+T (vs S) | 0.001 (−0.003, 0.005) | 2 | −0.039 (−0.050, −0.028) | −0.007 (−0.010, −0.003) | 4 |

*Block R added to H+S+T, on new wording, by whether a fitting row has the same stem*

| New-wording answers | Answers | Difference | Folds |
| --- | ---: | ---: | ---: |
| stem also in the fitting rows | 411 | −0.006 (−0.020, 0.009) | 3 |
| stem not in the fitting rows | 5,019 | −0.004 (−0.006, −0.001) | 4 |

*C chosen on the inner splits, by outer fold* (grid from 0.0001 to 10)

| Input set | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| H | 0.003 | 0.003 | 0.003 | 0.003 | 0.003 |
| H+S | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 |
| H+S+T | 0.003 | 0.003 | 0.003 | 0.01 | 0.01 |
| H+S+T+R | 0.01 | 0.003 | 0.01 | 0.01 | 0.01 |
| H+S+T+R+L | 0.003 | 0.003 | 0.003 | 0.003 | 0.01 |

*Text and other learners added, on new wording, by exercise format*

| Format | Answers | H+S+T vs H+S | Folds | H+S+T+R vs H+S+T | Folds |
| --- | ---: | ---: | ---: | ---: | ---: |
| categorization | 827 | −0.008 (−0.019, 0.003) | 4 | −0.009 (−0.017, −0.001) | 4 |
| fill in the blank | 897 | 0.004 (−0.002, 0.011) | 0 | 0.000 (−0.004, 0.005) | 3 |
| matching | 767 | 0.001 (−0.007, 0.010) | 2 | 0.002 (−0.007, 0.010) | 1 |
| multiple choice | 632 | 0.004 (−0.008, 0.016) | 3 | −0.005 (−0.013, 0.003) | 4 |
| open answer | 1,989 | −0.001 (−0.006, 0.004) | 2 | −0.005 (−0.009, −0.001) | 5 |
| sequencing | 318 | 0.010 (−0.003, 0.022) | 2 | −0.002 (−0.013, 0.010) | 3 |

*Text and other learners added, on new wording, by exercise kind*

| Exercise kind | Answers | H+S+T vs H+S | Folds | H+S+T+R vs H+S+T | Folds |
| --- | ---: | ---: | ---: | ---: | ---: |
| choose one answer | 650 | 0.003 (−0.009, 0.015) | 3 | −0.005 (−0.013, 0.003) | 4 |
| several parts | 2,791 | 0.001 (−0.004, 0.005) | 2 | −0.002 (−0.006, 0.002) | 4 |
| write the answer | 1,989 | −0.001 (−0.006, 0.004) | 2 | −0.005 (−0.009, −0.001) | 5 |

**Scores of every model** (5 outer folds pooled; AUC: mean over the folds)

| Model | Log loss, new wording | Log loss, near matches | Log loss, all | AUC, new wording | AUC, all | Calibration error, new wording | RMSE, new wording | RMSE, all | Accuracy, new wording | Accuracy, all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base rate | 0.691 | 0.701 | 0.693 | 0.500 | 0.500 | 0.024 | 0.499 | 0.500 | 0.544 | 0.521 |
| learner rate | 0.684 | 0.681 | 0.684 | 0.582 | 0.592 | 0.053 | 0.496 | 0.495 | 0.560 | 0.561 |
| format rate | 0.673 | 0.599 | 0.658 | 0.602 | 0.642 | 0.038 | 0.490 | 0.483 | 0.556 | 0.586 |
| H | 0.668 | 0.644 | 0.663 | 0.614 | 0.630 | 0.026 | 0.487 | 0.485 | 0.587 | 0.594 |
| H+S | 0.652 | 0.541 | 0.631 | 0.655 | 0.695 | 0.023 | 0.480 | 0.469 | 0.616 | 0.640 |
| H+S+T | 0.653 | 0.501 | 0.623 | 0.656 | 0.704 | 0.026 | 0.480 | 0.466 | 0.614 | 0.643 |
| H+S+T+R | 0.649 | 0.473 | 0.615 | 0.663 | 0.714 | 0.019 | 0.478 | 0.463 | 0.620 | 0.651 |
| H+S+T+R+L | 0.652 | 0.473 | 0.618 | 0.657 | 0.711 | 0.023 | 0.480 | 0.464 | 0.617 | 0.649 |
| S | 0.674 | 0.565 | 0.653 | 0.600 | 0.652 | 0.045 | 0.490 | 0.480 | 0.563 | 0.594 |
| T | 0.679 | 0.542 | 0.653 | 0.585 | 0.646 | 0.030 | 0.493 | 0.481 | 0.560 | 0.594 |
| R | 0.685 | 0.493 | 0.648 | 0.561 | 0.641 | 0.009 | 0.496 | 0.479 | 0.558 | 0.600 |
| L | 0.694 | 0.686 | 0.692 | 0.525 | 0.542 | 0.034 | 0.500 | 0.499 | 0.526 | 0.528 |
| S+T | 0.675 | 0.526 | 0.646 | 0.604 | 0.663 | 0.032 | 0.491 | 0.477 | 0.577 | 0.612 |
| H+S+T+R+L without H | 0.673 | 0.497 | 0.639 | 0.613 | 0.677 | 0.038 | 0.490 | 0.474 | 0.580 | 0.618 |
| H+S+T+R+L without S | 0.655 | 0.473 | 0.620 | 0.648 | 0.705 | 0.026 | 0.481 | 0.465 | 0.605 | 0.640 |
| H+S+T+R+L without T | 0.652 | 0.475 | 0.618 | 0.655 | 0.710 | 0.022 | 0.480 | 0.464 | 0.613 | 0.647 |
| H+S+T+R+L without R | 0.656 | 0.501 | 0.626 | 0.651 | 0.700 | 0.028 | 0.481 | 0.468 | 0.612 | 0.642 |
| H+S+T+R+L without L | 0.649 | 0.473 | 0.615 | 0.663 | 0.714 | 0.019 | 0.478 | 0.463 | 0.620 | 0.651 |
| H: extended history (21 features) | 0.648 | 0.473 | 0.614 | 0.663 | 0.715 | 0.035 | 0.478 | 0.462 | 0.612 | 0.645 |
| S: extended structure (18 quantities) | 0.651 | 0.473 | 0.617 | 0.659 | 0.712 | 0.027 | 0.479 | 0.463 | 0.617 | 0.650 |
| T: TF-IDF instead of E5 | 0.651 | 0.472 | 0.617 | 0.657 | 0.711 | 0.018 | 0.479 | 0.464 | 0.618 | 0.652 |
| T: Azure instead of E5 | 0.652 | 0.473 | 0.617 | 0.657 | 0.711 | 0.026 | 0.479 | 0.464 | 0.615 | 0.647 |
| T: frozen Qwen instead of E5 | 0.654 | 0.476 | 0.619 | 0.655 | 0.709 | 0.026 | 0.480 | 0.465 | 0.614 | 0.648 |
| T: whole exercise instead of three fields | 0.652 | 0.476 | 0.618 | 0.657 | 0.710 | 0.021 | 0.479 | 0.464 | 0.615 | 0.649 |
| T: stem instead of three fields | 0.651 | 0.476 | 0.618 | 0.658 | 0.711 | 0.020 | 0.479 | 0.464 | 0.617 | 0.651 |
| R: same-wording prior instead of neighbours | 0.653 | 0.470 | 0.618 | 0.654 | 0.709 | 0.018 | 0.480 | 0.464 | 0.616 | 0.649 |
| R: level-matched neighbours | 0.654 | 0.472 | 0.619 | 0.655 | 0.710 | 0.021 | 0.480 | 0.464 | 0.616 | 0.650 |
| H, C chosen | 0.667 | 0.650 | 0.664 | 0.615 | 0.630 | 0.023 | 0.487 | 0.486 | 0.581 | 0.589 |
| H+S, C chosen | 0.650 | 0.553 | 0.631 | 0.655 | 0.694 | 0.013 | 0.479 | 0.470 | 0.617 | 0.639 |
| H+S+T, C chosen | 0.650 | 0.527 | 0.626 | 0.655 | 0.699 | 0.022 | 0.479 | 0.468 | 0.612 | 0.638 |
| H+S+T+R, C chosen | 0.647 | 0.478 | 0.614 | 0.663 | 0.714 | 0.014 | 0.477 | 0.462 | 0.620 | 0.651 |
| H+S+T+R+L, C chosen | 0.649 | 0.483 | 0.617 | 0.660 | 0.712 | 0.016 | 0.478 | 0.463 | 0.615 | 0.649 |

**The 15 numeric features most associated with full credit** (Spearman ρ on the scored rows of each outer fold, mean of the 5 folds; rows without a value left out)

| Feature | Mean ρ | Range over folds | Same sign in all folds | Rows with a value |
| --- | ---: | ---: | :---: | ---: |
| S extended: log_possible_answers | −0.302 | −0.349 to −0.269 | yes | 69% |
| R: neighbour_success_rate | 0.246 | 0.192 to 0.313 | yes | 100% |
| H: success_rate_same_format | 0.208 | 0.178 to 0.250 | yes | 100% |
| S extended: log_choices_per_part | 0.206 | 0.173 to 0.285 | yes | 69% |
| H extended: success_rate_on_similar_earlier | 0.179 | 0.165 to 0.193 | yes | 100% |
| H: success_rate_same_lesson | 0.164 | 0.133 to 0.199 | yes | 100% |
| H: success_rate | 0.159 | 0.147 to 0.186 | yes | 100% |
| H extended: mean_partial_credit | 0.153 | 0.100 to 0.191 | yes | 100% |
| H extended: success_rate_decayed | 0.150 | 0.130 to 0.190 | yes | 100% |
| S extended: log_parts | −0.149 | −0.218 to −0.122 | yes | 100% |
| H: success_rate_last_five | 0.145 | 0.123 to 0.193 | yes | 100% |
| S extended: max_word_overlap_between_options | 0.131 | 0.094 to 0.180 | yes | 29% |
| S extended: log_context_words | −0.127 | −0.184 to −0.105 | yes | 100% |
| S: options_present | 0.111 | 0.090 to 0.162 | yes | 100% |
| H extended: log_success_streak | 0.110 | 0.058 to 0.139 | yes | 100% |

**Pairs of numeric features with |ρ| ≥ 0.7** (blocks H, S, R and L; Spearman ρ on the scored rows of each outer fold, mean of the 5 folds; every pair in feature_correlations.png)

| Feature | Feature | Mean ρ |
| --- | --- | ---: |
| S: lesson_missing | S: language_missing | 1.000 |
| S: context_present | S: options_present | −0.995 |
| L: log_text_screens | L: log_plays | 0.989 |
| S: options_present | S: log_options | 0.983 |
| S: log_characters | S: log_words | 0.979 |
| S: context_present | S: log_options | −0.978 |
| H: log_answers | L: log_text_screens | 0.913 |
| H: log_answers | L: log_plays | 0.907 |
| L: max_word_overlap_with_text_screens | L: max_word_overlap_with_same_lesson_screens | 0.904 |
| H: success_rate | H: success_rate_same_lesson | 0.863 |
| H: log_answers_same_lesson | L: log_same_lesson_screens | 0.837 |
| H: log_answers | H: log_answers_last_five | 0.834 |
| L: log_video_screens | L: log_plays | 0.833 |
| H: success_rate_last_five | H: success_rate_same_lesson | 0.820 |
| H: log_answers | H: log_answers_same_format | 0.819 |
| H: success_rate | H: success_rate_last_five | 0.800 |
| S: lesson_missing | S: subsection_position_missing | 0.798 |
| S: language_missing | S: subsection_position_missing | 0.798 |
| L: log_text_screens | L: log_video_screens | 0.788 |
| S: log_options | S: log_blanks | 0.769 |
| H: log_answers_same_format | L: log_text_screens | 0.764 |
| H: log_answers_same_format | L: log_plays | 0.757 |
| L: log_text_screens | L: share_of_exercise_words_seen_in_lessons | 0.754 |
| H: log_answers_last_five | L: log_text_screens | 0.752 |
| H: log_answers | L: log_video_screens | 0.752 |
| H: log_answers_last_five | L: log_plays | 0.748 |
| L: log_plays | L: share_of_exercise_words_seen_in_lessons | 0.730 |
| H: log_answers_same_lesson | S: section_order | 0.721 |
| H: log_answers_last_five | H: log_answers_same_lesson | 0.703 |
