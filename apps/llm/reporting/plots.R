#!/usr/bin/env Rscript
# Part 3 figures in R (ggplot2), drawn from the evaluation files the Python pipeline saves.
#
# Reads (made by python -m apps.llm.evaluation.score):
#   data/evaluation/results_<level>.json    mean score of every model on every metric
#   data/evaluation/per_query_<level>.csv   nDCG@5 and MRR of every model on every Study query
#   data/Study.json                         Easy / Medium / Hard label of every Study query
#
# Run from the repository root (no GPU needed, takes seconds):
#   Rscript apps/llm/reporting/plots.R
#   Rscript apps/llm/reporting/plots.R <eval_dir> <out_dir> <study_json>     # other locations
#
# Saves <out_dir> (default data/evaluation/figures_r/), each as .pdf (paper) and .png (slides):
#   ndcg5_by_model                     nDCG@5 per model, paragraph and paper level side by side
#   metrics_heatmap_<level>            every metric for every model, shaded by how close it is to the best
#   mrr_by_difficulty_<level>          MRR per model for Easy, Medium and Hard queries
#   per_query_vs_splade_<level>        every Study query: each Part 3 model against fine-tuned SPLADE
#   win_tie_loss_<level>               queries where each model beats, ties or loses to fine-tuned SPLADE (nDCG@5)
#
# No titles inside the images: the caption goes under the figure in LaTeX (Part 2 feedback).
# Packages: ggplot2, jsonlite, dplyr, tidyr  (install.packages(c("ggplot2", "jsonlite", "dplyr", "tidyr")))

suppressPackageStartupMessages({
  library(ggplot2)
  library(jsonlite)
  library(dplyr)
  library(tidyr)
})

args <- commandArgs(trailingOnly = TRUE)
eval_dir   <- if (length(args) >= 1) args[1] else "data/evaluation"
out_dir    <- if (length(args) >= 2) args[2] else file.path(eval_dir, "figures_r")
study_json <- if (length(args) >= 3) args[3] else "data/Study.json"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

LEVELS <- c("paragraph", "paper")
BASELINE <- "SPLADE-ft"                       # best Part 2 model: what every Part 3 model is compared with

# Model keys as they appear in the evaluation files, in chart order, with short and full names.
MODELS <- c("BM25", "SPLADE-ft", "Model1", "Model2", "Model3", "Model4")
SHORT <- c("BM25" = "BM25\n(Part 1)", "SPLADE-ft" = "SPLADE ft\n(Part 2)",
           "Model1" = "Model 1\nquestion exp.", "Model2" = "Model 2\nreranking",
           "Model3" = "Model 3\nparagraph exp.", "Model4" = "Workflow 4\ncombined")
FULL <- c("BM25" = "BM25 (Part 1)", "SPLADE-ft" = "Fine-tuned SPLADE (Part 2)",
          "Model1" = "Model 1: question expansion", "Model2" = "Model 2: reranking",
          "Model3" = "Model 3: paragraph expansion", "Model4" = "Workflow 4: all three")
# One fixed color per model in every figure (a categorical palette checked for color-blind readers).
COLORS <- c("BM25" = "#257de0", "SPLADE-ft" = "#f47230", "Model1" = "#00b894",
            "Model2" = "#f2a600", "Model3" = "#ee7fac", "Model4" = "#008a17")
DIFF_COLORS <- c("Easy" = "#257de0", "Medium" = "#f47230", "Hard" = "#00b894")
METRICS <- c("ndcg (any)" = "nDCG", "ndcg@5 (any)" = "nDCG@5", "mrr (any)" = "MRR",
             "precision@5 (any)" = "P@5", "precision@10 (any)" = "P@10",
             "mrr (full)" = "MRR\n(full)", "precision@5 (full)" = "P@5\n(full)")

INK <- "#191919"
INK_2 <- "#666666"
theme_part3 <- function() {
  theme_minimal(base_size = 9) +
    theme(text = element_text(color = INK),
          axis.text = element_text(color = INK_2),
          axis.title = element_text(color = INK_2),
          legend.text = element_text(color = INK_2),
          legend.title = element_blank(),
          legend.position = "bottom",
          panel.grid.major.x = element_blank(),
          panel.grid.minor = element_blank(),
          panel.grid.major.y = element_line(color = "#e7e7e7", linewidth = 0.3),
          strip.text = element_text(color = INK, face = "bold", size = 9),
          plot.background = element_rect(fill = "white", color = NA))
}

save_fig <- function(plot, name, width = 7, height = 3.4) {
  for (ext in c("pdf", "png")) {
    ggsave(file.path(out_dir, paste0(name, ".", ext)), plot, width = width, height = height,
           dpi = 200, bg = "white")
  }
  cat("Saved", file.path(out_dir, name), "(.pdf, .png)\n")
}

# ------------------------------------------------------------------ loading

read_scores <- function(level) {
  path <- file.path(eval_dir, paste0("results_", level, ".json"))
  if (!file.exists(path)) stop("Missing ", path, ": run python -m apps.llm.evaluation.score first")
  res <- fromJSON(path, simplifyVector = FALSE)
  bind_rows(lapply(names(res$scores), function(m) {
    s <- res$scores[[m]]
    tibble(model = m, metric = names(s), value = unlist(s, use.names = FALSE))
  })) %>%
    filter(model %in% MODELS, metric %in% names(METRICS)) %>%
    mutate(level = level)
}

read_per_query <- function(level, labels) {
  path <- file.path(eval_dir, paste0("per_query_", level, ".csv"))
  if (!file.exists(path)) stop("Missing ", path, ": run python -m apps.llm.evaluation.score first")
  read.csv(path, check.names = FALSE, colClasses = c(query_id = "character")) %>%
    pivot_longer(-query_id, names_to = c("model", "metric"), names_sep = " ", values_to = "value") %>%
    filter(model %in% MODELS) %>%
    left_join(labels, by = "query_id") %>%
    mutate(level = level)
}

study <- fromJSON(study_json)
labels <- tibble(query_id = as.character(study$query_id),
                 difficulty = factor(study$label, levels = c("Easy", "Medium", "Hard")))

scores <- bind_rows(lapply(LEVELS, read_scores))
per_query <- bind_rows(lapply(LEVELS, read_per_query, labels = labels))
present <- intersect(MODELS, unique(scores$model))          # Workflow 4 may be absent
part3 <- setdiff(present, c("BM25", BASELINE))
level_names <- c("paragraph" = "Paragraph level", "paper" = "Paper level")

# ------------------------------------------------------------------ 1. nDCG@5 per model, both levels

d1 <- scores %>%
  filter(metric == "ndcg@5 (any)") %>%
  mutate(model = factor(model, levels = present),
         level = factor(level_names[level], levels = level_names))
p1 <- ggplot(d1, aes(model, value, fill = model)) +
  geom_col(width = 0.7) +
  geom_text(aes(label = sprintf("%.3f", value)), vjust = -0.4, size = 2.6, color = INK) +
  facet_wrap(~level) +
  scale_fill_manual(values = COLORS, guide = "none") +
  scale_x_discrete(labels = SHORT) +
  scale_y_continuous(limits = c(0, 1), expand = expansion(mult = c(0, 0.02))) +
  labs(x = NULL, y = "nDCG@5 (Study)") +
  theme_part3() +
  theme(axis.text.x = element_text(size = 6.5))
save_fig(p1, "ndcg5_by_model", width = 7.5, height = 3.2)

for (lv in LEVELS) {
  # ---------------------------------------------------------------- 2. every metric, every model
  d2 <- scores %>%
    filter(level == lv) %>%
    group_by(metric) %>%
    mutate(share_of_best = value / max(value)) %>%      # columns differ in scale (P@10 vs nDCG)
    ungroup() %>%
    mutate(model = factor(FULL[model], levels = rev(FULL[present])),
           metric = factor(METRICS[metric], levels = METRICS),
           best = share_of_best == 1)
  p2 <- ggplot(d2, aes(metric, model, fill = share_of_best)) +
    geom_tile(color = "white", linewidth = 1.5) +
    geom_text(aes(label = sprintf("%.3f", value), fontface = ifelse(best, "bold", "plain"),
                  color = share_of_best > 0.8), size = 2.7) +
    scale_fill_gradient(low = "#cce3fd", high = "#1b64be", limits = c(NA, 1),
                        labels = function(x) paste0(round(100 * x), "%"),
                        name = "Share of the best score in its column") +
    scale_color_manual(values = c("TRUE" = "white", "FALSE" = INK), guide = "none") +
    scale_x_discrete(position = "top") +
    labs(x = NULL, y = NULL) +
    theme_part3() +
    theme(panel.grid = element_blank(), legend.title = element_text(color = INK_2, size = 7),
          legend.key.height = unit(0.25, "cm"), legend.key.width = unit(1.2, "cm"))
  save_fig(p2, paste0("metrics_heatmap_", lv), width = 7, height = 2.9)

  # ---------------------------------------------------------------- 3. MRR by difficulty
  counts <- labels %>% count(difficulty)
  diff_names <- setNames(paste0(counts$difficulty, "\n(n = ", counts$n, ")"), counts$difficulty)
  d3 <- per_query %>%
    filter(level == lv, metric == "mrr", !is.na(difficulty)) %>%
    group_by(model, difficulty) %>%
    summarise(mrr = mean(value), .groups = "drop") %>%
    mutate(model = factor(model, levels = present))
  p3 <- ggplot(d3, aes(difficulty, mrr, fill = model)) +
    geom_col(position = position_dodge(width = 0.85), width = 0.78) +
    geom_text(aes(label = sprintf("%.2f", mrr)), position = position_dodge(width = 0.85),
              vjust = -0.4, size = 2.1, color = INK) +
    scale_fill_manual(values = COLORS, labels = FULL) +
    scale_x_discrete(labels = diff_names) +
    scale_y_continuous(limits = c(0, 1.05), expand = expansion(mult = c(0, 0))) +
    labs(x = NULL, y = "MRR (Relevant + Partially Relevant)") +
    guides(fill = guide_legend(nrow = 2)) +
    theme_part3()
  save_fig(p3, paste0("mrr_by_difficulty_", lv), width = 7, height = 3.6)

  # ---------------------------------------------------------------- 4. per query vs fine-tuned SPLADE
  wide <- per_query %>%
    filter(level == lv, metric == "ndcg@5") %>%
    select(query_id, difficulty, model, value) %>%
    pivot_wider(names_from = model, values_from = value)
  d4 <- bind_rows(lapply(part3, function(m) {
    tibble(query_id = wide$query_id, difficulty = wide$difficulty,
           baseline = wide[[BASELINE]], model_score = wide[[m]], model = m)
  })) %>%
    mutate(model = factor(FULL[model], levels = FULL[part3]))
  tallies <- d4 %>%
    group_by(model) %>%
    summarise(label = sprintf("better on %d\nworse on %d", sum(model_score > baseline),
                              sum(model_score < baseline)), .groups = "drop")
  p4 <- ggplot(d4, aes(baseline, model_score, color = difficulty)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "#c2c2c2", linewidth = 0.4) +
    geom_point(position = position_jitter(width = 0.012, height = 0.012, seed = 42),
               size = 1.1, alpha = 0.7) +
    geom_label(data = tallies, aes(x = 0.02, y = 0.98, label = label), inherit.aes = FALSE,
               hjust = 0, vjust = 1, size = 2.4, color = INK_2, fill = "white",
               linewidth = 0, alpha = 0.9) +
    facet_wrap(~model, nrow = 1) +
    scale_color_manual(values = DIFF_COLORS) +
    coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
    labs(x = "Fine-tuned SPLADE (Part 2) nDCG@5", y = "Part 3 model nDCG@5") +
    theme_part3() +
    theme(panel.grid.major.x = element_line(color = "#e7e7e7", linewidth = 0.3),
          strip.text = element_text(size = 7))
  save_fig(p4, paste0("per_query_vs_splade_", lv), width = 7.5, height = 2.9)

  # ---------------------------------------------------------------- 5. win / tie / loss vs fine-tuned SPLADE
  d5 <- per_query %>%
    filter(level == lv, metric == "ndcg@5") %>%          # same metric as the paper's win/loss counts
    select(query_id, model, value) %>%
    pivot_wider(names_from = model, values_from = value) %>%
    pivot_longer(all_of(part3), names_to = "model", values_to = "score") %>%
    mutate(outcome = case_when(score > .data[[BASELINE]] ~ "Better than SPLADE",
                               score < .data[[BASELINE]] ~ "Worse than SPLADE",
                               TRUE ~ "Same as SPLADE")) %>%
    count(model, outcome) %>%
    mutate(outcome = factor(outcome, levels = c("Worse than SPLADE", "Same as SPLADE", "Better than SPLADE")),
           model = factor(FULL[model], levels = rev(FULL[part3])))
  p5 <- ggplot(d5, aes(n, model, fill = outcome)) +
    geom_col(width = 0.65, color = "white", linewidth = 0.6) +
    geom_text(aes(label = n, color = outcome), position = position_stack(vjust = 0.5), size = 2.6) +
    scale_fill_manual(values = c("Better than SPLADE" = "#257de0", "Same as SPLADE" = "#efefef",
                                 "Worse than SPLADE" = "#ec4647"),
                      breaks = c("Better than SPLADE", "Same as SPLADE", "Worse than SPLADE")) +
    scale_color_manual(values = c("Better than SPLADE" = "white", "Same as SPLADE" = INK,
                                  "Worse than SPLADE" = "white"), guide = "none") +
    scale_x_continuous(expand = expansion(mult = c(0, 0.01))) +
    labs(x = "Study queries (nDCG@5 compared with fine-tuned SPLADE)", y = NULL) +
    theme_part3() +
    theme(panel.grid.major.y = element_blank(),
          panel.grid.major.x = element_line(color = "#e7e7e7", linewidth = 0.3))
  save_fig(p5, paste0("win_tie_loss_", lv), width = 7, height = 2.4)
}

cat("Done:", out_dir, "\n")
