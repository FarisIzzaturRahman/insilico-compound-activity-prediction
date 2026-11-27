#!/usr/bin/env Rscript
# ==============================================================================
# Nature-Style Publication Figure Generator (R ggplot2 + ggsci NPG + patchwork)
# Generates 300-DPI PNG (via ragg) and vector PDF copies for all ML figures
# Usage: Rscript scripts/04_render_nature_figures.R
# ==============================================================================

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(scales)
  library(patchwork)
  library(ggsci)
  library(ragg)
})

# --- Resolve repository root portably ---
get_repo_root <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) > 0) {
    script_path <- normalizePath(sub("^--file=", "", file_arg[1]), mustWork = FALSE)
    return(dirname(dirname(script_path)))
  }
  normalizePath(getwd())
}

root_dir <- get_repo_root()
d_bench  <- file.path(root_dir, "results", "benchmark")
d_val    <- file.path(root_dir, "results", "validation")
d_pred   <- file.path(root_dir, "results", "predictions")
plot_src <- file.path(root_dir, "results", "plot_source_data")
d_png    <- file.path(root_dir, "figures", "png_300dpi")
d_pdf    <- file.path(root_dir, "figures", "pdf_vector")

dir.create(d_png, recursive = TRUE, showWarnings = FALSE)
dir.create(d_pdf, recursive = TRUE, showWarnings = FALSE)

# --- Nature Publishing Group (NPG) Color Palette ---
NPG_RED    <- "#E64B35"
NPG_CYAN   <- "#4DBBD5"
NPG_TEAL   <- "#00A087"
NPG_BLUE   <- "#3C5488"
NPG_SALMON <- "#F39B7F"
NPG_SLATE  <- "#8491B4"
NPG_DARK   <- "#1A1A1A"

# --- Custom Nature Portfolio Theme ---
theme_nature <- function(base_size = 9.5, grid = "both") {
  g_major <- element_line(color = "#EAEAEA", linewidth = 0.3)
  t <- theme_classic(base_size = base_size, base_family = "sans") +
    theme(
      plot.background   = element_rect(fill = "white", color = NA),
      panel.background  = element_rect(fill = "white", color = NA),
      axis.line         = element_line(color = NPG_DARK, linewidth = 0.45),
      axis.ticks        = element_line(color = NPG_DARK, linewidth = 0.4),
      axis.ticks.length = unit(2.8, "pt"),
      axis.text         = element_text(color = NPG_DARK, size = base_size - 0.5),
      axis.title        = element_text(color = NPG_DARK, size = base_size, face = "bold"),
      plot.title        = element_text(color = NPG_DARK, size = base_size + 1.0, face = "bold", hjust = 0, margin = margin(b = 6)),
      plot.subtitle     = element_text(color = "#4A5568", size = base_size - 0.8, hjust = 0, margin = margin(b = 6)),
      legend.background = element_rect(fill = alpha("white", 0.92), color = NA),
      legend.key        = element_rect(fill = NA, color = NA),
      legend.title      = element_text(color = NPG_DARK, size = base_size - 0.8, face = "bold"),
      legend.text       = element_text(color = NPG_DARK, size = base_size - 1.0),
      plot.margin       = margin(6, 8, 6, 6, unit = "pt")
    )
  if (grid == "both") {
    t <- t + theme(panel.grid.major = g_major, panel.grid.minor = element_blank())
  } else if (grid == "y") {
    t <- t + theme(panel.grid.major.y = g_major, panel.grid.major.x = element_blank(), panel.grid.minor = element_blank())
  } else if (grid == "x") {
    t <- t + theme(panel.grid.major.x = g_major, panel.grid.major.y = element_blank(), panel.grid.minor = element_blank())
  } else {
    t <- t + theme(panel.grid = element_blank())
  }
  t
}

save_pub_plot <- function(plot_obj, png_path, pdf_path, width, height) {
  ragg::agg_png(filename = png_path, width = width, height = height, units = "in", res = 300, background = "white")
  print(plot_obj)
  dev.off()
  ggsave(filename = pdf_path, plot = plot_obj, width = width, height = height, units = "in", device = cairo_pdf, bg = "white")
}

# ==============================================================================
# FIGURE 2a: Feature Representation x Classifier CV ROC-AUC Heatmap
# ==============================================================================
bench <- read_csv(file.path(d_bench, "cv_benchmark_5features_x_6models.csv"), show_col_types = FALSE)

fset_levels <- c("MACCS", "ECFP4", "2D_Descriptors", "Hybrid_ECFP4_2D", "Hybrid_All")
fset_labels <- c("MACCS\n(166)", "ECFP4\n(1,024)", "2D Desc.\n(22)", "ECFP4+2D\n(Hybrid)", "Hybrid All\n(1,027)")

model_order <- bench %>%
  filter(Feature_Set == "Hybrid_All") %>%
  arrange(ROC_AUC) %>%
  pull(Model)

bench_plot <- bench %>%
  mutate(
    Feature_Label = factor(Feature_Set, levels = fset_levels, labels = fset_labels),
    Model         = factor(Model, levels = model_order),
    Text_Color    = ifelse(ROC_AUC >= 0.80, "white", NPG_DARK),
    Label         = sprintf("%.3f", ROC_AUC)
  )

p_fig2a <- ggplot(bench_plot, aes(x = Feature_Label, y = Model, fill = ROC_AUC)) +
  geom_tile(color = "white", linewidth = 0.9) +
  geom_text(aes(label = Label, color = Text_Color), size = 3.2, fontface = "bold", show.legend = FALSE) +
  scale_color_identity() +
  scale_fill_gradientn(
    colors = c("#F7FBFF", "#C6DBEF", "#6BAED6", "#2171B5", NPG_BLUE, "#1B2A4A"),
    limits = c(0.65, 0.90),
    oob    = squish,
    name   = "5-Fold CV\nROC-AUC",
    breaks = seq(0.65, 0.90, 0.05)
  ) +
  scale_x_discrete(expand = c(0, 0)) +
  scale_y_discrete(expand = c(0, 0)) +
  labs(
    title = "Feature representation and classifier benchmark",
    subtitle = "5-fold Bemis-Murcko scaffold-grouped CV (n = 3,829)",
    x = "Molecular feature representation",
    y = NULL
  ) +
  theme_nature(base_size = 9.5, grid = "none") +
  theme(
    axis.line = element_blank(),
    axis.ticks = element_blank(),
    axis.text.x = element_text(size = 8.4, margin = margin(t = 4)),
    axis.text.y = element_text(size = 8.8, face = "bold", margin = margin(r = 4)),
    legend.position = "right",
    legend.key.height = unit(24, "pt"),
    legend.key.width  = unit(8, "pt")
  )

save_pub_plot(
  p_fig2a,
  file.path(d_png, "Fig2a_Feature_Model_Benchmark_Heatmap.png"),
  file.path(d_pdf, "Fig2a_Feature_Model_Benchmark_Heatmap.pdf"),
  width = 5.8, height = 3.8
)

# ==============================================================================
# FIGURE 2b: ROC Validation Curves (CV, Scaffold Test, Temporal, Y-Rand)
# ==============================================================================
roc_df <- read_csv(file.path(plot_src, "roc_curves_data.csv"), show_col_types = FALSE)
pr_df  <- read_csv(file.path(plot_src, "pr_curves_data.csv"), show_col_types = FALSE)
yr_df  <- read_csv(file.path(d_val, "y_randomization_20permutations.csv"), show_col_types = FALSE)
yr_auc <- mean(yr_df$Test_ROC_AUC)

roc_labels <- c(
  "5-Fold Scaffold CV (n=3,829)" = "5-fold scaffold CV (AUC = 0.899)",
  "20% Scaffold Test (n=960)"    = "20% scaffold test, n = 960 (AUC = 0.829)",
  "Temporal 2021-2025 (n=635)"   = "Temporal 2021–2025, n = 635 (AUC = 0.808)"
)

roc_df <- roc_df %>%
  mutate(Curve_Label = factor(Curve, levels = names(roc_labels), labels = unname(roc_labels)))

diag_df <- tibble(
  FPR = c(0, 1),
  TPR = c(0, 1),
  Curve_Label = factor(sprintf("Y-randomization, 20× (AUC = %.3f)", yr_auc))
)
all_roc_levels <- c(unname(roc_labels), levels(diag_df$Curve_Label))
roc_plot_df <- bind_rows(
  roc_df %>% select(FPR, TPR, Curve_Label) %>% mutate(Curve_Label = factor(Curve_Label, levels = all_roc_levels)),
  diag_df %>% mutate(Curve_Label = factor(Curve_Label, levels = all_roc_levels))
)

roc_colors <- setNames(c(NPG_TEAL, NPG_BLUE, NPG_RED, NPG_SLATE), all_roc_levels)
roc_ltypes <- setNames(c("solid", "solid", "dashed", "dotted"), all_roc_levels)
roc_widths <- setNames(c(0.85, 0.95, 0.80, 0.65), all_roc_levels)

p_fig2b <- ggplot(roc_plot_df, aes(x = FPR, y = TPR, color = Curve_Label, linetype = Curve_Label, linewidth = Curve_Label)) +
  geom_path(lineend = "round") +
  scale_color_manual(values = roc_colors, name = NULL) +
  scale_linetype_manual(values = roc_ltypes, name = NULL) +
  scale_linewidth_manual(values = roc_widths, name = NULL) +
  scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2), expand = c(0.015, 0.015)) +
  scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2), expand = c(0.015, 0.015)) +
  coord_equal() +
  labs(
    title = "Tuned hybrid SVM (RBF) ROC validation",
    subtitle = "Internal CV, scaffold holdout, temporal split, and Y-scrambling",
    x = "False positive rate (1 − specificity)",
    y = "True positive rate (sensitivity)"
  ) +
  theme_nature(base_size = 9.5, grid = "both") +
  theme(
    legend.position = c(0.98, 0.04),
    legend.justification = c(1, 0),
    legend.key.width = unit(18, "pt"),
    legend.key.height = unit(11, "pt"),
    legend.text = element_text(size = 7.8),
    legend.background = element_rect(fill = alpha("white", 0.90), color = "#DCDCDC", linewidth = 0.3)
  )

save_pub_plot(
  p_fig2b,
  file.path(d_png, "Fig2b_ROC_and_PR_Validation.png"),
  file.path(d_pdf, "Fig2b_ROC_and_PR_Validation.pdf"),
  width = 4.6, height = 4.2
)

# ==============================================================================
# FIGURE 3a: Confusion Matrix on 20% Held-out Scaffold Test (n = 960, P >= 0.50)
# ==============================================================================
cm_df <- tibble(
  True_Label = factor(c("Active", "Active", "Not Active", "Not Active"), levels = c("Not Active", "Active")),
  Pred_Label = factor(c("Active", "Not Active", "Active", "Not Active"), levels = c("Active", "Not Active")),
  Tag        = c("TP", "FN", "FP", "TN"),
  Count      = c(515L, 167L, 74L, 204L)
) %>%
  mutate(
    Pct        = Count / sum(Count) * 100,
    Label      = sprintf("%s\n%d\n(%.1f%%)", Tag, Count, Pct),
    Text_Color = ifelse(Count >= 300, "white", NPG_DARK)
  )

p_fig3a <- ggplot(cm_df, aes(x = Pred_Label, y = True_Label, fill = Count)) +
  geom_tile(color = "white", linewidth = 1.6) +
  geom_text(aes(label = Label, color = Text_Color), size = 4.0, fontface = "bold", lineheight = 1.05, show.legend = FALSE) +
  scale_color_identity() +
  scale_fill_gradient(low = "#EDF3FA", high = NPG_BLUE, limits = c(0, 560), guide = "none") +
  scale_x_discrete(expand = c(0, 0)) +
  scale_y_discrete(expand = c(0, 0)) +
  coord_equal() +
  labs(
    title = "Held-out scaffold test confusion matrix",
    subtitle = "n = 960 (336 unseen scaffolds), threshold P ≥ 0.50",
    x = "Predicted label",
    y = "True label"
  ) +
  theme_nature(base_size = 9.5, grid = "none") +
  theme(
    axis.line = element_blank(),
    axis.ticks = element_blank(),
    axis.text = element_text(size = 9.2, face = "bold", color = NPG_DARK)
  )

save_pub_plot(
  p_fig3a,
  file.path(d_png, "Fig3a_Confusion_Matrix_Scaffold_Test.png"),
  file.path(d_pdf, "Fig3a_Confusion_Matrix_Scaffold_Test.pdf"),
  width = 4.2, height = 3.9
)

# ==============================================================================
# FIGURE 3b: P. foetida Predicted Activity Distribution (n = 59)
# ==============================================================================
pf_df <- read_csv(file.path(d_pred, "P_foetida_predictions_all_59.csv"), show_col_types = FALSE) %>%
  mutate(
    Class_Label = factor(
      Predicted_Class,
      levels = c("Active", "Not Active"),
      labels = c("Predicted Active: 54/59 (91.5%)", "Predicted Not Active: 5/59 (8.5%)")
    )
  )

p_fig3b <- ggplot(pf_df, aes(x = Prob_Active, fill = Class_Label)) +
  geom_histogram(
    breaks = seq(0.20, 0.95, by = 0.05),
    closed = "left",
    color = "white", linewidth = 0.45, alpha = 0.92
  ) +
  geom_vline(xintercept = 0.50, linetype = "dashed", color = NPG_DARK, linewidth = 0.65) +
  annotate("text", x = 0.485, y = 16.5, label = "Threshold\n(P = 0.50)", hjust = 1, vjust = 0.5,
           size = 2.7, fontface = "bold", color = NPG_DARK, lineheight = 0.95) +
  annotate("text", x = 0.535, y = 21.8, label = "CID 44593378 / 75055027\n(P = 0.877)",
           hjust = 0, vjust = 0.5, size = 2.8, fontface = "bold", color = NPG_BLUE, lineheight = 0.95) +
  annotate("curve", x = 0.77, y = 21.5, xend = 0.865, yend = 19.2,
           curvature = -0.15, linewidth = 0.5, color = NPG_BLUE,
           arrow = arrow(length = unit(4.5, "pt"), type = "closed")) +
  annotate("text", x = 0.555, y = 11.8, label = "Licarin A\n(P = 0.707, High AD)",
           hjust = 0, vjust = 0.5, size = 2.8, fontface = "bold", color = NPG_TEAL, lineheight = 0.95) +
  annotate("curve", x = 0.65, y = 9.5, xend = 0.715, yend = 2.8,
           curvature = 0.18, linewidth = 0.5, color = NPG_TEAL,
           arrow = arrow(length = unit(4.5, "pt"), type = "closed")) +
  scale_fill_manual(values = c(NPG_BLUE, NPG_RED), name = NULL) +
  scale_x_continuous(limits = c(0.18, 0.96), breaks = seq(0.2, 0.9, 0.1), expand = c(0.01, 0.01)) +
  scale_y_continuous(limits = c(0, 26.5), breaks = seq(0, 25, 5), expand = c(0, 0)) +
  labs(
    title = expression(bolditalic("Paederia foetida") * bold(" predicted DU-145 activity")),
    subtitle = "59 library entries (35/40 unique structures predicted active)",
    x = "Predicted probability of DU-145 activity, P(Active)",
    y = "Number of compounds"
  ) +
  theme_nature(base_size = 9.5, grid = "y") +
  theme(
    legend.position = c(0.02, 0.98),
    legend.justification = c(0, 1),
    legend.key.size = unit(9, "pt"),
    legend.text = element_text(size = 7.8),
    legend.background = element_rect(fill = alpha("white", 0.92), color = "#DCDCDC", linewidth = 0.3)
  )

save_pub_plot(
  p_fig3b,
  file.path(d_png, "Fig3b_P_foetida_Prediction_and_AD.png"),
  file.path(d_pdf, "Fig3b_P_foetida_Prediction_and_AD.pdf"),
  width = 4.8, height = 3.9
)

# ==============================================================================
# SUPPLEMENTARY FIGURE S1: 3-Panel Validation (ROC | PR | Confusion Matrix)
# ==============================================================================
pr_labels <- c(
  "5-Fold Scaffold CV (n=3,829)" = "5-fold scaffold CV (AP = 0.929)",
  "20% Scaffold Test (n=960)"    = "20% scaffold test (AP = 0.923)",
  "Temporal 2021-2025 (n=635)"   = "Temporal 2021–2025 (AP = 0.819)"
)
pr_plot_df <- pr_df %>%
  mutate(Curve_Label = factor(Curve, levels = names(pr_labels), labels = unname(pr_labels)))

pr_colors <- setNames(c(NPG_TEAL, NPG_BLUE, NPG_RED), unname(pr_labels))
pr_ltypes <- setNames(c("solid", "solid", "dashed"), unname(pr_labels))

p_pr <- ggplot(pr_plot_df, aes(x = Recall, y = Precision, color = Curve_Label, linetype = Curve_Label)) +
  geom_hline(yintercept = 682 / 960, linetype = "dotted", color = NPG_SLATE, linewidth = 0.55) +
  geom_path(linewidth = 0.85, lineend = "round") +
  scale_color_manual(values = pr_colors, name = NULL) +
  scale_linetype_manual(values = pr_ltypes, name = NULL) +
  scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2), expand = c(0.015, 0.015)) +
  scale_y_continuous(limits = c(0.60, 1.01), breaks = seq(0.6, 1.0, 0.1), expand = c(0.01, 0.01)) +
  labs(
    title = "Precision-recall curve",
    x = "Recall (sensitivity)",
    y = "Precision"
  ) +
  theme_nature(base_size = 9.0, grid = "both") +
  theme(
    legend.position = c(0.03, 0.04),
    legend.justification = c(0, 0),
    legend.key.width = unit(16, "pt"),
    legend.key.height = unit(10, "pt"),
    legend.text = element_text(size = 7.4),
    legend.background = element_rect(fill = alpha("white", 0.90), color = "#DCDCDC", linewidth = 0.3)
  )

p_roc_s1 <- p_fig2b + labs(title = "ROC validation curve", subtitle = NULL) +
  theme(legend.text = element_text(size = 7.2))
p_cm_s1  <- p_fig3a + labs(title = "Scaffold test confusion matrix", subtitle = NULL)

p_figS1 <- (p_roc_s1 | p_pr | p_cm_s1) +
  plot_annotation(tag_levels = "a") &
  theme(plot.tag = element_text(size = 12, face = "bold", color = NPG_DARK))

save_pub_plot(
  p_figS1,
  file.path(d_png, "FigS1_Full_Validation_Panels.png"),
  file.path(d_pdf, "FigS1_Full_Validation_Panels.pdf"),
  width = 11.4, height = 3.6
)

# ==============================================================================
# SUPPLEMENTARY FIGURE S2: 2D Descriptor Attribution + Applicability Domain
# ==============================================================================
coef_df <- read_csv(file.path(d_val, "interpretable_2d_descriptor_weights.csv"), show_col_types = FALSE)
top_desc <- bind_rows(
  coef_df %>% slice_max(Std_Beta_LogOdds, n = 7),
  coef_df %>% slice_min(Std_Beta_LogOdds, n = 7)
) %>%
  distinct() %>%
  arrange(Std_Beta_LogOdds) %>%
  mutate(
    Descriptor = factor(Descriptor, levels = Descriptor),
    Direction  = ifelse(Std_Beta_LogOdds > 0, "Favors Active", "Favors Not Active")
  )

p_attr <- ggplot(top_desc, aes(x = Std_Beta_LogOdds, y = Descriptor, fill = Direction)) +
  geom_vline(xintercept = 0, color = NPG_DARK, linewidth = 0.45) +
  geom_col(width = 0.68, alpha = 0.90) +
  scale_fill_manual(values = c("Favors Active" = NPG_BLUE, "Favors Not Active" = NPG_RED), name = NULL) +
  labs(
    title = "2D physicochemical descriptor attribution",
    subtitle = "Standardized L2 logistic log-odds coefficients (top ±7)",
    x = "Standardized coefficient (β)",
    y = NULL
  ) +
  theme_nature(base_size = 9.0, grid = "x") +
  theme(
    legend.position = c(0.98, 0.05),
    legend.justification = c(1, 0),
    legend.key.size = unit(9, "pt"),
    legend.text = element_text(size = 7.8),
    legend.background = element_rect(fill = alpha("white", 0.90), color = "#DCDCDC", linewidth = 0.3)
  )

scaf_ad <- read_csv(file.path(d_val, "scaffold_test_predictions_960.csv"), show_col_types = FALSE) %>%
  transmute(Tanimoto = Max_Tanimoto_ECFP4_AD, Cohort = "DU-145 scaffold test (n = 960)")
pf_ad <- pf_df %>%
  transmute(Tanimoto = Max_Tanimoto_ECFP4_AD, Cohort = "P. foetida candidates (n = 59)")
ad_comb <- bind_rows(scaf_ad, pf_ad) %>%
  mutate(Cohort = factor(Cohort, levels = c("DU-145 scaffold test (n = 960)", "P. foetida candidates (n = 59)")))

p_ad <- ggplot(ad_comb, aes(x = Tanimoto, fill = Cohort, color = Cohort)) +
  geom_density(alpha = 0.35, linewidth = 0.75) +
  geom_vline(xintercept = 0.25, linetype = "dashed", color = NPG_RED, linewidth = 0.6) +
  geom_vline(xintercept = 0.40, linetype = "dotted", color = NPG_TEAL, linewidth = 0.6) +
  annotate("text", x = 0.255, y = 10.6, label = "Moderate AD (0.25)", hjust = 0, size = 2.6, color = NPG_RED, fontface = "bold") +
  annotate("text", x = 0.408, y = 9.3, label = "High AD (0.40)", hjust = 0, size = 2.6, color = NPG_TEAL, fontface = "bold") +
  scale_fill_manual(values = c(NPG_BLUE, NPG_SALMON), name = NULL) +
  scale_color_manual(values = c(NPG_BLUE, "#D95F02"), name = NULL) +
  scale_x_continuous(limits = c(0.15, 1.0), breaks = seq(0.2, 1.0, 0.2), expand = c(0.01, 0.01)) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.08))) +
  labs(
    title = "Applicability domain distribution",
    subtitle = "Max ECFP4 Tanimoto similarity to DU-145 training set",
    x = "Maximum ECFP4 Tanimoto similarity",
    y = "Density"
  ) +
  theme_nature(base_size = 9.0, grid = "both") +
  theme(
    legend.position = c(0.98, 0.96),
    legend.justification = c(1, 1),
    legend.key.size = unit(10, "pt"),
    legend.text = element_text(size = 7.8),
    legend.background = element_rect(fill = alpha("white", 0.90), color = "#DCDCDC", linewidth = 0.3)
  )

p_figS2 <- (p_attr | p_ad) +
  plot_annotation(tag_levels = "a") &
  theme(plot.tag = element_text(size = 12, face = "bold", color = NPG_DARK))

save_pub_plot(
  p_figS2,
  file.path(d_png, "FigS2_2D_Attribution_and_AD.png"),
  file.path(d_pdf, "FigS2_2D_Attribution_and_AD.pdf"),
  width = 9.2, height = 3.9
)

cat("SUCCESS: All 6 Nature-style ggplot2 figures rendered to figures/png_300dpi and figures/pdf_vector!\n")
