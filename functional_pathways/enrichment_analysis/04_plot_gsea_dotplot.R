suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(patchwork)
})

read_plot_csv <- function(path) {
  if (!file.exists(path)) return(data.frame())
  df <- read.csv(path, check.names = FALSE)
  if (nrow(df) == 0) return(df)
  df
}

get_script_dir <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_arg) > 0) {
    script_path <- normalizePath(sub("^--file=", "", file_arg[1]), winslash = "/", mustWork = TRUE)
    return(dirname(script_path))
  }

  cwd <- normalizePath(getwd(), winslash = "/", mustWork = TRUE)
  if (basename(cwd) == "enrichment_analysis") {
    return(cwd)
  }

  candidate <- file.path(cwd, "bioinformatics", "functional_pathways", "enrichment_analysis")
  if (dir.exists(candidate)) {
    return(normalizePath(candidate, winslash = "/", mustWork = TRUE))
  }

  stop("Cannot locate the script directory.")
}

plot_go_gsea <- function(go_df) {
  if (nrow(go_df) == 0) {
    return(
      ggplot() +
        annotate("text", x = 0, y = 0, label = "No significant GO GSEA terms", size = 5) +
        theme_void() +
        ggtitle("GSEA GO")
    )
  }

  go_df <- go_df %>%
    mutate(
      ONTOLOGY = factor(ONTOLOGY, levels = c("BP", "CC", "MF")),
      Description = reorder(Description, NES),
      core_n = sapply(strsplit(core_enrichment, "/", fixed = TRUE), length)
    )

  ggplot(go_df, aes(x = NES, y = Description, size = core_n, color = p.adjust)) +
    geom_point(alpha = 0.9) +
    facet_grid(ONTOLOGY ~ ., space = "free_y", scales = "free_y") +
    scale_color_gradient(low = "#d73027", high = "#4575b4", name = "p.adjust") +
    labs(
      title = "GSEA GO",
      x = "NES",
      y = NULL,
      size = "Core Genes"
    ) +
    theme_bw(base_size = 11, base_family = "Times New Roman") +
    theme(
      strip.background = element_rect(fill = "#f0f0f0", colour = "#bdbdbd"),
      plot.title = element_text(hjust = 0.5, family = "Times New Roman", size = 16, face = "bold"),
      plot.subtitle = element_text(family = "Times New Roman", size = 14, face = "bold"),
      axis.title = element_text(family = "Times New Roman", size = 12, face = "bold"),
      axis.text = element_text(family = "Times New Roman", size = 10, face = "bold"),
      legend.title = element_text(family = "Times New Roman", size = 10, face = "bold"),
      legend.text = element_text(family = "Times New Roman", size = 9),
      strip.text = element_text(family = "Times New Roman", size = 11, face = "bold")
    )
}

plot_kegg_gsea <- function(kegg_df) {
  if (nrow(kegg_df) == 0) {
    return(
      ggplot() +
        annotate("text", x = 0, y = 0, label = "No significant KEGG GSEA terms", size = 5) +
        theme_void() +
        ggtitle("GSEA KEGG")
    )
  }

  kegg_df <- kegg_df %>%
    mutate(
      Description = reorder(Description, NES),
      core_n = sapply(strsplit(core_enrichment, "/", fixed = TRUE), length)
    )

  ggplot(kegg_df, aes(x = NES, y = Description, size = core_n, color = p.adjust)) +
    geom_point(alpha = 0.9) +
    scale_color_gradient(low = "#d73027", high = "#4575b4", name = "p.adjust") +
    labs(
      title = "GSEA KEGG",
      x = "NES",
      y = NULL,
      size = "Core Genes"
    ) +
    theme_bw(base_size = 11, base_family = "Times New Roman") +
    theme(
      plot.title = element_text(hjust = 0.5, family = "Times New Roman", size = 16, face = "bold"),
      plot.subtitle = element_text(family = "Times New Roman", size = 14, face = "bold"),
      axis.title = element_text(family = "Times New Roman", size = 12, face = "bold"),
      axis.text = element_text(family = "Times New Roman", size = 10, face = "bold"),
      legend.title = element_text(family = "Times New Roman", size = 10, face = "bold"),
      legend.text = element_text(family = "Times New Roman", size = 9),
      strip.text = element_text(family = "Times New Roman", size = 11, face = "bold")
    )
}

main <- function() {
  script_dir <- get_script_dir()
  source(file.path(script_dir, "00_plot_style_setup.R"))
  setup_plot_style()

  csv_dir <- file.path(script_dir, "results", "csv")
  fig_dir <- file.path(script_dir, "results", "figures")
  dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

  go_df <- read_plot_csv(file.path(csv_dir, "gsea_go_plot.csv"))
  kegg_df <- read_plot_csv(file.path(csv_dir, "gsea_kegg_plot.csv"))

  p_left <- plot_go_gsea(go_df)
  p_right <- plot_kegg_gsea(kegg_df)
  p <- p_left + p_right + patchwork::plot_layout(widths = c(1.35, 1))

  out_png <- file.path(fig_dir, "gsea_dotplot.png")
  out_svg <- file.path(fig_dir, "gsea_dotplot.svg")
  ggsave_pub(out_png, p, width = 10, height = 6, dpi = 300)
  ggsave_pub(out_svg, p, width = 10, height = 6)

  cat("GSEA plotting complete.\n")
  cat("PNG:", out_png, "\n")
  cat("SVG:", out_svg, "\n")
}

main()
