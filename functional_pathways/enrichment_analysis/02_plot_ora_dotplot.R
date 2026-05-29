suppressPackageStartupMessages({
  library(ggplot2)
})

read_plot_csv <- function(path) {
  if (!file.exists(path)) return(data.frame())
  df <- read.csv(path, check.names = FALSE)
  if (nrow(df) == 0) return(df)
  df
}

plot_go <- function(go_df, title_text) {
  if (nrow(go_df) == 0) {
    p <- ggplot() +
      annotate("text", x = 0, y = 0, label = "No significant GO enrichment terms", size = 5) +
      theme_void() +
      ggtitle(title_text)
    return(p)
  }

  go_df$ONTOLOGY <- factor(go_df$ONTOLOGY, levels = c("BP", "CC", "MF"))
  go_df$Description <- reorder(go_df$Description, go_df$GeneRatioNum)

  ggplot(go_df, aes(x = GeneRatioNum, y = Description, size = Count, color = p.adjust)) +
    geom_point(alpha = 0.9) +
    facet_grid(ONTOLOGY ~ ., space = "free_y", scales = "free_y") +
    scale_color_gradient(low = "#d73027", high = "#4575b4", name = "p.adjust") +
    labs(
      title = title_text,
      x = "GeneRatio",
      y = NULL,
      size = "Count"
    ) +
    theme_bw(base_size = 11, base_family = "Times New Roman") +
    theme(
      strip.background = element_rect(fill = "#f0f0f0", colour = "#bdbdbd"),
      plot.title = element_text(hjust = 0.5, family = "Times New Roman", size = 16, face = "bold"),
      plot.subtitle = element_text(family = "Times New Roman", size = 14, face = "bold"),
      axis.title = element_text(family = "Times New Roman", size = 12, face = "bold"),
      axis.text = element_text(family = "Times New Roman", size = 10, face = "bold"),
      legend.title = element_text(family = "Times New Roman", size = 10, face = "bold"),
      legend.text = element_text(family = "Times New Roman", size = 9, face = "plain"),
      strip.text = element_text(family = "Times New Roman", size = 11, face = "bold")
    )
}

plot_kegg <- function(kegg_df, title_text) {
  if (nrow(kegg_df) == 0) {
    p <- ggplot() +
      annotate("text", x = 0, y = 0, label = "No significant KEGG enrichment terms", size = 5) +
      theme_void() +
      ggtitle(title_text)
    return(p)
  }

  kegg_df$Description <- reorder(kegg_df$Description, kegg_df$GeneRatioNum)

  ggplot(kegg_df, aes(x = GeneRatioNum, y = Description, size = Count, color = p.adjust)) +
    geom_point(alpha = 0.9) +
    scale_color_gradient(low = "#d73027", high = "#4575b4", name = "p.adjust") +
    labs(
      title = title_text,
      x = "GeneRatio",
      y = NULL,
      size = "Count"
    ) +
    theme_bw(base_size = 11, base_family = "Times New Roman") +
    theme(
      plot.title = element_text(hjust = 0.5, family = "Times New Roman", size = 16, face = "bold"),
      plot.subtitle = element_text(family = "Times New Roman", size = 14, face = "bold"),
      axis.title = element_text(family = "Times New Roman", size = 12, face = "bold"),
      axis.text = element_text(family = "Times New Roman", size = 10, face = "bold"),
      legend.title = element_text(family = "Times New Roman", size = 10, face = "bold"),
      legend.text = element_text(family = "Times New Roman", size = 9, face = "plain"),
      strip.text = element_text(family = "Times New Roman", size = 11, face = "bold")
    )
}

save_one_direction <- function(direction, csv_dir, fig_dir) {
  go_df <- read_plot_csv(file.path(csv_dir, sprintf("go_%s_plot.csv", direction)))
  kegg_df <- read_plot_csv(file.path(csv_dir, sprintf("kegg_%s_plot.csv", direction)))

  p_go <- plot_go(go_df, sprintf("GO ORA (%s)", toupper(direction)))
  p_kegg <- plot_kegg(kegg_df, sprintf("KEGG ORA (%s)", toupper(direction)))

  go_png <- file.path(fig_dir, sprintf("go_dotplot_%s.png", direction))
  go_svg <- file.path(fig_dir, sprintf("go_dotplot_%s.svg", direction))
  kegg_png <- file.path(fig_dir, sprintf("kegg_dotplot_%s.png", direction))
  kegg_svg <- file.path(fig_dir, sprintf("kegg_dotplot_%s.svg", direction))

  ggsave_pub(go_png, p_go, width = 6, height = 6, dpi = 300)
  ggsave_pub(go_svg, p_go, width = 6, height = 6)
  ggsave_pub(kegg_png, p_kegg, width = 5, height = 6, dpi = 300)
  ggsave_pub(kegg_svg, p_kegg, width = 5, height = 6)

  cat(sprintf("[%s] GO: %s\n", direction, go_png))
  cat(sprintf("[%s] KEGG: %s\n", direction, kegg_png))
}

main <- function() {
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

    stop("Cannot locate the script directory. Run this script with Rscript or switch the working directory to bioinformatics/functional_pathways/enrichment_analysis.")
  }

  script_dir <- get_script_dir()
  source(file.path(script_dir, "00_plot_style_setup.R"))
  setup_plot_style()

  csv_dir <- file.path(script_dir, "results", "csv")
  fig_dir <- file.path(script_dir, "results", "figures")
  dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

  save_one_direction("up", csv_dir, fig_dir)
  save_one_direction("down", csv_dir, fig_dir)

  cat("\nPlotting complete. Output directory:\n")
  cat(normalizePath(fig_dir, winslash = "/", mustWork = TRUE), "\n")
}

main()
