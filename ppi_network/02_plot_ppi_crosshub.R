suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(igraph)
  library(ggrepel)
})

get_script_dir <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_arg) > 0) {
    script_path <- normalizePath(sub("^--file=", "", file_arg[1]), winslash = "/", mustWork = TRUE)
    return(dirname(script_path))
  }

  cwd <- normalizePath(getwd(), winslash = "/", mustWork = TRUE)
  if (basename(cwd) == "ppi_network") return(cwd)

  candidate <- file.path(cwd, "bioinformatics", "ppi_network")
  if (dir.exists(candidate)) return(normalizePath(candidate, winslash = "/", mustWork = TRUE))

  stop("Cannot locate the script directory.")
}

main <- function() {
  script_dir <- get_script_dir()
  source(file.path(script_dir, "..", "functional_pathways", "enrichment_analysis", "00_plot_style_setup.R"))
  setup_plot_style()
  set.seed(42)

  in_csv_dir <- file.path(script_dir, "results", "csv")
  out_fig_dir <- file.path(script_dir, "results", "figures")
  dir.create(out_fig_dir, recursive = TRUE, showWarnings = FALSE)

  edges <- read.csv(file.path(in_csv_dir, "ppi_edges.csv"), check.names = FALSE)
  nodes <- read.csv(file.path(in_csv_dir, "ppi_nodes_metrics.csv"), check.names = FALSE)
  hubs <- read.csv(file.path(in_csv_dir, "ppi_hub_top15.csv"), check.names = FALSE)
  hub_pid <- read.csv(file.path(in_csv_dir, "ppi_hub_top15_with_protein_id.csv"), check.names = FALSE)

  g <- igraph::graph_from_data_frame(
    d = edges %>% dplyr::select(from_gene, to_gene),
    directed = FALSE
  )
  g <- igraph::simplify(g, remove.multiple = TRUE, remove.loops = TRUE)

  lay <- igraph::layout_with_kk(g)
  pos_df <- data.frame(
    GeneSymbol = igraph::V(g)$name,
    x = lay[, 1],
    y = lay[, 2],
    stringsAsFactors = FALSE
  )

  squash_coords <- function(v, divisor = 1.35, stretch = 1.18) {
    z <- (v - mean(v)) / (sd(v) + 1e-9)
    tanh(z / divisor) * stretch
  }

  # Compress extreme outliers and spread the center region.
  pos_df <- pos_df %>%
    dplyr::mutate(
      x = squash_coords(x),
      y = squash_coords(y)
    )

  node_plot <- nodes %>%
    dplyr::left_join(pos_df, by = "GeneSymbol") %>%
    dplyr::left_join(
      hub_pid %>% dplyr::select(GeneSymbol, Protein_ID),
      by = "GeneSymbol"
    ) %>%
    dplyr::mutate(
      degree = as.numeric(degree),
      betweenness = as.numeric(betweenness),
      is_hub_label = GeneSymbol %in% (hubs %>% dplyr::slice_head(n = 15) %>% dplyr::pull(GeneSymbol)),
      protein_label = dplyr::if_else(
        !is.na(Protein_ID) & Protein_ID != "",
        Protein_ID,
        GeneSymbol
      )
    ) %>%
    dplyr::filter(!is.na(x), !is.na(y))

  pos_from <- pos_df %>% dplyr::rename(from_gene = GeneSymbol, x = x, y = y)
  pos_to <- pos_df %>% dplyr::rename(to_gene = GeneSymbol, xend = x, yend = y)
  edge_plot <- edges %>%
    dplyr::select(from_gene, to_gene, combined_score) %>%
    dplyr::left_join(pos_from, by = "from_gene") %>%
    dplyr::left_join(pos_to, by = "to_gene") %>%
    dplyr::filter(!is.na(x), !is.na(y), !is.na(xend), !is.na(yend)) %>%
    dplyr::mutate(
      edge_strength = (combined_score - min(combined_score, na.rm = TRUE)) /
        (max(combined_score, na.rm = TRUE) - min(combined_score, na.rm = TRUE) + 1e-9)
    )

  p_net <- ggplot() +
    geom_curve(
      data = edge_plot,
      aes(
        x = x, y = y, xend = xend, yend = yend,
        alpha = edge_strength, linewidth = edge_strength
      ),
      color = "#8B97A8",
      curvature = 0.06,
      lineend = "round"
    ) +
    geom_point(
      data = node_plot,
      aes(x = x, y = y, size = degree, fill = betweenness),
      shape = 21,
      color = "#2F3B52",
      stroke = 0.2,
      alpha = 0.94
    ) +
    geom_point(
      data = node_plot %>% dplyr::filter(is_hub_label),
      aes(x = x, y = y, size = degree),
      shape = 21,
      fill = NA,
      color = "#D1495B",
      stroke = 0.85,
      show.legend = FALSE
    ) +
    ggrepel::geom_text_repel(
      data = node_plot %>% dplyr::filter(is_hub_label),
      aes(x = x, y = y, label = protein_label),
      size = 2.9,
      family = "Times New Roman",
      fontface = "bold",
      color = "#1F2D3A",
      box.padding = 0.38,
      point.padding = 0.22,
      segment.color = "#5B6574",
      segment.alpha = 0.55,
      segment.size = 0.28,
      max.overlaps = Inf,
      seed = 42
    ) +
    scale_alpha_continuous(range = c(0.05, 0.32), guide = "none") +
    scale_linewidth_continuous(range = c(0.04, 0.72), guide = "none") +
    scale_fill_gradientn(
      colours = c("#BFE5FA", "#6FAFD9", "#3B7CB8", "#1F4D7A"),
      name = "Betweenness"
    ) +
    scale_size_continuous(
      range = c(1.8, 9.3),
      name = "Degree"
    ) +
    labs(x = NULL, y = NULL) +
    coord_equal() +
    theme_void(base_family = "Times New Roman") +
    theme(
      plot.background = element_rect(fill = "#ffffff", color = NA),
      panel.background = element_rect(fill = "#ffffff", color = NA),
      plot.title = element_blank(),
      plot.subtitle = element_blank(),
      legend.title = element_text(size = 10, face = "bold"),
      legend.text = element_text(size = 9),
      legend.key = element_blank(),
      legend.background = element_blank(),
      legend.position = "right"
    )

  hub_plot_gene <- hubs %>%
    dplyr::slice_head(n = 15) %>%
    dplyr::arrange(degree) %>%
    dplyr::mutate(GeneSymbol = factor(GeneSymbol, levels = GeneSymbol))

  p_hub_gene <- ggplot(hub_plot_gene, aes(x = degree, y = GeneSymbol, fill = betweenness)) +
    geom_col(width = 0.70, color = "#233246", linewidth = 0.25) +
    scale_fill_gradient(low = "#9BD3F5", high = "#C44536", name = "Betweenness") +
    labs(
      title = "Top 15 Hub Genes",
      x = "Degree",
      y = NULL
    ) +
    theme_bw(base_family = "Times New Roman") +
    theme(
      plot.title = element_text(size = 16, face = "bold", hjust = 0.5),
      axis.title = element_text(size = 12, face = "bold"),
      axis.text = element_text(size = 10, face = "bold"),
      legend.title = element_text(size = 10, face = "bold"),
      legend.text = element_text(size = 9),
      panel.grid.major.y = element_blank(),
      panel.grid.minor = element_blank()
    )

  hub_plot_pid <- hub_pid %>%
    dplyr::slice_head(n = 15) %>%
    dplyr::arrange(degree) %>%
    dplyr::mutate(Protein_ID = factor(Protein_ID, levels = Protein_ID))

  p_hub_pid <- ggplot(hub_plot_pid, aes(x = degree, y = Protein_ID, fill = betweenness)) +
    geom_col(width = 0.70, color = "#233246", linewidth = 0.25) +
    scale_fill_gradient(low = "#9BD3F5", high = "#C44536", name = "Betweenness") +
    labs(
      title = "Top 15 Hub Proteins (Protein ID)",
      x = "Degree",
      y = NULL
    ) +
    theme_bw(base_family = "Times New Roman") +
    theme(
      plot.title = element_text(size = 16, face = "bold", hjust = 0.5),
      axis.title = element_text(size = 12, face = "bold"),
      axis.text = element_text(size = 10, face = "bold"),
      legend.title = element_text(size = 10, face = "bold"),
      legend.text = element_text(size = 9),
      panel.grid.major.y = element_blank(),
      panel.grid.minor = element_blank()
    )

  ggsave_pub(file.path(out_fig_dir, "ppi_network.png"), p_net, width = 8, height = 6, dpi = 300)
  ggsave_pub(file.path(out_fig_dir, "ppi_network.svg"), p_net, width = 8, height = 6)
  ggsave_pub(file.path(out_fig_dir, "ppi_hub_top15_gene.png"), p_hub_gene, width = 4, height = 4, dpi = 300)
  ggsave_pub(file.path(out_fig_dir, "ppi_hub_top15_gene.svg"), p_hub_gene, width = 4, height = 4)
  ggsave_pub(file.path(out_fig_dir, "ppi_hub_top15_proteinid.png"), p_hub_pid, width = 4, height = 4, dpi = 300)
  ggsave_pub(file.path(out_fig_dir, "ppi_hub_top15_proteinid.svg"), p_hub_pid, width = 4, height = 4)

  cat("PPI plotting complete.\n")
  cat("Output directory:", normalizePath(out_fig_dir, winslash = "/", mustWork = TRUE), "\n")
}

main()
