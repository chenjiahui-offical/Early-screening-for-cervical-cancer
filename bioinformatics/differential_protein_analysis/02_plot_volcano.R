rm(list = ls())

check_packages <- function(pkgs) {
  missing_pkgs <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]
  if (length(missing_pkgs) > 0) {
    install_expr <- paste(sprintf('"%s"', missing_pkgs), collapse = ", ")
    stop(
      sprintf(
        "Missing R packages: %s\nPlease run: install.packages(c(%s))",
        paste(missing_pkgs, collapse = ", "),
        install_expr
      ),
      call. = FALSE
    )
  }
}

check_packages(c("ggplot2", "dplyr", "tidyr", "ggrepel", "grid"))

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(ggrepel)
  library(grid)
})

in_csv <- "bioinformatics/differential_protein_analysis/DE_proteins.csv"
out_png <- "bioinformatics/differential_protein_analysis/volcano.png"
out_svg <- "bioinformatics/differential_protein_analysis/volcano.svg"

# note
style <- list(
  font_family = "Times New Roman",
  figure_width = 6,
  figure_height = 4,
  dpi = 300,
  title_size_pt = 14,
  axis_title_size_pt = 12,
  tick_size_pt = 10,
  legend_size_pt = 9,
  annotation_size_pt = 9,
  protein_label_size_pt = 4
)

pt_to_mm <- function(pt) {
  pt / 2.845276
}

font_family <- style$font_family

register_windows_font <- function(font_name) {
  if (.Platform$OS.type != "windows") {
    return(invisible(FALSE))
  }
  ok <- try({
    current_fonts <- names(grDevices::windowsFonts())
    if (!(font_name %in% current_fonts)) {
      args <- stats::setNames(
        list(grDevices::windowsFont(paste0("TT ", font_name))),
        font_name
      )
      do.call(grDevices::windowsFonts, args)
    }
    TRUE
  }, silent = TRUE)
  invisible(!inherits(ok, "try-error"))
}

register_windows_font(font_family)

if (!file.exists(in_csv)) {
  stop(sprintf("Input file not found: %s", in_csv), call. = FALSE)
}

df_raw <- read.csv(in_csv, stringsAsFactors = FALSE, check.names = FALSE)

log2fc_col <- grep("^log2FC_.*_vs_.*", names(df_raw), value = TRUE)[1]
if (is.na(log2fc_col) || nchar(log2fc_col) == 0) {
  stop("No log2FC column found, e.g. log2FC_A_vs_B", call. = FALSE)
}
if (!("FDR" %in% names(df_raw))) {
  stop("Input data is missing the FDR column", call. = FALSE)
}

group_core <- sub("^log2FC_", "", log2fc_col)
group_parts <- strsplit(group_core, "_vs_", fixed = TRUE)[[1]]
group_a <- ifelse(length(group_parts) >= 1, group_parts[1], "GroupA")
group_b <- ifelse(length(group_parts) >= 2, group_parts[2], "GroupB")

df <- df_raw %>%
  mutate(
    gene = if ("Protein_ID" %in% names(df_raw)) as.character(Protein_ID) else as.character(seq_len(n())),
    log2FoldChange = suppressWarnings(as.numeric(.data[[log2fc_col]])),
    padj = pmax(suppressWarnings(as.numeric(FDR)), 1e-300)
  ) %>%
  tidyr::drop_na(log2FoldChange, padj)

if (nrow(df) == 0) {
  stop("No plottable data; check log2FC and FDR columns.", call. = FALSE)
}

fc_cutoff <- log2(1.5)
p_cutoff <- 0.05

df <- df %>%
  mutate(
    change = dplyr::case_when(
      padj < p_cutoff & log2FoldChange >= fc_cutoff ~ "up",
      padj < p_cutoff & log2FoldChange <= -fc_cutoff ~ "down",
      TRUE ~ "stable"
    ),
    neglog10_padj = -log10(padj)
  )

highlight_df <- df %>%
  dplyr::filter(change != "stable") %>%
  dplyr::arrange(desc(neglog10_padj)) %>%
  dplyr::slice(1:15)

up_label_df <- highlight_df %>%
  dplyr::filter(change == "up")

down_label_df <- highlight_df %>%
  dplyr::filter(change == "down")

x_rng <- range(df$log2FoldChange, na.rm = TRUE)
y_rng <- range(df$neglog10_padj, na.rm = TRUE)

p <- ggplot(data = df) +
  geom_point(
    aes(
      x = log2FoldChange,
      y = neglog10_padj,
      color = log2FoldChange,
      size = neglog10_padj
    )
  ) +
  geom_point(
    data = highlight_df,
    aes(
      x = log2FoldChange,
      y = neglog10_padj,
      size = neglog10_padj
    ),
    shape = 21 ,
    show.legend = FALSE,
    color = "#000000",
    fill = NA
  ) +
  geom_text_repel(
    data = up_label_df,
    aes(x = log2FoldChange, y = neglog10_padj, label = gene),
    family = font_family,
    fontface = "bold",
    size = pt_to_mm(style$protein_label_size_pt),
    box.padding = 0.5,
    nudge_x = 0.5,
    nudge_y = 0.2,
    segment.curvature = -0.1,
    segment.ncp = 3,
    direction = "both",
    force = 1.2,
    max.overlaps = Inf,
    hjust = "left"
  ) +
  geom_text_repel(
    data = down_label_df,
    aes(x = log2FoldChange, y = neglog10_padj, label = gene),
    family = font_family,
    fontface = "bold",
    size = pt_to_mm(style$protein_label_size_pt),
    box.padding = 0.5,
    nudge_x = -0.2,
    nudge_y = 0.2,
    segment.curvature = -0.1,
    segment.ncp = 3,
    segment.angle = 20,
    direction = "both",
    force = 1.2,
    max.overlaps = Inf,
    hjust = "right"
  ) +
  scale_color_gradientn(
    colours = c("#3288bd", "#66c2a5", "#ffffbf", "#f46d43", "#9e0142"),
    values = seq(0, 1, 0.2),
    name = expression(bold(log[2] * FC))
  ) +
  scale_fill_gradientn(
    colours = c("#3288bd", "#66c2a5", "#ffffbf", "#f46d43", "#9e0142"),
    values = seq(0, 1, 0.2)
  ) +
  geom_vline(xintercept = c(-log2(1.5), log2(1.5)), linetype = 2) +
  geom_hline(yintercept = -log10(0.05), linetype = 4) +
  scale_size(
    range = c(0.5, 3),
    name = expression(bold(-log[10] * FDR))
  ) +
  scale_x_continuous(expand = expansion(mult = c(0.08, 0.08))) +
  labs(
    title = sprintf("%s vs %s", group_a, group_b),
    x = expression(bold(log[2] * FC)),
    y = expression(bold(-log[10] * FDR))
  ) +
  theme_bw(base_family = font_family) +
  theme(
    text = element_text(family = font_family),
    panel.grid = element_blank(),
    legend.background = element_blank(),
    legend.box.background = element_blank(),
    legend.key = element_blank(),
    axis.text = element_text(
      size = style$tick_size_pt,
      color = "#000000",
      face = "bold"
    ),
    axis.title = element_text(size = style$axis_title_size_pt, face = "bold"),
    plot.title = element_text(
      hjust = 0.5,
      face = "bold",
      size = style$title_size_pt
    ),
    plot.subtitle = element_text(hjust = 0.5),
    legend.title = element_text(size = style$legend_size_pt, face = "bold"),
    legend.text = element_text(size = style$legend_size_pt, face = "bold")
  ) +
  annotate(
    geom = "text",
    x = x_rng[2] * 0.75,
    y = 0.25,
    label = "p = 0.05",
    size = pt_to_mm(style$annotation_size_pt),
    family = font_family,
    fontface = "bold"
  ) +
  coord_cartesian(clip = "off") +
  annotation_custom(
    grob = grid::textGrob(
      label = "Down",
      gp = grid::gpar(
        col = "#74add1",
        fontfamily = font_family,
        fontface = "bold",
        fontsize = style$annotation_size_pt
      )
    ),
    xmin = x_rng[1] / 10 * 9,
    xmax = x_rng[1] / 10 * 4,
    ymin = y_rng[2] / 10 * 9.5,
    ymax = y_rng[2] / 10 * 9.5
  ) +
  annotation_custom(
    grob = grid::textGrob(
      label = "Up",
      gp = grid::gpar(
        col = "#d73027",
        fontfamily = font_family,
        fontface = "bold",
        fontsize = style$annotation_size_pt
      )
    ),
    xmin = x_rng[2] / 10 * 9,
    xmax = x_rng[2] / 10 * 4,
    ymin = y_rng[2] / 10 * 9.5,
    ymax = y_rng[2] / 10 * 9.5
  )

ggsave(
  out_png,
  plot = p,
  device = "png",
  type = "cairo",
  dpi = style$dpi,
  bg = "white",
  width = style$figure_width,
  height = style$figure_height
)
ggsave(
  out_svg,
  plot = p,
  bg = "white",
  width = style$figure_width,
  height = style$figure_height
)

cat(sprintf("Saved: %s\n", out_png))
cat(sprintf("Saved: %s\n", out_svg))

