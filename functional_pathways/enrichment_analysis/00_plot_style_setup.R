setup_plot_style <- function() {
  suppressPackageStartupMessages({
    library(ggplot2)
  })

  theme_set(
    theme_bw(base_family = "Times New Roman") +
      theme(
        plot.title = element_text(size = 16, face = "bold"),
        plot.subtitle = element_text(size = 14, face = "bold"),
        axis.title = element_text(size = 12, face = "bold"),
        axis.text = element_text(size = 10, face = "bold"),
        legend.title = element_text(size = 10, face = "bold"),
        legend.text = element_text(size = 9),
        strip.text = element_text(size = 11, face = "bold"),
        panel.grid.minor = element_blank()
      )
  )
}

ggsave_pub <- function(filename, plot, width, height, dpi = 300) {
  ext <- tolower(tools::file_ext(filename))

  if (ext == "png") {
    ggplot2::ggsave(
      filename = filename,
      plot = plot,
      width = width,
      height = height,
      dpi = dpi,
      device = grDevices::png,
      type = "cairo"
    )
    return(invisible(NULL))
  }

  if (ext == "svg") {
    ggplot2::ggsave(
      filename = filename,
      plot = plot,
      width = width,
      height = height,
      device = "svg"
    )
    return(invisible(NULL))
  }

  ggplot2::ggsave(
    filename = filename,
    plot = plot,
    width = width,
    height = height,
    dpi = dpi
  )
}
