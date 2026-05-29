suppressPackageStartupMessages({
  library(dplyr)
  library(clusterProfiler)
  library(org.Hs.eg.db)
})

check_required_pkgs <- function() {
  pkgs <- c("dplyr", "clusterProfiler", "org.Hs.eg.db")
  missing <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]
  if (length(missing) > 0) {
    stop(
      "Missing R packages: ", paste(missing, collapse = ", "),
      "\nPlease install them and retry."
    )
  }
}

ratio_to_numeric <- function(x) {
  sapply(x, function(v) {
    parts <- strsplit(as.character(v), "/", fixed = TRUE)[[1]]
    if (length(parts) != 2) return(NA_real_)
    as.numeric(parts[1]) / as.numeric(parts[2])
  })
}

to_symbol_entrez <- function(symbols) {
  symbols <- unique(symbols[!is.na(symbols) & symbols != ""])
  if (length(symbols) == 0) {
    return(tibble::tibble(SYMBOL = character(0), ENTREZID = character(0)))
  }
  converted <- clusterProfiler::bitr(
    symbols,
    fromType = "SYMBOL",
    toType = "ENTREZID",
    OrgDb = org.Hs.eg.db
  )
  converted %>% distinct(SYMBOL, ENTREZID)
}

run_one_direction <- function(direction_name, symbol_vec, universe_entrez, out_csv_dir, top_n = 10) {
  cat(sprintf("\n[%s] Input gene count: %d\n", direction_name, length(symbol_vec)))
  id_map <- to_symbol_entrez(symbol_vec)
  gene_entrez <- unique(id_map$ENTREZID)
  cat(sprintf("[%s] Convertible ENTREZ IDs: %d\n", direction_name, length(gene_entrez)))

  if (length(gene_entrez) < 5) {
    warning(sprintf("[%s] Available ENTREZ IDs < 5; skipping enrichment.", direction_name))
    return(invisible(NULL))
  }

  ego <- enrichGO(
    gene = gene_entrez,
    universe = universe_entrez,
    OrgDb = org.Hs.eg.db,
    keyType = "ENTREZID",
    ont = "ALL",
    pAdjustMethod = "BH",
    pvalueCutoff = 0.05,
    qvalueCutoff = 0.2,
    readable = TRUE
  )

  ekegg <- tryCatch(
    enrichKEGG(
      gene = gene_entrez,
      universe = universe_entrez,
      organism = "hsa",
      keyType = "kegg",
      pAdjustMethod = "BH",
      pvalueCutoff = 0.05,
      qvalueCutoff = 0.2
    ),
    error = function(e) {
      warning(sprintf("[%s] KEGG enrichment failed: %s", direction_name, e$message))
      NULL
    }
  )

  if (!is.null(ekegg) && nrow(as.data.frame(ekegg)) > 0) {
    ekegg <- setReadable(ekegg, OrgDb = org.Hs.eg.db, keyType = "ENTREZID")
  }

  go_df <- as.data.frame(ego)
  kegg_df <- as.data.frame(ekegg)

  if (nrow(go_df) > 0) {
    go_df <- go_df %>%
      mutate(GeneRatioNum = ratio_to_numeric(GeneRatio))
    write.csv(go_df, file.path(out_csv_dir, sprintf("go_%s_full.csv", direction_name)), row.names = FALSE, fileEncoding = "UTF-8")

    go_plot_df <- go_df %>%
      filter(!is.na(p.adjust)) %>%
      group_by(ONTOLOGY) %>%
      arrange(p.adjust, .by_group = TRUE) %>%
      slice_head(n = top_n) %>%
      ungroup()
    write.csv(go_plot_df, file.path(out_csv_dir, sprintf("go_%s_plot.csv", direction_name)), row.names = FALSE, fileEncoding = "UTF-8")
    cat(sprintf("[%s] Significant GO terms: %d\n", direction_name, nrow(go_df)))
  } else {
    write.csv(data.frame(), file.path(out_csv_dir, sprintf("go_%s_full.csv", direction_name)), row.names = FALSE, fileEncoding = "UTF-8")
    write.csv(data.frame(), file.path(out_csv_dir, sprintf("go_%s_plot.csv", direction_name)), row.names = FALSE, fileEncoding = "UTF-8")
    cat(sprintf("[%s] No significant GO results\n", direction_name))
  }

  if (nrow(kegg_df) > 0) {
    kegg_df <- kegg_df %>%
      mutate(GeneRatioNum = ratio_to_numeric(GeneRatio))
    write.csv(kegg_df, file.path(out_csv_dir, sprintf("kegg_%s_full.csv", direction_name)), row.names = FALSE, fileEncoding = "UTF-8")

    kegg_plot_df <- kegg_df %>%
      filter(!is.na(p.adjust)) %>%
      arrange(p.adjust) %>%
      slice_head(n = top_n)
    write.csv(kegg_plot_df, file.path(out_csv_dir, sprintf("kegg_%s_plot.csv", direction_name)), row.names = FALSE, fileEncoding = "UTF-8")
    cat(sprintf("[%s] Significant KEGG terms: %d\n", direction_name, nrow(kegg_df)))
  } else {
    write.csv(data.frame(), file.path(out_csv_dir, sprintf("kegg_%s_full.csv", direction_name)), row.names = FALSE, fileEncoding = "UTF-8")
    write.csv(data.frame(), file.path(out_csv_dir, sprintf("kegg_%s_plot.csv", direction_name)), row.names = FALSE, fileEncoding = "UTF-8")
    cat(sprintf("[%s] No significant KEGG results\n", direction_name))
  }
}

main <- function() {
  check_required_pkgs()
  options(timeout = 300)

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

    stop("Cannot locate the script directory. Run with Rscript or switch the working directory to bioinformatics/functional_pathways/enrichment_analysis.")
  }

  script_dir <- get_script_dir()
  de_path <- file.path(script_dir, "..", "..", "differential_protein_analysis", "DE_proteins.csv")
  map_path <- file.path(script_dir, "..", "gene_mapping", "protein_id_to_gene_names_mapping.csv")
  de_path <- normalizePath(de_path, winslash = "/", mustWork = FALSE)
  map_path <- normalizePath(map_path, winslash = "/", mustWork = FALSE)

  if (!file.exists(de_path)) stop("DE file not found: ", de_path)
  if (!file.exists(map_path)) stop("Mapping file not found: ", map_path)

  out_dir <- file.path(script_dir, "results")
  out_csv_dir <- file.path(out_dir, "csv")
  dir.create(out_csv_dir, recursive = TRUE, showWarnings = FALSE)

  de_df <- read.csv(de_path, check.names = FALSE)
  map_df <- read.csv(map_path, check.names = FALSE)

  if (!all(c("Protein_ID", "log2FC_CC_vs_NCC", "FDR") %in% colnames(de_df))) {
    stop("DE_proteins.csv is missing required columns: Protein_ID / log2FC_CC_vs_NCC / FDR")
  }
  if (!all(c("Protein IDs", "Gene Names") %in% colnames(map_df))) {
    stop("Mapping table is missing required columns: Protein IDs / Gene Names")
  }

  merged <- de_df %>%
    left_join(map_df, by = c("Protein_ID" = "Protein IDs")) %>%
    mutate(
      GeneSymbol = trimws(`Gene Names`),
      pass_sig = FDR < 0.05 & abs(log2FC_CC_vs_NCC) >= 1
    )

  write.csv(merged, file.path(out_csv_dir, "de_with_gene_symbol.csv"), row.names = FALSE, fileEncoding = "UTF-8")

  universe_symbols <- merged %>%
    filter(!is.na(GeneSymbol), GeneSymbol != "") %>%
    pull(GeneSymbol) %>%
    unique()
  universe_entrez <- to_symbol_entrez(universe_symbols) %>%
    pull(ENTREZID) %>%
    unique()

  up_symbols <- merged %>%
    filter(pass_sig, log2FC_CC_vs_NCC > 0, !is.na(GeneSymbol), GeneSymbol != "") %>%
    pull(GeneSymbol) %>%
    unique()
  down_symbols <- merged %>%
    filter(pass_sig, log2FC_CC_vs_NCC < 0, !is.na(GeneSymbol), GeneSymbol != "") %>%
    pull(GeneSymbol) %>%
    unique()

  write.csv(data.frame(GeneSymbol = up_symbols), file.path(out_csv_dir, "up_genes.csv"), row.names = FALSE, fileEncoding = "UTF-8")
  write.csv(data.frame(GeneSymbol = down_symbols), file.path(out_csv_dir, "down_genes.csv"), row.names = FALSE, fileEncoding = "UTF-8")
  write.csv(data.frame(GeneSymbol = universe_symbols), file.path(out_csv_dir, "background_genes.csv"), row.names = FALSE, fileEncoding = "UTF-8")

  cat(sprintf("Background gene count: %d\n", length(universe_symbols)))
  cat(sprintf("UP gene count: %d\n", length(up_symbols)))
  cat(sprintf("DOWN gene count: %d\n", length(down_symbols)))

  run_one_direction("up", up_symbols, universe_entrez, out_csv_dir, top_n = 10)
  run_one_direction("down", down_symbols, universe_entrez, out_csv_dir, top_n = 10)

  cat("\nEnrichment analysis complete. CSV output directory:\n")
  cat(normalizePath(out_csv_dir, winslash = "/", mustWork = TRUE), "\n")
}

main()
