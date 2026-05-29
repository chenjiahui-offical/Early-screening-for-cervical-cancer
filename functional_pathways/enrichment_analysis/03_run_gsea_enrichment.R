suppressPackageStartupMessages({
  library(dplyr)
  library(clusterProfiler)
  library(org.Hs.eg.db)
})

check_required_pkgs <- function() {
  pkgs <- c("dplyr", "clusterProfiler", "org.Hs.eg.db")
  missing <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]
  if (length(missing) > 0) {
    stop("Missing R packages: ", paste(missing, collapse = ", "))
  }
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

to_symbol_entrez <- function(symbols) {
  symbols <- unique(symbols[!is.na(symbols) & symbols != ""])
  if (length(symbols) == 0) {
    return(data.frame(SYMBOL = character(0), ENTREZID = character(0)))
  }
  out <- clusterProfiler::bitr(
    symbols,
    fromType = "SYMBOL",
    toType = "ENTREZID",
    OrgDb = org.Hs.eg.db
  )
  out %>% dplyr::distinct(SYMBOL, ENTREZID)
}

prepare_ranked_list <- function(df) {
  # Use log2FC as the score, consistent with the CC - NCC direction.
  ranked <- df %>%
    dplyr::filter(!is.na(GeneSymbol), GeneSymbol != "", !is.na(log2FC_CC_vs_NCC)) %>%
    dplyr::select(GeneSymbol, score = log2FC_CC_vs_NCC) %>%
    dplyr::mutate(score = as.numeric(score)) %>%
    dplyr::arrange(desc(abs(score))) %>%
    dplyr::distinct(GeneSymbol, .keep_all = TRUE)

  id_map <- to_symbol_entrez(ranked$GeneSymbol)
  ranked_id <- ranked %>%
    dplyr::inner_join(id_map, by = c("GeneSymbol" = "SYMBOL")) %>%
    dplyr::arrange(desc(score)) %>%
    dplyr::distinct(ENTREZID, .keep_all = TRUE)

  gene_list <- ranked_id$score
  names(gene_list) <- ranked_id$ENTREZID
  sort(gene_list, decreasing = TRUE)
}

select_go_plot_rows <- function(go_df, top_n = 10) {
  if (nrow(go_df) == 0) return(go_df)
  go_df %>%
    dplyr::filter(!is.na(p.adjust), !is.na(NES)) %>%
    dplyr::group_by(ONTOLOGY) %>%
    dplyr::arrange(p.adjust, desc(abs(NES)), .by_group = TRUE) %>%
    dplyr::slice_head(n = top_n) %>%
    dplyr::ungroup()
}

select_kegg_plot_rows <- function(kegg_df, top_n = 15) {
  if (nrow(kegg_df) == 0) return(kegg_df)
  kegg_df %>%
    dplyr::filter(!is.na(p.adjust), !is.na(NES)) %>%
    dplyr::arrange(p.adjust, desc(abs(NES))) %>%
    dplyr::slice_head(n = top_n)
}

main <- function() {
  check_required_pkgs()
  options(timeout = 300)

  script_dir <- get_script_dir()
  out_csv_dir <- file.path(script_dir, "results", "csv")
  dir.create(out_csv_dir, recursive = TRUE, showWarnings = FALSE)

  de_with_symbol_path <- file.path(out_csv_dir, "de_with_gene_symbol.csv")
  de_raw_path <- file.path(script_dir, "..", "..", "differential_protein_analysis", "DE_proteins.csv")
  map_path <- file.path(script_dir, "..", "gene_mapping", "protein_id_to_gene_names_mapping.csv")

  if (file.exists(de_with_symbol_path)) {
    de_df <- read.csv(de_with_symbol_path, check.names = FALSE)
  } else {
    if (!file.exists(de_raw_path)) stop("DE file not found: ", de_raw_path)
    if (!file.exists(map_path)) stop("Mapping file not found: ", map_path)
    de_raw <- read.csv(de_raw_path, check.names = FALSE)
    map_df <- read.csv(map_path, check.names = FALSE)
    de_df <- de_raw %>%
      dplyr::left_join(map_df, by = c("Protein_ID" = "Protein IDs")) %>%
      dplyr::mutate(GeneSymbol = trimws(`Gene Names`))
    write.csv(de_df, de_with_symbol_path, row.names = FALSE, fileEncoding = "UTF-8")
  }

  gene_list <- prepare_ranked_list(de_df)
  if (length(gene_list) < 50) {
    stop("Too few genes available for GSEA: ", length(gene_list))
  }

  ranked_out <- data.frame(
    ENTREZID = names(gene_list),
    score = as.numeric(gene_list)
  )
  write.csv(ranked_out, file.path(out_csv_dir, "gsea_ranked_gene_list.csv"), row.names = FALSE, fileEncoding = "UTF-8")

  ego <- gseGO(
    geneList = gene_list,
    OrgDb = org.Hs.eg.db,
    keyType = "ENTREZID",
    ont = "ALL",
    pAdjustMethod = "BH",
    minGSSize = 10,
    maxGSSize = 500,
    eps = 1e-10,
    verbose = FALSE
  )

  ekegg <- tryCatch(
    gseKEGG(
      geneList = gene_list,
      organism = "hsa",
      keyType = "ncbi-geneid",
      pAdjustMethod = "BH",
      minGSSize = 10,
      maxGSSize = 500,
      eps = 1e-10,
      verbose = FALSE
    ),
    error = function(e) {
      warning("KEGG GSEA failed: ", e$message)
      NULL
    }
  )

  if (!is.null(ekegg) && nrow(as.data.frame(ekegg)) > 0) {
    ekegg <- setReadable(ekegg, OrgDb = org.Hs.eg.db, keyType = "ENTREZID")
  }

  go_df <- as.data.frame(ego)
  kegg_df <- as.data.frame(ekegg)

  if (nrow(go_df) > 0) {
    write.csv(go_df, file.path(out_csv_dir, "gsea_go_full.csv"), row.names = FALSE, fileEncoding = "UTF-8")
    write.csv(select_go_plot_rows(go_df, top_n = 10), file.path(out_csv_dir, "gsea_go_plot.csv"), row.names = FALSE, fileEncoding = "UTF-8")
  } else {
    write.csv(data.frame(), file.path(out_csv_dir, "gsea_go_full.csv"), row.names = FALSE, fileEncoding = "UTF-8")
    write.csv(data.frame(), file.path(out_csv_dir, "gsea_go_plot.csv"), row.names = FALSE, fileEncoding = "UTF-8")
  }

  if (nrow(kegg_df) > 0) {
    write.csv(kegg_df, file.path(out_csv_dir, "gsea_kegg_full.csv"), row.names = FALSE, fileEncoding = "UTF-8")
    write.csv(select_kegg_plot_rows(kegg_df, top_n = 15), file.path(out_csv_dir, "gsea_kegg_plot.csv"), row.names = FALSE, fileEncoding = "UTF-8")
  } else {
    write.csv(data.frame(), file.path(out_csv_dir, "gsea_kegg_full.csv"), row.names = FALSE, fileEncoding = "UTF-8")
    write.csv(data.frame(), file.path(out_csv_dir, "gsea_kegg_plot.csv"), row.names = FALSE, fileEncoding = "UTF-8")
  }

  cat("GSEA analysis complete.\n")
  cat("GO term count:", nrow(go_df), "\n")
  cat("KEGG term count:", nrow(kegg_df), "\n")
  cat("CSV Output directory:\n", normalizePath(out_csv_dir, winslash = "/", mustWork = TRUE), "\n")
}

main()
