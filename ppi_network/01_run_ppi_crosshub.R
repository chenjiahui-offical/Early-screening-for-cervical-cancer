suppressPackageStartupMessages({
  library(dplyr)
  library(igraph)
  library(clusterProfiler)
  library(org.Hs.eg.db)
  library(httr)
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

parse_core_enrichment_symbols <- function(core_strings) {
  core_strings <- core_strings[!is.na(core_strings) & core_strings != ""]
  if (length(core_strings) == 0) return(character(0))
  entrez <- unique(unlist(strsplit(core_strings, "/", fixed = TRUE)))
  entrez <- entrez[entrez != ""]
  entrez <- entrez[grepl("^[0-9]+$", entrez)]
  if (length(entrez) == 0) return(character(0))

  map_df <- tryCatch(
    clusterProfiler::bitr(
      entrez,
      fromType = "ENTREZID",
      toType = "SYMBOL",
      OrgDb = org.Hs.eg.db
    ),
    error = function(e) data.frame(SYMBOL = character(0))
  )
  if (nrow(map_df) == 0) return(character(0))
  unique(map_df$SYMBOL)
}

fetch_string_network_api <- function(genes, species = 9606, required_score = 400) {
  if (length(genes) < 2) return(data.frame())

  identifiers <- paste(unique(genes), collapse = "\r")
  url <- "https://string-db.org/api/tsv/network"

  resp <- httr::POST(
    url = url,
    body = list(
      identifiers = identifiers,
      species = species,
      required_score = required_score,
      network_flavor = "confidence",
      caller_identity = "cervical_cancer_project"
    ),
    encode = "form",
    httr::timeout(180)
  )

  if (httr::status_code(resp) != 200) {
    stop("STRING API request failed, status code: ", httr::status_code(resp))
  }

  txt <- httr::content(resp, as = "text", encoding = "UTF-8")
  if (!nzchar(txt)) return(data.frame())
  read.delim(text = txt, sep = "\t", check.names = FALSE, stringsAsFactors = FALSE)
}

main <- function() {
  script_dir <- get_script_dir()
  out_csv_dir <- file.path(script_dir, "results", "csv")
  dir.create(out_csv_dir, recursive = TRUE, showWarnings = FALSE)

  de_path <- file.path(script_dir, "..", "differential_protein_analysis", "DE_proteins.csv")
  map_path <- file.path(script_dir, "..", "functional_pathways", "gene_mapping", "protein_id_to_gene_names_mapping.csv")
  gsea_go_path <- file.path(script_dir, "..", "functional_pathways", "enrichment_analysis", "results", "csv", "gsea_go_full.csv")
  gsea_kegg_path <- file.path(script_dir, "..", "functional_pathways", "enrichment_analysis", "results", "csv", "gsea_kegg_full.csv")

  for (p in c(de_path, map_path, gsea_go_path, gsea_kegg_path)) {
    if (!file.exists(p)) stop("Input file not found: ", normalizePath(p, winslash = "/", mustWork = FALSE))
  }

  de_df <- read.csv(de_path, check.names = FALSE)
  map_df <- read.csv(map_path, check.names = FALSE)
  gsea_go_df <- read.csv(gsea_go_path, check.names = FALSE)
  gsea_kegg_df <- read.csv(gsea_kegg_path, check.names = FALSE)

  de_annot <- de_df %>%
    dplyr::left_join(map_df, by = c("Protein_ID" = "Protein IDs")) %>%
    dplyr::mutate(GeneSymbol = trimws(`Gene Names`)) %>%
    dplyr::filter(!is.na(GeneSymbol), GeneSymbol != "")

  de_sig <- de_annot %>%
    dplyr::filter(FDR < 0.05, abs(log2FC_CC_vs_NCC) >= 1) %>%
    dplyr::pull(GeneSymbol) %>%
    unique()

  go_sig <- gsea_go_df %>%
    dplyr::filter(p.adjust < 0.05) %>%
    dplyr::arrange(p.adjust) %>%
    dplyr::slice_head(n = 30)
  kegg_sig <- gsea_kegg_df %>%
    dplyr::filter(p.adjust < 0.05) %>%
    dplyr::arrange(p.adjust) %>%
    dplyr::slice_head(n = 30)
  gsea_genes <- unique(c(
    parse_core_enrichment_symbols(go_sig$core_enrichment),
    parse_core_enrichment_symbols(kegg_sig$core_enrichment)
  ))

  candidate <- intersect(de_sig, gsea_genes)
  if (length(candidate) < 5) {
    warning("Too few DE/GSEA candidates; falling back to significant GSEA core genes.")
    candidate <- unique(gsea_genes)
  }

  candidate_df <- data.frame(GeneSymbol = candidate, stringsAsFactors = FALSE) %>%
    dplyr::mutate(
      in_DE = GeneSymbol %in% de_sig,
      in_GSEA = GeneSymbol %in% gsea_genes
    )
  write.csv(candidate_df, file.path(out_csv_dir, "ppi_candidate_genes.csv"), row.names = FALSE, fileEncoding = "UTF-8")

  interactions <- fetch_string_network_api(candidate, species = 9606, required_score = 400)
  if (nrow(interactions) == 0) {
    stop("STRING network edges are empty; lower the threshold or expand candidate genes.")
  }
  edges <- interactions %>%
    dplyr::transmute(
      from_gene = preferredName_A,
      to_gene = preferredName_B,
      combined_score = score
    ) %>%
    dplyr::filter(from_gene %in% candidate, to_gene %in% candidate, from_gene != to_gene) %>%
    dplyr::distinct(from_gene, to_gene, .keep_all = TRUE)

  if (nrow(edges) == 0) {
    stop("STRING returned no edges among candidate genes.")
  }

  write.csv(edges, file.path(out_csv_dir, "ppi_edges.csv"), row.names = FALSE, fileEncoding = "UTF-8")

  g <- igraph::graph_from_data_frame(
    d = edges %>% dplyr::select(from_gene, to_gene, combined_score),
    directed = FALSE
  )
  g <- igraph::simplify(g, remove.multiple = TRUE, remove.loops = TRUE)

  nodes <- data.frame(
    GeneSymbol = igraph::V(g)$name,
    degree = as.numeric(igraph::degree(g)),
    betweenness = as.numeric(igraph::betweenness(g, normalized = TRUE)),
    closeness = as.numeric(igraph::closeness(g, normalized = TRUE)),
    stringsAsFactors = FALSE
  ) %>%
    dplyr::left_join(candidate_df, by = "GeneSymbol") %>%
    dplyr::arrange(dplyr::desc(degree), dplyr::desc(betweenness))

  hubs <- nodes %>% dplyr::slice_head(n = 15)
  write.csv(nodes, file.path(out_csv_dir, "ppi_nodes_metrics.csv"), row.names = FALSE, fileEncoding = "UTF-8")
  write.csv(hubs, file.path(out_csv_dir, "ppi_hub_top15.csv"), row.names = FALSE, fileEncoding = "UTF-8")

  # Gene-name to Protein ID mapping for plotting and downstream comparison
  map_df2 <- map_df %>%
    dplyr::transmute(Protein_ID = `Protein IDs`, GeneSymbol = trimws(`Gene Names`)) %>%
    dplyr::filter(!is.na(GeneSymbol), GeneSymbol != "") %>%
    dplyr::distinct()
  de_rank <- de_annot %>%
    dplyr::select(Protein_ID, GeneSymbol, log2FC_CC_vs_NCC) %>%
    dplyr::mutate(abs_fc = abs(log2FC_CC_vs_NCC)) %>%
    dplyr::arrange(dplyr::desc(abs_fc))
  hub_with_pid <- hubs %>%
    dplyr::left_join(de_rank %>% dplyr::distinct(GeneSymbol, Protein_ID, .keep_all = TRUE), by = "GeneSymbol")
  missing_pid <- is.na(hub_with_pid$Protein_ID) | hub_with_pid$Protein_ID == ""
  if (any(missing_pid)) {
    fallback <- map_df2 %>% dplyr::group_by(GeneSymbol) %>% dplyr::summarise(Protein_ID = dplyr::first(Protein_ID), .groups = "drop")
    hub_with_pid <- hub_with_pid %>%
      dplyr::select(-Protein_ID) %>%
      dplyr::left_join(fallback, by = "GeneSymbol")
  }
  write.csv(hub_with_pid, file.path(out_csv_dir, "ppi_hub_top15_with_protein_id.csv"), row.names = FALSE, fileEncoding = "UTF-8")

  summary_df <- data.frame(
    metric = c("de_sig_n", "gsea_gene_n", "candidate_n", "mapped_n", "edge_n", "node_n"),
    value = c(length(de_sig), length(gsea_genes), length(candidate), length(unique(c(edges$from_gene, edges$to_gene))), nrow(edges), nrow(nodes))
  )
  write.csv(summary_df, file.path(out_csv_dir, "ppi_summary.csv"), row.names = FALSE, fileEncoding = "UTF-8")

  cat("PPI data processing complete.\n")
  cat("Candidate genes:", length(candidate), "\n")
  cat("Network nodes:", nrow(nodes), " Network edges:", nrow(edges), "\n")
  cat("Output directory:", normalizePath(out_csv_dir, winslash = "/", mustWork = TRUE), "\n")
}

main()
