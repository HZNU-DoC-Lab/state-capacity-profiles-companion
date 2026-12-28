# Run from the directory containing this file.
#   Rscript --vanilla render.R              # whole set
#   Rscript --vanilla render.R Fig2 FigS3   # selected figures only
if (!capabilities("cairo")) stop("R needs Cairo PDF support.")
if (!requireNamespace("png", quietly=TRUE)) stop('Install the R package png with install.packages("png").')
source("by_figure/common.R", encoding="UTF-8")
ns <- c(7,6,8,5,6,7,6,7,7,6,6)
allfig <- paste0("Fig", c(1:5, paste0("S",1:6)))
requested <- commandArgs(trailingOnly=TRUE)
if (!length(requested)) requested <- allfig
bad <- setdiff(requested, allfig)
if (length(bad)) stop("Unknown figure ID. Choose from ", paste(allfig, collapse=", "))
chosen <- allfig[allfig %in% requested]
for (plate in chosen) source(file.path("by_figure",paste0(plate,".R")), encoding="UTF-8")
keys <- unlist(Map(function(n,k) paste0(n, letters[seq_len(k)]), chosen,
                   ns[match(chosen,allfig)]), use.names=FALSE)
slots <- names(artwork)
stopifnot(identical(logtags, setdiff(keys,slots)))
# Compare data rather than binary PDF hashes across R, font and Cairo versions.
index <- read.csv(checked("Panel_index.csv"), stringsAsFactors=FALSE)
stopifnot(identical(index$panel,unlist(Map(function(n,k) paste0(n,letters[seq_len(k)]),
                                         allfig,ns),use.names=FALSE)),
          all(file.exists(index$file[index$panel %in% keys])))
read_panel <- function(file) read.csv(file, check.names=FALSE, stringsAsFactors=FALSE,
                                       fileEncoding="UTF-8", na.strings=c("","NA"))
for (tag in logtags) {
  file <- index$file[match(tag,index$panel)]
  fresh <- read_panel(file.path("outputs",file))
  reference <- read_panel(checked(file))
  if (!nrow(fresh) || !all(fresh$figure_panel == tag) ||
      !isTRUE(all.equal(fresh,reference,tolerance=1e-12))) {
    stop("Panel data differ from the distributed table for ", tag)
  }
}
writeLines(capture.output(sessionInfo()),"outputs/R_session.txt")
cat(length(chosen),"figures,",length(logtags),"numeric panels verified,",
    length(intersect(keys,slots)),"schematics\n")
