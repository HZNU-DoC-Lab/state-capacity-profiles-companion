# FigS6  |  From the package root, run Rscript --vanilla render.R FigS6
if (sys.nframe() == 0L) source("by_figure/common.R", encoding="UTF-8")
start('FigS6',149)
z=external_rows('V3',c('Navon','Stroop'))
seq_effect=std(z$stream,z$effect,z$lo,z$hi,n=z$n,adj=z$holm)
for(i in 1:2){
 v=rbind(other('V3cost'),seq_effect,other('V3adj'));v=v[v$label==c('Navon','Stroop')[i],];v$label=c('Immediate','Sequence','Adjusted')
 forest(two(letters[i],i,c('Navon conflict','Stroop conflict')[i],45),v,seq(-40,100,20),'Time difference (ms)',19,point=c(N,B,V),lim=c(-44,104))
}
counts(two('c',1,'Estimable human–model comparisons',51,49),std(K$endpoint,K$estimable,n=K$total),20,co=N,unit='Estimable comparisons (%)')
counts(two('d',2,'Results after multiplicity correction',51,49),std(K$endpoint,K$passed,n=K$estimable),20,co=B,unit='Estimable comparisons passing Holm (%)')
counts(two('e',1,'Lower error regardless of significance',44,103),std(c('Choice, 8B','Choice, 70B','Accuracy, 8B','Accuracy, 70B'),A$directional_gain[1:4],n=A$total[1:4]),22,co=c(B,B,V,V),unit='Experiments with lower error (%)')
d=A[1:4,]
counts(two('f',2,'Lower error after Holm correction',44,103),std(c('Choice, 8B','Choice, 70B','Accuracy, 8B','Accuracy, 70B'),d$gain,n=d$total),22,co=c(B,B,V,V),unit='Experiments with lower error (%)')
end()
