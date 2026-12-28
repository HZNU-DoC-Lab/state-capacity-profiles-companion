# Fig4  |  From the package root, run Rscript --vanilla render.R Fig4
if (sys.nframe() == 0L) source("by_figure/common.R", encoding="UTF-8")
start('Fig4',145)
# Aligned task order across matched score, demand and forecast estimates.
tasks=read("task_order")$task
vx=function(i){
 ids=if(i==5)tasks else tasks[1:12]
 z=external_rows(paste0("V",i),ids)
 std(z$stream,z$effect,z$lo,z$hi,n=z$n,adj=z$holm)
}
# The shaded rows identify examples. Only marker fill encodes Holm status.
forest(three('a',1,'Equal starting scores',86),vx(1),c(-15,-10,-5,0,5,10),'Hard-trial accuracy (pp per SD)',15.6,co=B,signif=T,lim=c(-15,12),tracks=T,highlight=match('Stroop',tasks))
forest(three('b',2,'Sensitivity to difficulty',86),vx(2),c(-6,-3,0,3,6,9),'Hard − easy (pp per SD)',15.6,co=V,signif=T,lim=c(-6.2,9.4),tracks=T,highlight=match('Stroop',tasks))
forest(three('c',3,'Later accuracy prediction',108),vx(5),c(-2,-1,0,1),'RMSE reduction (pp)',15.6,co=R,signif=T,lim=c(-2.3,1.1),tracks=T,highlight=match('Category1',tasks))
v=external_rows('V4',c('V1','V2'),'measure')
forest(three('d',1,'Across five source series',51,92),std(c('Matched score','Hard minus easy'),v$effect,v$lo,v$hi,n=v$n,adj=v$holm),c(-2,-1,0,1),'Difference (pp per SD)',21,point=c(B,V),lim=c(-2.4,1.6),labs=c('Equal score','Hard − easy'))
d=human('cog')
keys=paste(rep(c('all','no_cross'),each=3),rep(c('R:S','E:ES','ES:EJ'),2))
stopifnot(!anyDuplicated(paste(d$rule,d$pair)), all(keys%in%paste(d$rule,d$pair)))
d=d[match(keys,paste(d$rule,d$pair)),]
forest(three('e',2,'COG-BCI prediction',51,92),std(rep(c('State','Adjusted','Prior profile'),2),d$gain,d$lo,d$hi,d$rule,d$windows),c(-.5,0,.5,1,1.5,2),'RMSE reduction (pp)',15,c(B,N),leg=c('All windows','Exact matches omitted'),lim=c(-.8,2.1))
txt(124,112,'Panels a–c',6.5,'left',b=T);key(126,118,c('Holm P < 0.05'),B,1);key(126,124,c('Holm P ≥ 0.05'),B,6)
txt(124,132,'Lines show 95% intervals.',6.2,'left',M)
end()
