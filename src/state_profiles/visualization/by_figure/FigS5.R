# FigS5  |  From the package root, run Rscript --vanilla render.R FigS5
if (sys.nframe() == 0L) source("by_figure/common.R", encoding="UTF-8")
start('FigS5',152)
bands=read('bands')
for(i in 1:2){
 z=bands[bands$measure==c('C','S')[i],]
 curveP(two(letters[i],i,c('Digit span by initial quintile','Go stability by initial quintile')[i],50),
 std(rep(z$band,2),c(z$first,z$second),series=rep(c('First visit','Retest'),each=5),n=rep(z$n,2)),
 if(i==1)5:9 else seq(-.4,-.1,.1),if(i==1)'Mean digit span' else 'Negative RT coefficient of variation',c(B,V),xname='First-visit quintile',ylim=if(i==1)c(5,9.3) else c(-.4,-.1))
}
forest(two('c',1,'Memory load and span',46,54),S(c('common start','load2-1','load3-1'),c('Initial 2-back','2-back − 1-back','3-back − 1-back')),seq(-1,6,1),'Accuracy difference (pp per SD)',22,point=c(N,B,V),lim=c(-1.2,6.2))
forest(two('d',2,'Forecast transfer to recent probes',46,54),S(c('transfer 1-3','transfer 1-2','transfer 1-4'),c('Span','Stability','Both')),seq(-.6,1,.2),'RMSE reduction (pp)',16,point=c(B,V,N),lim=c(-.65,1))
for(i in 1:2)forest(two(letters[4+i],i,c('Interference and response time','Interference and accuracy')[i],47,104),
 S(paste(c('speed','ok')[i],c('immediate','all interaction','noRepeat interaction','adjusted')),c('Immediate','Sequence','No repeats','Adjusted'),if(i==1)1 else 100),
 if(i==1)seq(-50,75,25) else seq(-12,4,4),if(i==1)'Time difference (ms)' else 'Accuracy difference (pp)',21,point=c(N,R,B,V),lim=if(i==1)c(-55,78) else c(-13,4))
end()
