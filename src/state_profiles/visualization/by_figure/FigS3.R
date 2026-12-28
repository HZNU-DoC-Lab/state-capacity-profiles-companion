# FigS3  |  From the package root, run Rscript --vanilla render.R FigS3
if (sys.nframe() == 0L) source("by_figure/common.R", encoding="UTF-8")
start('FigS3',155)
for(i in 1:3)curveP(three(letters[i],i,c('n-back','Go/no-go','Context XOR')[i],50),P('ED3',letters[i]),seq(0,.3,.1),'Benefit (NLL)',c(B,R),ylim=c(-.01,.36))
curveP(two('d',1,'Training design and withdrawal',49,54),P('ED3','d'),seq(0,.25,.05),'Benefit (NLL)',c(B,V),ylim=c(-.005,.26))
rec=read('recovery')
z=subset(rec,design=='mixed'&task=='nback'&load==0&site=='internal'&measure=='B')
curveP(two('e',2,'Recurrent noise dose',49,54),std(z$width,z$mean,z$lo,z$hi,paste('SD',z$dose)),seq(0,.25,.05),'Benefit (NLL)',c(V,B),ylim=c(-.005,.26))
tt=function(keys){d=T0[match(keys,T0$contrast),];std(c('Clean loss','Damage','Benefit'),d$mean*1000,d$lo*1000,d$hi*1000,n=d$n,adj=d$holm)}
forest(two('f',1,'Mean trend with width',47,106),tt(c('L0_slope_average','D_slope_average','B_slope_average')),seq(-80,0,20),'Slope (mNLL per doubling)',20,point=c(B,R,G),lim=c(-82,4))
forest(two('g',2,'Shift in trend from 1-back to 3-back',47,106),tt(c('L0_slope_load','D_slope_load','B_slope_load')),seq(-50,20,10),'Slope difference (mNLL per doubling)',20,point=c(B,R,G),lim=c(-52,22))
end()
