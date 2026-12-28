# FigS1  |  From the package root, run Rscript --vanilla render.R FigS1
if (sys.nframe() == 0L) source("by_figure/common.R", encoding="UTF-8")
# Supplementary evidence
start('FigS1',155)
for(i in 1:3){
 d=P('ED1',letters[i],c('H8','H16','H32','H64'))
 curveP(three(letters[i],i,paste0(i,'-back learning'),51),mult(d,100),seq(50,100,10),'Balanced accuracy (%)',c(B,N,V,R),xt=c(50,200,500,1000),xname='Training update',ylim=c(47,102),catx=F,small=T)
}
curveP(two('d',1,'Parameter cost of width',49,54),P('ED1','d'),10^(2:5),'Trainable parameters',logy=T,ylim=c(150,350000),margin=16)
curveP(two('e',2,'Two unstable H256 runs',49,54),P('ED2','c'),10^(-3:0),'Mean training loss',c(R,B),xt=c(50,250,500,750,1000),xname='Update at end of 50-step bin',catx=F,logy=T,ylim=c(.0002,1),margin=17)
for(i in 1:2)curveP(two(letters[5+i],i,paste0('Terminal loss at H',c(128,256)[i]),48,106),P('ED2',letters[i]),10^(-3:0),'Full-sequence NLL',xname='Training seed',logy=T,ylim=c(.00025,1.8),connect=F,margin=16)
end()
