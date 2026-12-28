# Fig3  |  From the package root, run Rscript --vanilla render.R Fig3
if (sys.nframe() == 0L) source("by_figure/common.R", encoding="UTF-8")
start('Fig3',164)
curveP(panel('a',1,1,108,55,'Time course of recurrent disruption'),P(4,'d',c('H8','H32','H128')),seq(0,.3,.1),'Excess loss (NLL)',c(V,R,B),xt=c(2,6,10,14,18,22,26,30,36),xname='Sequence step',ylim=c(-.02,.33),band=T,mark=F,event=18.5,catx=F)
curveP(panel('b',113,1,65,55,'Loss recovered after withdrawal'),mult(P(4,'c'),100),seq(75,95,5),'Recovered (%)',c(B,V),leg=c('Ratio of means','Mean ratio'),ylim=c(73,97))
curveP(three('c',1,'Damage and benefit',52,59),P(4,'b'),seq(0,.3,.1),'Loss difference (NLL)',c(R,G,B),ylim=c(-.01,.31),leg=c('Damage','Benefit','Residual'))
curveP(three('d',2,'Damage by memory load',52,59),P(5,'a'),seq(0,.3,.1),'Damage (NLL)',c(B,V,R),ylim=c(-.01,.32))
curveP(three('e',3,'Benefit by memory load',52,59),P(5,'b'),seq(0,.3,.1),'Benefit (NLL)',c(B,V,R),ylim=c(-.01,.32))
forest(three('f',1,'Change in benefit slope',48,114),mult(P(5,'c'),1000),c(0,5,10,15,20),'3-back − 1-back (mNLL / doubling)',14,point=c(N,N,N,B,V),lim=c(-1,21),highlight=4)
p=three('g',2,'Matched baseline and damage',48,114);d=P(5,'d');saveData(d)
for(i in 1:15){
 xx=p[1]+14.5+((i-1)%%5)*9.2;yy=p[2]+12+((i-1)%/%5)*8
 boxx(xx-4.3,yy-3.7,8.6,7.4,c(tint(neutral,.44),N,B)[1+d$value[i]])
 txt(xx,yy,d$value[i],6.7,col=ink,b=T)
}
txt(p[1]+9,p[2]+c(12,20,28),unique(d$series),6,'right')
txt(p[1]+14.5+(0:4)*9.2,p[2]+35,unique(d$label),5.55)
txt(p[1]+32.9,p[2]+40,'Adjacent widths',6.5)
d=T0[match(c('B_slope_load','D_slope_load','joint_B'),T0$contrast),]
# The matched estimate is a level difference. Do not combine it on a slope axis.
p=three('h',3,'Matching and regression',48,114)
q=subset(read('adjusted'),design=='mixed'&task=='nback'&site=='internal'&load==0&dose==0.16&measure=='B')
stopifnot(nrow(q)==1)
forest(p,std(c('Matched','Regression'),c(d$mean[3],q$mean)*1000,c(d$lo[3],q$lo)*1000,c(d$hi[3],q$hi)*1000,n=c(4,10),adj=c(d$holm[3],NA)),c(-15,-10,-5,0,5,10),'Wider − narrower (mNLL)',15,point=c(V,neutral),lim=c(-16,13))
txt(p[1]+42,122,'4 pairs',6.1,col=M)
end()
