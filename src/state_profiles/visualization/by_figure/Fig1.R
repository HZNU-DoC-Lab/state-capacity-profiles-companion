# Fig1  |  From the package root, run Rscript --vanilla render.R Fig1
if (sys.nframe() == 0L) source("by_figure/common.R", encoding="UTF-8")
start('Fig1',153)
place(panel('a',1,1,108,48,'Matched starting scores and two timescales'))
d=read('exposure')[1:6,]
p=panel('b',112,1,66,48,'Exposure after the first block')
saveData(d);y=37;xx=seq(128,174,length.out=6)
seg(124,y,177,y);seg(124,10,124,y)
for(i in 1:6){hh=27*d$n[i]/550;boxx(xx[i]-2.65,y-hh,5.3,hh,if(i==3)R else B);txt(xx[i],y-hh-1.7,d$n[i],6.1)}
txt(xx,40,1:6,6.1);txt(151,44,'Memory load (n-back)',6.5);txt(116,23.5,'Participants',6.5,rot=90)
forest(two('c',1,'Later 3-back accuracy within starting scores',45,52),
 S(c('acc3 C','acc3 S','acc3 linear C','acc3 linear S'),rep(c('Exact match','Linear adjustment'),each=2),100,rep(c('Digit span','Go stability'),2)),
 0:3,'Accuracy difference (pp per SD)',25,c(B,V),leg=c('Digit span','Go stability'),lim=c(-.15,3.25))
forest(two('d',2,'Error types at the same starting score',45,52),
 S(c('miss C','miss S','false C','false S'),rep(c('Misses','False alarms'),each=2),100,rep(c('Digit span','Go stability'),2)),
 -4:0,'Error difference (pp per SD)',22,c(B,V),leg=c('Digit span','Go stability'),lim=c(-4.7,.25))
forest(three('e',1,'Retest correlations',49,102),S(c('C r','S r','C minus S correlation'),c('Span','Stability','Difference'),1),seq(-.2,.8,.2),'Pearson r or difference',15,point=c(B,V,N),lim=c(-.23,.82))
forest(three('f',2,'Accuracy change across visits',49,102),S(c('within C','within S'),c('Span','Stability')),c(-4,-2,0,2,4,6),'Change (pp per SD of change)',14,point=c(B,V),lim=c(-4.3,6.2))
forest(three('g',3,'Forecast at retest',49,102),S(c('later 1-3','later 1-2','later 1-4'),c('Span','Stability','Both')),c(-.6,-.4,-.2,0),'RMSE reduction (pp)',14,point=c(B,V,N),lim=c(-.62,.12),highlight=3)
end()
