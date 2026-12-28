# FigS2  |  From the package root, run Rscript --vanilla render.R FigS2
if (sys.nframe() == 0L) source("by_figure/common.R", encoding="UTF-8")
start('FigS2',163)
for(i in 1:2)forest(two(letters[i],i,c('Ranking noise intensity','Ranking network width')[i],42),P(1,letters[i+2]),seq(0,1,.2),'Spearman correlation',15,leg=c('Global','Training fold'),lim=c(-.06,1))
forest(two('c',1,'Generalization across training conditions',65,47),mult(P(2,'a'),100),seq(45,65,5),'Balanced accuracy (%)',22,leg=c('n-back','Go/no-go','XOR'),ref=50,lim=c(43,65),labs=c('Seed','Architecture','Width','Task','Reversed roles'))
forest(two('d',2,'Feature sets at held-out widths',65,47),mult(P(2,'b'),100),seq(50,80,10),'Balanced accuracy (%)',26,leg=c('n-back','Go/no-go','XOR'),ref=50,lim=c(42,84),labs=c('Full','Width','Behaviour','Behaviour + activity'))
for(i in 1:2)forest(two(letters[4+i],i,c('Estimating noise intensity','Estimating log width')[i],46,115),P(2,letters[2+i]),if(i==1)seq(-.4,.1,.1) else seq(0,.08,.02),'Reduction in mean absolute error',17,leg=c('Mixed training','Single-task training'),lim=if(i==1)c(-.4,.1) else c(-.005,.09))
end()
