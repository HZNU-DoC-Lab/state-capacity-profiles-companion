# Fig5  |  From the package root, run Rscript --vanilla render.R Fig5
if (sys.nframe() == 0L) source("by_figure/common.R", encoding="UTF-8")
# Display aggregate counts as grouped units, without implying experiment identities.
unitplot=function(p,sub){
 force(p); d=A[A$comparison==sub,];saveData(d)
 x=p[1]+21;step=(p[3]-30)/16
 for(i in 1:4){
 yy=p[2]+14+(i-1)*7.3+if(i>2)6 else 0
 if(i%in%c(1,3))txt(p[1]+5,yy-5,d$outcome[i],6.5,'left',b=T)
 txt(x-2,yy,if(i%%2==1)'Minitaur 8B' else 'Centaur 70B',6.3,'right')
 for(j in seq_len(d$total[i])){
 cc=if(j<=d$gain[i])B else if(j>d$total[i]-d$loss[i])R else neutral
 boxx(x+(j-1)*step,yy-1.55,step-.55,3.1,cc)
 if(cc==R)seg(x+(j-1)*step+.42,yy+1,x+j*step-.95,yy-1,outline,.28)
 }
 txt(x+step*d$total[i]+.7,yy,paste0(d$gain[i],'/',d$total[i]),6,'left',ink,T)
 }
}
start('Fig5',166)
place(panel('a',1,1,176.5,58,'Observed choice history and autonomous replay'))
unitplot(two('b',1,'Adding model probabilities to history',46,62),'history')
unitplot(two('c',2,'Adapted model versus parent',46,62),'parent')
for(i in 1:3){x=c(35,70,116)[i];boxx(x,109,3,2.6,c(B,neutral,R)[i]);if(i==3)seg(x+.5,111.1,x+2.5,109.5,outline,.28)
txt(x+4.5,110.3,c('Lower error','No reliable difference','Higher error')[i],6.5,'left')}
counts(three('d',1,'Outside documented adaptation',46,117),other('outside'),15,co=c(B,V),unit='Next-choice gains (%)')
counts(three('e',2,'Difficulty and stability',46,117),other('HA2'),18,co=c(B,V),unit='Corrected contrasts (%)')
forest(three('f',3,'Closer to human demand effects?',46,117),other('HA4'),c(-12,-8,-4,0),'Discrepancy reduction (pp)',15,co=N,lim=c(-14,2),point=c(B,V))
end()
