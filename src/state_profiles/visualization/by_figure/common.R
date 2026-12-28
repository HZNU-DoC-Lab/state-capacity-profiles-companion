# Shared plotting functions, data readers and style for the modular edition.
options(stringsAsFactors=FALSE,warn=2)
library(grid)
library(png)
dir.create("outputs/Figures", recursive=TRUE, showWarnings=FALSE)
dir.create("outputs/SourceData", recursive=TRUE, showWarnings=FALSE)
hashes <- read.csv("inputs.csv",stringsAsFactors=FALSE)
checked <- function(path) {
  expected <- hashes$md5[hashes$file == path]
  if(length(expected)!=1 || !identical(unname(tools::md5sum(path)),expected)) stop("Input mismatch: ",path)
  path
}
read=function(n) read.csv(checked(paste0("data/",n,".csv")),fileEncoding="UTF-8",check.names=FALSE)
delayedAssign("D",read("final"))
delayedAssign("K",read("families"))
delayedAssign("O",read("other"))
delayedAssign("T0",read("tests"))
delayedAssign("A",{
 a <- read("AI")
 stopifnot(sum(a$gain+a$loss)==K$passed[K$id=="HA5"],all(a$total>=a$gain+a$loss))
 a
})
P=function(n,i,s=NULL) {
 d=read(paste0("panels/",if(is.numeric(n))paste0("Fig",n) else n))
 d=d[d$panel==i,];if(!is.null(s))d=d[d$series%in%s,]
 stopifnot(nrow(d)>0);d$label=as.character(d$label);d
}

# The R plates and the Python checks use the same unrounded estimates.
human=function(n) read.csv(checked(file.path("..","data","figures","human",paste0(n,".csv"))),
                          fileEncoding="UTF-8",check.names=FALSE,na.strings=c("", "NA"))
external_rows=function(test,keys,key="stream") {
 d=human("external")
 d=d[d$test==test,]
 stopifnot(!anyDuplicated(d[[key]]),setequal(d[[key]],keys))
 d[match(keys,d[[key]]),]
}
# Author-selected palette, in supplied order. Neutrals are reserved for typography and reference marks.
B='#92B1D9'; N='#C1D8E9'; V='#DBDDEF'; R='#F6C8B6'; neutral='#D4D4D4'
G=N; Y=R; M='#596069'; outline='#50565D'
pastels=c(B,N,V,R,neutral)
tint=function(col,a)rgb(t((1-a)*255+a*col2rgb(col)),maxColorValue=255)
ink='#15191D'; grey=neutral; pale=tint(Y,.34); tone=c(B,R,V); shape=c(1,2,3,4,5,6)
u=function(x) unit(x,'mm')
gp=function(col,w=.22,lt=1)gpar(col=col,lwd=w*96/25.4,lty=lt,lineend='round',linejoin='round')
txt=function(x,y,s,z=6.5,align='centre',col=ink,b=F,rot=0)grid.text(s,u(x),u(H-y),just=c(align,'centre'),rot=rot,gp=gpar(fontsize=z,fontfamily='Arial',fontface=if(b)2 else 1,col=col,lineheight=1.02))
seg=function(x,y,x1,y1,c=ink,w=.21,l=1){
 if(c%in%pastels[1:4]){
  grid.segments(u(x),u(H-y),u(x1),u(H-y1),gp=gp(outline,w+.14,l))
  if(l!=1)return(invisible(NULL))
 }
 grid.segments(u(x),u(H-y),u(x1),u(H-y1),gp=gp(c,w,l))
}
boxx=function(x,y,w,h,col)grid.rect(u(x),u(H-y),u(w),u(h),just=c('left','top'),gp=gpar(fill=col,col=if(col%in%pastels[1:4] && (h<3.3 || w==5.3))outline else NA,lwd=.42))
path=function(x,y,col,w=.39,lt=1){
 # Match the physical dash lengths of the pastel stroke and the keyline.
 fn=function(w0,lt0)grid.lines(u(x),u(H-y),gp=gp(col=if(w0>w)outline else col,w=w0,lt=lt0))
 if(lt==1){fn(w+.16,1); fn(w,1)}
 else if(lt=='52'){fn(w*1.5,'42'); fn(w,'63')}
 else {fn(w*1.5,'22');fn(w,'33')}
}
dot=function(x,y,col=B,k=1,s=0.87){
 grid.points(u(x),u(H-y),pch=c(21,22,24,23,25,21)[k],size=u(2.85*s),gp=gpar(lwd=.68,fill=if(k==6)'white' else col,col=outline))
}
fmt=function(z)gsub('-','−',format(round(z,6),trim=T,scientific=F),fixed=T)
start=function(name,h){
 H<<-h; id<<-name; panels<<-character()
 cairo_pdf(paste0("outputs/Figures/",name,".pdf"),width=179.5/25.4,height=h/25.4,family="Arial",bg="white")
 grid.newpage()
}
end=function(){stopifnot(length(panels)%in%4:10,identical(panels,letters[seq_along(panels)]));invisible(dev.off());cat(id,length(panels),"panels\n")}
panel=function(k,x,y,w,h,title){
 panels<<-c(panels,k);tag<<-paste0(id,k)
 txt(x+.2,y+2,k,8,'left',ink,T);txt(x+5,y+2,title,7,'left',ink,T)
 c(x,y,w,h)
}
saveData=function(d){
 stopifnot(!tag%in%logtags);logtags<<-c(logtags,tag)
 if('display'%in%names(d)) names(d)[match(c('display','panel','title','unit','multiplier'),names(d))]=c('source_display','source_panel','source_title','source_unit','source_multiplier')
 d=data.frame(figure_panel=tag,d,check.names=F)
 write.csv(d,paste0('outputs/SourceData/',tag,'.csv'),row.names=FALSE,na="",fileEncoding='UTF-8')
}
logtags=character()
artwork=c(Fig1a='art/1 - Matched Score Timeline.png',Fig2a='art/2 - Which Cue Reveals Intervention.png',Fig5a='art/3 - Model information pathways.png')
place=function(p){
 force(p)
 img=readPNG(checked(artwork[[tag]]),native=TRUE)
 width=min(p[3]-3,(p[4]-7)*ncol(img)/nrow(img))
 height=width*nrow(img)/ncol(img)
 grid.raster(img,x=u(p[1]+p[3]/2),y=u(H-p[2]-(p[4]+5)/2),width=u(width),height=u(height),interpolate=TRUE)
}
key=function(x,y,names,cols=tone,ks=seq_along(names),dx=NULL){
 for(j in seq_along(names)){
  dot(x,y,cols[j],ks[j],.72);txt(x+2,y,names[j],6.1,'left')
  x=x+if(is.null(dx))convertWidth(grobWidth(textGrob(names[j],gp=gpar(fontfamily='Arial',fontsize=6.1))),'mm',valueOnly=T)+6.4 else dx
 }
}
norm=function(a,r,l,h)l+(a-r[1])/diff(r)*(h-l)
std=function(labels,val,lo=NA_real_,hi=NA_real_,series='Estimate',n=NA,adj=NA) data.frame(label=labels,series=series,value=val,low=lo,high=hi,n=n,holm=adj)
S=function(keys,labs,m=100,group='Estimate'){
 d=D[match(keys,D$contrast),];stopifnot(!anyNA(d$estimate));std(labs,d$estimate*m,d$lower*m,d$upper*m,group,d$n,d$holm)
}
other=function(i){d=O[O$id==i,];std(d$label,d$value,d$low,d$high,n=d$n)}
mult=function(d,m){d[,c('value','low','high')]=d[,c('value','low','high')]*m;d}
# Horizontal coefficient panels, with optional grouped estimates and interval whiskers.
forest=function(p,d,ticks,unit,margin=22,co=tone,ref=0,labs=NULL,leg=NULL,point=NULL,ann=NULL,lim=range(ticks),pad=0,tracks=F,highlight=NULL,signif=F){
 force(p);saveData(d);g=unique(d$series);lab=unique(d$label);if(is.null(labs))labs=lab
 x=p[1]+margin;r=p[1]+p[3]-3-pad;a=p[2]+5.7+if(is.null(leg))0 else 5;b=p[2]+p[4]-10
 X0=function(t)norm(t,lim,x,r)
 if(!is.null(leg))key(p[1]+5,p[2]+7.4,leg,co)
 if(!is.null(highlight))for(i in highlight)boxx(p[1]+1,a+(i-1)*(b-a)/length(lab),p[3]-2,(b-a)/length(lab),pale)
 if(!is.na(ref))seg(X0(ref),a,X0(ref),b,M,.21,'33')
 stopifnot(length(labs)==length(lab), all(range(c(d$value,d$low,d$high),na.rm=T)>=lim[1]-1e-7),max(c(d$value,d$high),na.rm=T)<=lim[2]+1e-7)
 for(i in seq_along(lab)){
  y=a+(i-.5)*(b-a)/length(lab);j0=which(d$label==lab[i]);txt(x-2,y,labs[i],6.35,'right',b=any(i%in%highlight))
  if(tracks&&any(is.finite(d$value[j0])))seg(x,y,r,y,grey,.15)
  for(j in j0){
   k=match(d$series[j],g);yy=y+(k-(length(g)+1)/2)*min(2.8,(b-a)/length(lab)/length(g)*.8)
   cc=if(!is.null(point))point[j] else co[k]
   if(is.na(d$value[j])){txt(x+7,yy,'No match',6.1,col=M);next}
   if(is.finite(d$low[j])){seg(X0(d$low[j]),yy,X0(d$high[j]),yy,cc,.34)
   for(z in c(d$low[j],d$high[j]))seg(X0(z),yy-.55,X0(z),yy+.55,cc,.22)}
   dot(X0(d$value[j]),yy,cc,if(signif)if(!is.na(d$holm[j])&&d$holm[j]<.05)1 else 6 else k,.82)
  }
  if(!is.null(ann))txt(r+2,y,ann[i],6.1,'left')
 }
 seg(x,b,r,b);seg(X0(ticks),b,X0(ticks),b+.85)
 txt(X0(ticks),b+2.9,fmt(ticks),6.05);txt((x+r)/2,b+7,unit,6.5)
}
curveP=function(p,d,yt,yname,co=tone,xt=NULL,xname='Hidden units',leg=unique(d$series),ylim=range(yt),xlabs=NULL,logy=F,band=F,mark=T,event=NULL,catx=TRUE,connect=TRUE,reference=NULL,margin=14,small=F){
 force(p);saveData(d);g=unique(d$series);labs=unique(d$label)
 x=p[1]+margin;r=p[1]+p[3]-3.5;a=p[2]+7+if(is.null(leg))0 else 5.3;b=p[2]+p[4]-10.2
 if(!is.null(leg))key(p[1]+5,p[2]+7.2,leg,co)
 if(catx){pos=match(d$label,labs);ticks=seq_along(labs);if(is.null(xlabs))xlabs=labs}else{pos=as.numeric(d$label);ticks=xt;if(is.null(xlabs))xlabs=xt}
 xx=function(t)norm(t,range(pos),x+1.6,r-1.6)
 yy=function(t)if(logy)norm(log10(t),log10(ylim),b,a) else norm(t,ylim,b,a)
 vals=c(d$value,d$low,d$high);stopifnot(all(is.finite(d$value)),all(is.na(d$low)==is.na(d$high)))
 if(min(vals,na.rm=T)<ylim[1]-1e-6||max(vals,na.rm=T)>ylim[2]+1e-6)stop(tag," outside scale ",paste(range(vals,na.rm=T),collapse=','))
 if(!is.null(event)){boxx(x,a,xx(event)-x,b-a,tint(Y,.24));seg(xx(event),a,xx(event),b,M,.22,'33');txt(xx(event)+2,a+1.2,'Noise off',6.1,'left',M)}
 if(!is.null(reference))seg(x,yy(reference),r,yy(reference),M,.2,'33')
 seg(x,a,x,b);seg(x,b,r,b);seg(x-.8,yy(yt),x,yy(yt));seg(xx(ticks),b,xx(ticks),b+.8)
 txt(x-1.6,yy(yt),if(logy)format(yt,scientific=FALSE,trim=TRUE) else fmt(yt),6.1,'right')
 txt(xx(ticks),b+2.9,xlabs,if(small)5.5 else 6.1)
 txt((x+r)/2,b+7.1,xname,6.5);txt(p[1]+2.3,(a+b)/2,yname,6.5,rot=90)
 for(k in seq_along(g)){
  j=which(d$series==g[k]);xx0=xx(pos[j]);v=yy(d$value[j]);cc=co[k]
  if(!connect)xx0=xx0+(k-(length(g)+1)/2)*1.18
  if(all(is.finite(d$low[j]))){
   lo=yy(d$low[j]);hi=yy(d$high[j])
   if(band)grid.polygon(u(c(xx0,rev(xx0))),u(H-c(lo,rev(hi))),gp=gpar(col=NA,fill=adjustcolor(cc,.43))) else {
    seg(xx0,lo,xx0,hi,cc,.22);for(t in list(lo,hi))seg(xx0-.54,t,xx0+.54,t,cc,.2)
   }
  }
  if(connect)path(xx0,v,cc,.4,if(k==2)'52' else if(k==3)'22' else 1)
  if(mark)dot(xx0,v,cc,k,if(small).62 else .78) else {at=seq(2,length(v),by=5);dot(xx0[at],v[at],cc,k,.55)}
 }
}
counts=function(p,d,margin=23,co=B,unit='Share of comparisons (%)',neg=NULL){
 force(p);saveData(d);x=p[1]+margin;r=p[1]+p[3]-14;a=p[2]+6;b=p[2]+p[4]-10
 for(i in seq_len(nrow(d))){
  y=a+(i-.5)*(b-a)/nrow(d);w=r-x
  txt(x-2,y,d$label[i],6.3,'right');boxx(x,y-1.28,w,2.56,tint(neutral,.52))
  if(d$value[i]>0)boxx(x,y-1.28,w*d$value[i]/d$n[i],2.56,rep_len(co,nrow(d))[i])
  if(!is.null(neg)&&neg[i]>0)boxx(r-w*neg[i]/d$n[i],y-1.28,w*neg[i]/d$n[i],2.56,R)
  txt(r+1.8,y,sprintf('%d/%d',d$value[i],d$n[i]),6.2,'left')
 }
 tx=c(x,(r+x)/2,r);seg(x,b,r,b);seg(tx,b,tx,b+.8);txt(tx,b+2.9,c('0','50','100'),6.1)
 txt((x+r)/2,b+7,unit,6.5)
}
# Panel coordinates in physical mm, using the top left as the origin.
two=function(l,i,t,h=50,y=1)panel(l,1+(i-1)*91,y,86.5,h,t)
three=function(l,i,t,h=50,y=1)panel(l,1+(i-1)*60.4,y,56.5,h,t)
