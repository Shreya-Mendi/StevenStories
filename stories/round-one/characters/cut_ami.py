"""Cut the right-hand doll out of AMI_plain_s2, fill the side her neighbour hides from her own other side, make her stripes red and navy.

  python stories/round-one/characters/cut_ami.py stories/round-one/characters/AMI.png
"""
import cv2, numpy as np, sys
SRC='data/processed/stills/round-one/fixes/designs/AMI_plain_s2.png'
im=cv2.imread(SRC); h,w=im.shape[:2]
def poly(p):
    m=np.zeros((h,w),np.uint8); cv2.fillPoly(m,[np.array(p,np.int32)],255); return m
# needle and the loose loops to the right of the hanging strand: painted out
bg=np.array(im[300:340,1290:1335].reshape(-1,3).mean(0))
needle=poly([(1218,416),(1216,402),(1272,358),(1290,360),(1292,470),(1272,540),(1255,535),(1255,405),(1236,408)])
loop=poly([(1219,500),(1246,500),(1246,535),(1219,535)])
AX=1070                                                                      # her middle
# where the neighbour covers her, by eye off the grid
cover=poly([(840,130),(872,130),(880,190),(893,222),(925,268),(941,325),(943,378),(934,392),(932,440),(921,482),(914,500),(906,545),(893,580),(870,600),(870,640),(840,640)])
sil_right=np.zeros((h,w),np.uint8)
edge=[(1070,160),(1130,170),(1180,200),(1215,235),(1240,275),(1252,320),(1254,360),(1251,390),(1240,405),(1222,418),(1207,432),(1216,470),(1221,500),(1218,535),(1210,560),(1198,585),(1188,605),(1160,619),(1070,616)]
cv2.fillPoly(sil_right,[np.array(edge,np.int32)],255)
clean=im.copy()
clean[(needle>0)|(loop>0)]=bg
inside=(needle>0)&(sil_right>0)
clean=cv2.inpaint(clean,(cv2.dilate(inside.astype(np.uint8)*255,np.ones((5,5)))),5,cv2.INPAINT_TELEA) if inside.any() else clean
eye=np.zeros((h,w),np.uint8); cv2.ellipse(eye,(1193,366),(27,34),0,0,360,255,-1)
src=cv2.inpaint(clean,eye,7,cv2.INPAINT_TELEA)                                   # one eye a side: hers is already on the visible part
M=np.float32([[-1,0,2*AX],[0,1,0]])
mir=cv2.warpAffine(src,M,(w,h),borderValue=tuple(float(x) for x in bg)); mirsil=cv2.warpAffine(sil_right,M,(w,h))
fill=np.where(mirsil[...,None]>0,mir,bg[None,None]).astype(np.uint8)
a=cv2.GaussianBlur(cover,(9,9),0)[...,None]/255.
out=clean*(1-a)+fill*a
out[:, :860]=bg
# leftover neighbour yarn on the floor, left of her
out[poly([(840,590),(893,585),(905,612),(935,626),(935,640),(840,645)])>0]=bg
out=out.astype(np.uint8)
# stripes: orange to red, tan and pale blue to navy, only below her neck
body=poly([(880,440),(960,442),(1206,434),(1235,470),(1235,615),(880,625)])
hsv=cv2.cvtColor(out,cv2.COLOR_BGR2HSV).astype(np.float32); H,S,V=hsv[...,0]*2,hsv[...,1]/255,hsv[...,2]/255
B=body>0; orange=B&(H>3)&(H<45)&(S>.3)&(np.arange(h)[:,None]<540)|B&(H>3)&(H<45)&(S>.42); tan=B&(H<45)&(S>.17)&(S<=.42)&(V>.6)&(np.arange(h)[:,None]>540); blue=B&(H>180)&(H<280)&(S>.15)
def soft(m): return cv2.GaussianBlur(m.astype(np.float32),(5,5),0)[...,None]
def to(hue,sat,val): return cv2.cvtColor(np.stack([np.full_like(V,hue/2),np.clip(sat,0,1)*255,np.clip(val,0,1)*255],-1).astype(np.uint8),cv2.COLOR_HSV2BGR).astype(np.float32)
o=out.astype(np.float32)
for m,c in ((orange,to(355,np.maximum(S*.95,.6),V*.85)),(tan,to(222,np.full_like(S,.62),V*.45)),(blue,to(222,np.maximum(S*1.25,.55),V*.75))): o=o*(1-soft(m))+c*soft(m)
x0,y0,n=820,140,500                                                          # a square, her in the middle: CLIP's image encoder crops to one
sq=np.full((n,n,3),bg,np.float32); yy=min(h-y0,n); sq[:yy]=o[y0:y0+yy,x0:x0+n]
cv2.imwrite(sys.argv[1],np.clip(cv2.resize(sq,(768,768),interpolation=cv2.INTER_CUBIC),0,255).astype(np.uint8))
