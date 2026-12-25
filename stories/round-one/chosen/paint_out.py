"""Shot 5, picture F: paint out the extra little man on the right. The table and the mat are copied from beside him, the sleeve from its own folds."""
import sys, cv2, numpy as np
im=cv2.imread(sys.argv[1]); h,w=im.shape[:2]
def poly(p):
    m=np.zeros((h,w),np.uint8); cv2.fillPoly(m,[np.array(p,np.int32)],255); return m
gone=poly([(966,440),(985,418),(1030,408),(1075,415),(1098,440),(1104,500),(1100,545),(1132,600),(1134,660),(1122,740),(1040,752),(955,730),(936,650),(940,590),(965,545)])
sleeve=poly([(900,380),(1050,372),(1085,400),(1109,440),(1106,470),(1090,502),(1055,528),(1000,546),(900,560)])
yy=np.arange(h)[:,None]*np.ones((1,w),int)
out=im.astype(np.float32)
sx=np.roll(im,-196,axis=1).astype(np.float32)                 # table, from 196 px to the right, same height so the seam lines up
mat=np.roll(im,-150,axis=1).astype(np.float32)
arm=np.roll(np.roll(im,122,axis=1),30,axis=0).astype(np.float32)   # the sleeve, from up its own arm
def lay(base,src,mask,soft):
    a=cv2.GaussianBlur(mask,(0,0),soft)[...,None]/255.; a=np.where(mask[...,None]>0,np.clip(a*2-.0,0,1),0); return base*(1-a)+src*a
table=((gone>0)&(yy>=541)).astype(np.uint8)*255; back=((gone>0)&(yy<541)&(sleeve==0)).astype(np.uint8)*255; cloth=((gone>0)&(yy<548)&(sleeve>0)).astype(np.uint8)*255
arm=np.roll(np.roll(im,92,axis=1),118,axis=0)                 # the sleeve, from higher up the same arm
# first a rough fill, so nothing of the little man is left to bleed into the blend
o=im.copy(); o[table>0]=sx.astype(np.uint8)[table>0]; o[back>0]=mat.astype(np.uint8)[back>0]; o[cloth>0]=arm[cloth>0]
# the table row by row: from the colour left of the gap to the colour right of it, plus the fine grain from beside it
x0,x1,y0=934,1138,541
L=cv2.GaussianBlur(im[y0:,x0-10:x0].astype(np.float32).mean(1,keepdims=True),(1,3),0); Rr=cv2.GaussianBlur(im[y0:,x1:x1+10].astype(np.float32).mean(1,keepdims=True),(1,3),0)
s=np.linspace(0,1,x1-x0)[None,:,None]; grain=im[y0:,1140:1140+x1-x0].astype(np.float32); grain=grain-cv2.GaussianBlur(grain,(0,0),9)
o[y0:,x0:x1]=np.clip(L*(1-s)+Rr*s+grain*.8,0,255)
on=((sleeve>0)&(gone>0)&(yy>=y0)); o[on]=arm[on]                # the sleeve lies on top of the table
keep=((sleeve>0)&(gone==0)&(yy>=y0)); o[keep]=im[keep]
warm=(cloth>0)&(o[...,2].astype(int)>o[...,0].astype(int)+6); o=cv2.inpaint(o,cv2.dilate(warm.astype(np.uint8)*255,np.ones((7,7))),7,cv2.INPAINT_TELEA)
edge=cv2.dilate(cv2.morphologyEx(cloth,cv2.MORPH_GRADIENT,np.ones((5,5))),np.ones((3,3)))&gone
o=cv2.inpaint(o,edge,4,cv2.INPAINT_TELEA)
line=np.zeros((h,w),np.uint8); cv2.polylines(line,[np.array([(1106,468),(1098,490),(1078,512),(1048,530),(1000,545),(955,553)],np.int32)],False,255,3,cv2.LINE_AA)
a=line[...,None]/255.*.85; o=(o*(1-a)+np.array([92,72,66])*a).astype(np.uint8)       # the sleeve's lower outline, in the drawing's own line colour
cv2.imwrite(sys.argv[2],o)
