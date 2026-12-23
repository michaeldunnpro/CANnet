"""Film for dot.py: Ca II H and predicted field, frames lined up, one image per 30 s, 10 per second"""
import sys;sys.path[:0]=['solar_magnetograms','solar_bright_points']
import numpy as np,dot as D,subprocess
from scipy import ndimage as N
from PIL import Image,ImageDraw,ImageFont
from matplotlib import colormaps,font_manager as fm
names,s,S=D.film();q=2*D.FINE/D.PIXEL
sh=S/q;lo,hi=sh.min(0),sh.max(0)
F=[n for n in names if (D.DATA/'predicted'/f'{n}.npz').exists()];h0,w0=np.load(D.DATA/'predicted'/f'{F[0]}.npz')['p'].shape
# common area: scene position = pixel + shift
r0,c0=np.ceil(hi).astype(int);H,W=int(h0+lo[0]-r0)-2,int(w0+lo[1]-c0)-2
if len(sys.argv)>2: F=F[::int(sys.argv[2])]
hh,ww=H//2*2,W//2*2;top=56;gap=16;TW,TH=2*ww+gap,(hh+top+30)//2*2
f1,f2=(ImageFont.truetype(fm.findfont('DejaVu Sans'),k) for k in(20,17));mg,gr=colormaps['magma'],colormaps['gray']
P=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{TW}x{TH}','-r','10','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',sys.argv[1]],stdin=subprocess.PIPE)
r,c=np.mgrid[0:hh,0:ww].astype(np.float32);prev=None
for n in F:
    z=np.load(D.DATA/'predicted'/f'{n}.npz');k=sh[names.index(n)]
    at=lambda a:N.map_coordinates(a.astype(np.float32),[r+r0-k[0],c+c0-k[1]],order=1,mode='nearest')
    p,ca=at(z['p']),np.exp(at(z['ca'])/2)
    im=np.zeros((TH,TW,3),np.uint8)
    im[top:top+hh,:ww]=(gr(np.clip((ca[::-1]-.6)/1.5,0,1))[...,:3]*255).astype(np.uint8);im[top:top+hh,ww+gap:]=(mg(np.clip(p[::-1]/1.5,0,1))[...,:3]*255).astype(np.uint8)
    I=Image.fromarray(im);d=ImageDraw.Draw(I)
    d.text((8,5),'Dutch Open Telescope, Ca II H',font=f1,fill='white');d.text((ww+gap+8,5),'Predicted field strength (not measured)',font=f1,fill='white')
    d.text((8,30),f'15 Oct 2007  {n[:2]}:{n[2:4]}:{n[4:]} UT',font=f2,fill='#cccccc');d.text((ww+gap+8,30),'black 0, white 1.5 % |Stokes V| or more',font=f2,fill='#cccccc')
    L=10/(2*D.FINE);y=top+hh+10;d.line((8,y,8+L,y),fill='white',width=3);d.text((16+L,y-10),'10 arcsec = 7,200 km',font=f2,fill='white')
    P.stdin.write(np.asarray(I).tobytes())
P.stdin.close();P.wait();print(len(F),'frames',TW,TH)
