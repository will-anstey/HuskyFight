# Export and checks

Contents: what is delivered, commands, checks on takes, checks on the finished files, the flash check, last look, cleaning up.

## Delivered files

| File | Format | Size last time (45 s) |
|---|---|---|
| `...-4K.mp4` | HEVC Main 10, 3840 x 2160, 60, about 60 Mbit/s, tag hvc1 | 349 MB |
| `...-1080p.mp4` | H.264 High, 8 bit, 15.5 Mbit/s in two passes | 90 MB (stays under GitHub's 100 MB) |
| `...-poster.png` | one picture of the master, the title with the hero | 41 MB (16 bit; make an 8 bit one of about 10 MB too) |

Sound in both: AAC 320 kbit/s, 48 kHz. For YouTube upload the 4K file: only then does it offer 2160p60. For Instagram, TikTok and Shorts make an upright cut of its own, not a crop.

## Commands

The colours are not converted. The master holds values with the sRGB curve, and both files say so (1-13-1).

```sh
tags=(-color_primaries bt709 -color_trc iec61966-2-1 -colorspace bt709 -color_range tv)
# Apple's encoder: the one of ffmpeg added 2 dB to the peaks of our mix.
aac=(-c:a aac_at -aac_at_mode cbr -aac_at_quality 0 -b:a 320k -ar 48000 -ac 2 -af "apad,atrim=0:$length")
big=(-i master.mov -i mix.wav -map 0:v:0 -map 1:a:0 -t $length)

ffmpeg $big -vf format=yuv420p10le -c:v libx265 -preset medium -profile:v main10 -b:v 60M \
  -x265-params "colorprim=bt709:transfer=iec61966-2-1:colormatrix=bt709:range=limited:vbv-maxrate=90000:vbv-bufsize=90000:keyint=120:aq-mode=3" \
  -tag:v hvc1 $tags $aac -movflags +faststart 4K.mp4

small="scale=1920:1080:flags=lanczos+accurate_rnd+full_chroma_int:sws_dither=ed,format=yuv420p"
x264=(-c:v libx264 -preset slow -profile:v high -level 4.2 -b:v 15500k -maxrate 24M -bufsize 30M -g 120 -x264-params colorprim=bt709:transfer=iec61966-2-1:colormatrix=bt709:range=tv)
ffmpeg $big -vf $small $x264 -pass 1 -passlogfile work/x264 $tags -an -f null -
ffmpeg $big -vf $small $x264 -pass 2 -passlogfile work/x264 $tags $aac -movflags +faststart 1080p.mp4

ffmpeg -ss 40.65 -i master.mov -frames:v 1 -vf "scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=lanczos+accurate_rnd+full_chroma_int,format=rgb48be" -color_trc iec61966-2-1 poster.png
```

About 20 minutes on all cores. For a trial `hevc_videotoolbox` and `h264_videotoolbox`, but only while nothing else draws. For a draft to look at: `libx264 -preset slow -crf 17`.

A sheet of the whole film without the GPU, two pictures for every beat (10.546875 pictures apart at this tempo), a row is two bars:

```sh
ffmpeg -i draft.mov -frames:v 1 -vf "select='eq(n,round(selected_n*10.546875))',scale=320:180:flags=area,tile=16x16:padding=6:margin=6" sheet.png
```

## Before the export: takes

Compare every 4K take with its draft, both scaled to 160 x 90:
- same number of pictures as in the `.json`, same list of events
- mean difference from the draft at most 14 of 255. More means that chance or timing differ
- no picture that is brighter or darker than its neighbours by 8 more than in the draft (a flash made by the renderer)
- no black picture, no picture equal to the one before

These are hints and not verdicts: in the last run 15 of 43 takes were named, mostly fast shots, fights and the planned black of s28, and each was looked at and was fine.

## Finished files

Make the script end with an error if one of these is wrong:
- number of pictures and length exact (2,700 for 45 s), 60/1, sound as long as the picture, starts at 0
- pixel format, codec tag `hvc1`, colour tags bt709 / iec61966-2-1 / bt709
- index at the front (`moov` before `mdat`)
- integrated loudness -14 ± 1.5 LUFS, true peak at most -0.9 dBTP, **measured on the mp4** (`ebur128=peak=true`)
- black pictures only where planned (here: the first picture, the last beat of bar 28, the last three pictures), no frozen ones
- every hard cut within 12 ms of a half beat, and the sound rises there
- flashes, next chapter

## Flashes

Rule of the broadcasters (ITU-R BT.1702, Ofcom): never more than three flashes within a second on more than a quarter of the picture. A flash is a change of relative luminance by at least 0.1 and back again, while the darker side is below 0.8. For deep red a change of the
red share counts the same way. Fast cuts count too. This is a careful estimate and not one of the certified tools, say so in the report.

This is the heart of the check (numpy, film scaled to 384 x 216, `rgb24`). More than six steps in a chain are too many:

```python
import numpy as np
FPS,NEAR,AREA=60,5,.25
LUT=np.arange(256)/255; LUT=np.where(LUT<=.04045,LUT/12.92,((LUT+.055)/1.055)**2.4).astype(np.float32)

def chains(v):
    """[(steps, first picture, last picture, share of the picture, brightness or deep red, the pictures of the steps)], the longest first"""
    n=len(v); out=[]; small=np.stack([LUT[p].reshape(18,12,32,12,3).mean((1,3)) for p in v])
    for W,H in ((16,9),(32,18)):
        l=small.reshape(n,H,18//H,W,32//W,3).mean((2,4)).reshape(n,H*W,3)
        Y=l@np.array([.2126,.7152,.0722],np.float32); R=np.where(l[...,0]/(l.sum(2)+1e-6)>=.8,np.maximum(0,l[...,0]-l[...,1]-l[...,2])*320,0)
        for name,x,size,top in (('brightness',Y,.1,.8),('deep red',R,20,1e9)):
            # Per field: the pictures in which a rise or a fall of the full size was complete, in turn.
            up=np.zeros(x.shape,bool); dn=np.zeros(x.shape,bool); lo=x[0].copy(); hi=x[0].copy(); way=np.zeros(x.shape[1],int)
            for i in range(1,n):
                c=x[i]; lo=np.minimum(lo,c); hi=np.maximum(hi,c)
                u=(way<=0)&(c-lo>=size)&(lo<top); d=(way>=0)&(hi-c>=size)&(c<top)&~u
                up[i],dn[i]=u,d; way=np.where(u,1,np.where(d,-1,way)); hi=np.where(u|d,c,hi); lo=np.where(u|d,c,lo)
            # The whole picture: the steps, each with the fields that took part.
            steps=[]
            for sign,e in ((1,up),(-1,dn)):
                i=0
                while i<n:
                    m=e[max(0,i-NEAR+1):i+1].any(0)
                    if m.mean()>=AREA:
                        k,best=i,m
                        for j in range(i+1,min(n,i+NEAR)):                # the step may still be growing
                            q=e[j-NEAR+1 if j>=NEAR else 0:j+1].any(0)
                            if q.mean()>best.mean(): k,best=j,q
                        steps.append((i,sign,best)); i=k+NEAR-1
                    i+=1
            steps.sort(key=lambda s:s[0])
            for s in range(len(steps)):
                chain,fields=[s],steps[s][2]
                for t in range(s+1,len(steps)):
                    if steps[t][0]-steps[s][0]>=FPS: break
                    both=fields&steps[t][2]
                    if steps[t][1]!=steps[chain[-1]][1] and both.mean()>=AREA: chain.append(t); fields=both
                out.append((len(chain),steps[s][0],steps[chain[-1]][0],fields.mean(),name,[steps[k][0] for k in chain]))
    return sorted(out,key=lambda c:(-c[0],c[1]))
```

Test it with films whose answer is known before you trust it: 4 changes a second on the whole picture (8 steps), 3 a second (6), 4 a second on a fifth of the picture (0), weak changes from 95 to 80 (0), deep red (8), soft waves (8), a burst on every beat
at 170 beats a minute (6, just allowed), on every half beat (11), a fine pattern that moves past (not a flash).

What helped: less light on the entrances of fast shots, the first picture of a new shot no more than a tenth brighter than the last one before it, dark behind words that stays through the cut, bursts that are not white.

## Last look

Take pictures out of the finished mp4, not out of the master: every name card, the title, the end card, the first and the last picture, and the darkest and the brightest moment. Look at them in full size and once 400 pixels wide, as on a phone. Look through the film as single
pictures for anything that must not be published (rules in `SKILL.md`). Then ask the user to watch and to listen.

## Afterwards

`build/` had 21 GB, 16 of them 4K takes. Say so, and that everything in it can be made again. On the machine of this project nothing of a trailer goes into git unless the user asks for it.
