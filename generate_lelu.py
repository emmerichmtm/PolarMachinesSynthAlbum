#!/usr/bin/env python3
"""
generate_lelu.py

Generates the track **Lelu** (formerly Aika_v23): ABABCCA, rhythm-focused, no sustained lead notes,
with a wooden pendulum tic-tac, and optional sample opener.

Output: stereo 16-bit WAV at 44.1kHz.

Usage:
  python src/generate_lelu.py --out renders/04_Lelu.wav --overlay assets/starting_shot.wav
"""

import argparse, os, wave
import numpy as np

SR = 44100
HARM_MINOR = np.array([0,2,3,5,7,8,11], dtype=np.int32)

def read_wav_any(path: str):
    with wave.open(path,"rb") as wf:
        ch=wf.getnchannels(); sw=wf.getsampwidth(); fr=wf.getframerate()
        n=wf.getnframes(); raw=wf.readframes(n)
    if sw != 2:
        raise ValueError("Only 16-bit WAV supported")
    x=np.frombuffer(raw, dtype=np.int16).astype(np.float32)/32768.0
    x=x.reshape(-1,ch)
    if ch==1: x=np.repeat(x,2,axis=1)
    return x[:,:2].copy(), fr

def resample_linear(stereo: np.ndarray, sr_in: int, sr_out: int = SR) -> np.ndarray:
    if sr_in == sr_out:
        return stereo.astype(np.float32, copy=False)
    n_in=len(stereo); dur=n_in/sr_in; n_out=int(round(dur*sr_out))
    if n_out<=1: return np.zeros((max(1,n_out),2), dtype=np.float32)
    t_out=np.linspace(0, n_in-1, n_out, dtype=np.float32)
    i0=np.floor(t_out).astype(np.int32)
    i1=np.clip(i0+1,0,n_in-1)
    frac=(t_out-i0).astype(np.float32)
    return ((1-frac)[:,None]*stereo[i0,:] + frac[:,None]*stereo[i1,:]).astype(np.float32)

def write_wav(path: str, stereo: np.ndarray):
    stereo=np.clip(stereo,-1,1).astype(np.float32)
    pcm=(stereo*32767).astype(np.int16)
    with wave.open(path,"wb") as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

def softclip_normalize(stereo: np.ndarray, target: float = 0.92) -> np.ndarray:
    y=np.tanh(1.6*stereo).astype(np.float32)
    peak=float(np.max(np.abs(y)))
    if peak>0: y*=target/peak
    return y

def pan_gains(pan: float):
    pan=float(np.clip(pan,-1,1))
    ang=(pan+1.0)*np.pi/4.0
    return float(np.cos(ang)), float(np.sin(ang))

def add_mono(st: np.ndarray, start: int, mono: np.ndarray, pan: float = 0.0):
    if start>=len(st): return
    end=min(len(st), start+len(mono))
    mono=mono[:end-start]
    lg, rg = pan_gains(pan)
    st[start:end,0] += mono*lg
    st[start:end,1] += mono*rg

def exp_env(L: int, attack_s: float, decay_s: float) -> np.ndarray:
    t=np.arange(L, dtype=np.float32)/SR
    a=1.0-np.exp(-t/max(1e-4,attack_s))
    d=np.exp(-t/max(1e-4,decay_s))
    return (a*d).astype(np.float32)

def sine(freq: float, L: int, phase: float = 0.0) -> np.ndarray:
    t=np.arange(L, dtype=np.float32)/SR
    return np.sin(2*np.pi*freq*t + phase).astype(np.float32)

def tri(freq: float, L: int) -> np.ndarray:
    t=np.arange(L, dtype=np.float32)/SR
    ph=(freq*t) % 1.0
    return (2*np.abs(ph-0.5)-1).astype(np.float32)

def kick(dur=0.18, f0=95, f1=42, amp=0.8):
    L=int(dur*SR)
    t=np.arange(L, dtype=np.float32)/SR
    f=f0*(f1/f0)**(t/max(1e-6,dur))
    phase=2*np.pi*np.cumsum(f)/SR
    x=np.sin(phase).astype(np.float32)
    env=exp_env(L,0.002,0.06)
    return (amp*x*env).astype(np.float32)

def snare(dur=0.14, amp=0.35, seed=0):
    rng=np.random.default_rng(seed)
    L=int(dur*SR)
    n=rng.standard_normal(L).astype(np.float32)
    n=np.concatenate([[0.0], np.diff(n)]).astype(np.float32)
    env=exp_env(L,0.001,0.05)
    tone=0.25*sine(180,L)
    return (amp*(0.8*n+tone)*env).astype(np.float32)

def hat(dur=0.06, amp=0.16, seed=0):
    rng=np.random.default_rng(seed)
    L=int(dur*SR)
    n=rng.standard_normal(L).astype(np.float32)
    n=np.concatenate([[0.0], np.diff(n)]).astype(np.float32)
    env=exp_env(L,0.001,0.02)
    return (amp*n*env).astype(np.float32)

def wood_tick(dur=0.05, amp=0.22, f=1600, seed=0):
    rng=np.random.default_rng(seed)
    L=int(dur*SR)
    env=exp_env(L,0.001,0.020)
    click=np.tanh(2.0*rng.standard_normal(L).astype(np.float32)).astype(np.float32)
    tone=sine(f,L)
    return (amp*(0.60*click+0.40*tone)*env).astype(np.float32)

def pendulum_tic(dur=0.07, amp=0.20, f=1100, seed=0):
    rng=np.random.default_rng(seed)
    L=int(dur*SR)
    env=exp_env(L,0.002,0.030)
    click=np.tanh(1.7*rng.standard_normal(L).astype(np.float32)).astype(np.float32)
    body=0.65*sine(f,L) + 0.35*sine(f*2.2, L, 0.4)
    return (amp*(0.55*click+0.45*body)*env).astype(np.float32)

def pluck(freq, dur=0.22, amp=0.10, seed=0):
    rng=np.random.default_rng(seed)
    L=int(dur*SR)
    x=0.7*sine(freq,L) + 0.2*sine(2*freq,L,0.3) + 0.1*sine(3*freq,L,0.6)
    x += 0.03*np.tanh(2.0*rng.standard_normal(L).astype(np.float32)).astype(np.float32)
    env=exp_env(L,0.002,0.11)
    return (amp*np.tanh(1.4*x)*env).astype(np.float32)

def bass_pluck(freq, dur=0.22, amp=0.18):
    L=int(dur*SR)
    x=0.85*sine(freq,L,0.1) + 0.15*tri(freq,L)
    env=exp_env(L,0.002,0.10)
    return (amp*np.tanh(1.25*x)*env).astype(np.float32)

def midi_to_freq(m): return 440.0*(2.0**((m-69)/12))
def degree_to_midi(root_midi, degree, oct_shift=0):
    d=int(degree); octs, idx=divmod(d, len(HARM_MINOR))
    return int(root_midi + 12*(octs+oct_shift) + int(HARM_MINOR[idx]))

def generate_lelu(sample_overlay: str | None):
    bpm=128.0
    beat=60.0/bpm
    bar=4*beat
    A_bars=16; B_bars=16; C_bars=12
    sections=[("A",A_bars),("B",B_bars),("A",A_bars),("B",B_bars),("C",C_bars),("C",C_bars),("A",A_bars)]
    total_s=sum(bars*bar for _,bars in sections)+4.0
    N=int(total_s*SR)
    st=np.zeros((N,2), dtype=np.float32)

    root_midi=57
    prog=[0,5,2,6]
    def chord_root(bar_index): return prog[(bar_index//2)%len(prog)]

    def add_tictac(t0_s, bars, seed=0, amp=0.22):
        steps_per_bar=8; step=bar/steps_per_bar
        for b in range(bars):
            base=t0_s + b*bar
            for s in range(steps_per_bar):
                tt=base + s*step
                i=int(tt*SR)
                pan=-0.10 if (s%2==0) else 0.10
                f=1050 if (s%2==0) else 1180
                add_mono(st, i, pendulum_tic(amp=amp, f=f, seed=seed+b*37+s), pan=pan)

    def add_drums(t0_s, bars, seed=0, density=1.0):
        rng=np.random.default_rng(seed)
        steps=16; step=bar/steps
        for b in range(bars):
            base=t0_s + b*bar
            for s in range(steps):
                tt=base + s*step
                i=int(tt*SR)
                if s in (0,8) or (s==12 and rng.random()<0.35*density):
                    add_mono(st, i, kick(), pan=0.0)
                if s in (4,12):
                    add_mono(st, i, snare(seed=seed+b*17+s), pan=0.0)
                if s%2==0 and rng.random()<0.95*density:
                    add_mono(st, i, hat(seed=seed+b*31+s), pan=0.08 if (s%4==0) else -0.08)
                if rng.random()<0.20*density and (s%4 in (1,3)):
                    add_mono(st, i, wood_tick(amp=0.09, seed=seed+999+b*13+s), pan=-0.03)

    def add_bass_plucks(t0_s, bars, variant=0, seed=0):
        rng=np.random.default_rng(seed)
        steps=8; step=bar/steps
        for b in range(bars):
            bar_i=int((t0_s+b*bar)/bar)
            deg=chord_root(bar_i)
            tones=[0,2,4,6]
            for s in range(steps):
                tt=t0_s + b*bar + s*step
                i=int(tt*SR)
                if s in (0,4) or (variant==1 and s in (2,6) and rng.random()<0.55):
                    off=tones[(s//2+variant)%len(tones)]
                    m=degree_to_midi(root_midi, deg+off, oct_shift=-1)
                    add_mono(st, i, bass_pluck(midi_to_freq(m)), pan=-0.02)
                if s in (1,3,5,7) and rng.random()<0.65:
                    off=tones[(s+variant)%len(tones)]
                    m=degree_to_midi(root_midi, deg+off, oct_shift=1)
                    add_mono(st, i, pluck(midi_to_freq(m), seed=seed+b*19+s), pan=0.20 if (s%4==1) else -0.20)

    def add_C(t0_s, bars, seed=0):
        rng=np.random.default_rng(seed)
        steps=12; step=bar/steps
        for b in range(bars):
            bar_i=int((t0_s+b*bar)/bar)
            deg=chord_root(bar_i)
            arp=[0,2,4,2,6,4]
            for s in range(steps):
                tt=t0_s + b*bar + s*step
                i=int(tt*SR)
                if s%3==0:
                    add_mono(st, i, wood_tick(amp=0.14, f=1800, seed=seed+b*7+s), pan=0.0)
                if rng.random()<0.75:
                    off=arp[s%len(arp)]
                    m=degree_to_midi(root_midi, deg+off, oct_shift=1)
                    add_mono(st, i, pluck(midi_to_freq(m), dur=0.26, amp=0.11, seed=seed+100+b*23+s),
                             pan=0.14 if (s%2==0) else -0.14)
                if s in (0,6):
                    m=degree_to_midi(root_midi, deg, oct_shift=-1)
                    add_mono(st, i, bass_pluck(midi_to_freq(m), dur=0.26, amp=0.17), pan=-0.02)

    # Sample opener (first 12s), rhythm gated
    if sample_overlay is not None and os.path.exists(sample_overlay):
        ov_raw, ov_sr = read_wav_any(sample_overlay)
        ov = resample_linear(ov_raw, ov_sr, SR)
        Ls=min(len(ov), int(12.0*SR))
        if Ls>10:
            t=np.arange(Ls, dtype=np.float32)/SR
            P=beat/2
            frac=(t/P)%1.0
            w=0.35
            x=np.clip(frac/w,0,1)
            pulse=(0.5-0.5*np.cos(np.pi*x))*(frac<w)
            pulse=(pulse**1.2).astype(np.float32)
            fade=np.clip(1.0 - t/12.0, 0, 1).astype(np.float32)
            env=(pulse*fade).astype(np.float32)
            ov_m=0.5*(ov[:Ls,0]+ov[:Ls,1])
            ov_st=np.zeros((Ls,2), dtype=np.float32)
            ov_st[:,0]=ov_m
            ov_st[:,1]=np.roll(ov_m, int(0.004*SR))*0.98
            ov_st[:int(0.004*SR),1]=ov_st[:int(0.004*SR),0]
            st[:Ls,:] += 0.55*(env[:,None]*ov_st)

    t_cursor=0.0
    for idx,(name,bars) in enumerate(sections):
        if name=="A":
            add_tictac(t_cursor, bars, seed=50+idx, amp=0.22)
            add_drums(t_cursor, bars, seed=100+idx, density=1.0)
            add_bass_plucks(t_cursor, bars, variant=0, seed=200+idx)
        elif name=="B":
            add_tictac(t_cursor, bars, seed=150+idx, amp=0.22)
            add_drums(t_cursor, bars, seed=300+idx, density=1.05)
            add_bass_plucks(t_cursor, bars, variant=1, seed=400+idx)
        else:
            add_tictac(t_cursor, bars, seed=250+idx, amp=0.18)
            add_drums(t_cursor, bars, seed=500+idx, density=0.9)
            add_C(t_cursor, bars, seed=600+idx)
        t_cursor += bars*bar

    fade_len=int(10.0*SR)
    if fade_len < N:
        f=np.cos(np.linspace(0,np.pi/2,fade_len, dtype=np.float32))[:,None]
        st[-fade_len:,:] *= f

    return softclip_normalize(st, 0.92)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out", default="renders/04_Lelu.wav")
    ap.add_argument("--overlay", default=None)
    args=ap.parse_args()
    st=generate_lelu(args.overlay)
    write_wav(args.out, st)
    print("Wrote:", args.out)

if __name__ == "__main__":
    main()
