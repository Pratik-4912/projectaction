"""
╔══════════════════════════════════════════════════════════════╗
║   SIGN LANGUAGE TRANSLATOR — DEMO MODE (No Webcam)         ║
║   Simulates real-time hand landmark data                    ║
║   Run: streamlit run src/demo.py                            ║
╚══════════════════════════════════════════════════════════════╝
"""

import streamlit as st
import numpy as np
import time, random
from collections import deque, Counter
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch
import io

st.set_page_config(page_title="Sign Language Demo", page_icon="🤟", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Share+Tech+Mono&display=swap');
:root { --neon:#00ffe7; --neon2:#ff006e; --neon3:#ffe600; --bg:#04080f; --card:#0a1628; }
html, body, [class*="css"] { background: var(--bg) !important; color: #c9d8e8 !important; font-family: 'Share Tech Mono', monospace !important; }
.big-title { font-family:'Orbitron',monospace; font-size:2.4rem; font-weight:900; color:#00ffe7;
  text-shadow:0 0 30px rgba(0,255,231,0.6); text-align:center; letter-spacing:4px; margin-bottom:4px; }
.sub { text-align:center; font-size:11px; color:rgba(0,255,231,0.35); letter-spacing:3px; text-transform:uppercase; margin-bottom:30px; }
.pred-big { font-family:'Orbitron',monospace; font-size:6rem; font-weight:900; color:#00ffe7;
  text-shadow:0 0 60px rgba(0,255,231,0.9); text-align:center; line-height:1; }
.conf-bar-wrap { background:#060d1a; border-radius:20px; height:14px; margin:10px 0; overflow:hidden; }
.card { background:#0a1628; border:1px solid #0d2137; border-radius:12px; padding:20px; margin-bottom:14px; }
.sentence { font-family:'Orbitron',monospace; font-size:1.5rem; color:#ffe600;
  text-shadow:0 0 10px rgba(255,230,0,0.5); letter-spacing:5px; word-break:break-all;
  background:#060d1a; border:1px solid rgba(255,230,0,0.2); border-radius:8px;
  padding:16px 20px; min-height:56px; margin-bottom:12px; }
.badge { display:inline-block; background:rgba(0,255,231,0.1); border:1px solid rgba(0,255,231,0.3);
  color:#00ffe7; font-size:10px; letter-spacing:2px; padding:4px 12px; border-radius:4px; margin:3px; }
.hist-row { display:flex; justify-content:space-between; padding:8px 14px;
  border-bottom:1px solid #0d2137; font-size:12px; }
.stButton>button { background:transparent!important; border:1px solid #00ffe7!important;
  color:#00ffe7!important; font-family:'Orbitron',monospace!important; font-size:11px!important;
  letter-spacing:2px!important; border-radius:4px!important; }
[data-testid="stSidebar"] { background:#060d1a!important; border-right:1px solid #0d2137!important; }
</style>""", unsafe_allow_html=True)

# ── Session State ─────────────────────────────────────────────
for k,v in [('sentence',[]),('history',[]),('total',0),
            ('running',False),('start',time.time()),
            ('auto_mode',True),('current_letter','A'),
            ('next_change',time.time()+2)]:
    if k not in st.session_state: st.session_state[k] = v

# ── ASL Descriptions ──────────────────────────────────────────
ASL = {
    'A':'Fist, thumb rests on side', 'B':'All 4 fingers up, thumb folded',
    'C':'Curved hand like letter C', 'D':'Index up, others touch thumb',
    'E':'All fingers bent, thumb tucked', 'F':'Index+thumb touch, others out',
    'G':'Index+thumb point sideways', 'H':'Index+middle point sideways',
    'I':'Pinky up only', 'J':'Pinky up, trace J', 'K':'Index+middle+thumb',
    'L':'L shape — index up, thumb out', 'M':'3 fingers over thumb',
    'N':'2 fingers over thumb', 'O':'All fingers form O with thumb',
    'P':'Like K pointing down', 'Q':'Like G pointing down',
    'R':'Index+middle crossed', 'S':'Fist, thumb over fingers',
    'T':'Thumb between index+middle', 'U':'Index+middle up together',
    'V':'Index+middle up, spread ✌', 'W':'3 fingers up, spread',
    'X':'Index finger hooked', 'Y':'Thumb+pinky out 🤙',
    'Z':'Index traces Z in air'
}

# ── Draw Simulated Hand ───────────────────────────────────────
def draw_hand(letter):
    fig, ax = plt.subplots(1, 1, figsize=(4, 4.5))
    fig.patch.set_facecolor('#04080f')
    ax.set_facecolor('#060d1a')
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.3, 1.8)
    ax.axis('off')

    # Hand color
    skin   = '#1a3a5c'
    neon   = '#00ffe7'
    neon2  = '#ff006e'

    # Landmark positions (wrist at bottom)
    PALM_W, PALM_H = 0.4, 0.35
    cx, cy = 0.5, 0.5

    # Define finger extension per letter
    ext = {
        'A': [0,0,0,0,0], 'B': [0,1,1,1,1], 'C': [0.3,0.4,0.4,0.4,0.4],
        'D': [0.2,1,0,0,0], 'E': [0,0.1,0.1,0.1,0.1], 'F': [0.2,0,1,1,1],
        'I': [0,0,0,0,1], 'L': [0.9,1,0,0,0], 'V': [0.2,1,1,0,0],
        'W': [0.2,1,1,1,0], 'Y': [0.9,0,0,0,1],
    }
    e = ext.get(letter, [random.uniform(0,0.5) for _ in range(5)])
    thumb_e, idx_e, mid_e, ring_e, pinky_e = e[0], e[1], e[2], e[3], e[4]

    # Palm
    palm = patches.FancyBboxPatch((cx-PALM_W/2, cy-0.1), PALM_W, PALM_H,
                                   boxstyle="round,pad=0.05", facecolor=skin,
                                   edgecolor=neon, linewidth=1.5, alpha=0.9)
    ax.add_patch(palm)

    # Fingers
    finger_x = [cx-0.17, cx-0.05, cx+0.07, cx+0.19]
    finger_names = ['Index','Middle','Ring','Pinky']
    finger_ext   = [idx_e, mid_e, ring_e, pinky_e]

    for i, (fx, fe, fn) in enumerate(zip(finger_x, finger_ext, finger_names)):
        base_y = cy + PALM_H - 0.06
        tip_y  = base_y + 0.45 * fe + 0.15
        mid_y  = (base_y + tip_y) / 2

        # Finger segments
        ax.plot([fx, fx], [base_y, tip_y], color=neon, linewidth=8, alpha=0.15, solid_capstyle='round')
        ax.plot([fx, fx], [base_y, tip_y], color=skin, linewidth=7, solid_capstyle='round')
        ax.plot([fx, fx], [base_y, tip_y], color=neon, linewidth=1.5, alpha=0.6, solid_capstyle='round')

        # Knuckle dots
        ax.scatter([fx], [mid_y], s=30, color=neon, alpha=0.5, zorder=5)
        ax.scatter([fx], [tip_y], s=50, color=neon, alpha=0.9, zorder=5)
        ax.scatter([fx], [tip_y], s=20, color='white', alpha=0.6, zorder=6)

    # Thumb
    tx = cx - PALM_W/2 - 0.05 + thumb_e * 0.15
    ty = cy + 0.15
    ax.plot([cx - PALM_W/2 + 0.05, tx], [ty, ty + 0.2],
            color=skin, linewidth=8, solid_capstyle='round')
    ax.plot([cx - PALM_W/2 + 0.05, tx], [ty, ty + 0.2],
            color=neon, linewidth=1.5, alpha=0.6, solid_capstyle='round')
    ax.scatter([tx], [ty+0.2], s=50, color=neon, alpha=0.9, zorder=5)

    # Wrist
    ax.plot([cx-0.15, cx+0.15], [cy-0.1, cy-0.1], color=neon, linewidth=1, alpha=0.4)

    # Letter overlay
    ax.text(0.5, 1.7, letter, transform=ax.transAxes,
            ha='center', va='top', fontsize=42, fontweight='bold',
            color=neon, alpha=0.15,
            fontfamily='monospace')

    # Grid dots background
    for gx in np.linspace(0, 1.5, 8):
        for gy in np.linspace(0, 1.8, 10):
            ax.scatter([gx],[gy], s=2, color=neon, alpha=0.05)

    ax.set_title(f'ASL — {letter}', color=neon, fontsize=11,
                 fontfamily='monospace', pad=8, alpha=0.7)

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=120, bbox_inches='tight',
                facecolor='#04080f', edgecolor='none')
    plt.close()
    buf.seek(0)
    return buf

# ── Confidence Chart ──────────────────────────────────────────
def conf_chart(letter, confidence):
    fig, ax = plt.subplots(figsize=(4, 1.2))
    fig.patch.set_facecolor('#060d1a')
    ax.set_facecolor('#060d1a')
    color = '#00ffe7' if confidence > 0.85 else '#ffe600' if confidence > 0.70 else '#ff006e'
    ax.barh([letter], [confidence], color=color, alpha=0.8, height=0.6)
    ax.barh([letter], [1], color='#0d2137', alpha=0.5, height=0.6)
    ax.set_xlim(0,1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(['0%','25%','50%','75%','100%'], color='#456', fontsize=8)
    ax.tick_params(colors='#456', labelsize=8)
    ax.spines[:].set_color('#0d2137')
    ax.text(confidence+0.02, 0, f'{confidence:.0%}', va='center', color=color, fontsize=10, fontweight='bold')
    fig.tight_layout(pad=0.3)
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, facecolor='#060d1a')
    plt.close(); buf.seek(0)
    return buf

# ═══════════════════════════════════════════════════════════════
#  LAYOUT
# ═══════════════════════════════════════════════════════════════
st.markdown('<div class="big-title">🤟 SIGN LANGUAGE TRANSLATOR</div>', unsafe_allow_html=True)
st.markdown('<div class="sub">Real-Time ASL · MediaPipe Demo · No Webcam Mode</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Controls")
    auto_mode = st.toggle("Auto-cycle letters", value=True)
    if auto_mode:
        speed = st.slider("Letter speed (sec)", 0.5, 4.0, 1.5, 0.5)
    confidence_min = st.slider("Min Confidence", 0.50, 0.95, 0.70, 0.05)

    st.markdown("---")
    st.markdown("### 🔤 Manual Input")
    manual_letter = st.selectbox("Pick Letter", list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'))
    if st.button("ADD LETTER", use_container_width=True):
        st.session_state.sentence.append(manual_letter)
        st.session_state.total += 1
        st.session_state.history.append({
            'letter': manual_letter, 'conf': 0.95,
            'time': time.strftime('%H:%M:%S')
        })

    st.markdown("---")
    st.markdown("### 📖 ASL Guide")
    gl = st.selectbox("Letter Guide", list(ASL.keys()))
    st.markdown(f"<div class='card'><b style='color:#00ffe7;font-size:1.5rem'>{gl}</b><br><span style='font-size:12px;color:#456'>{ASL[gl]}</span></div>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""<div style='font-size:11px;color:rgba(200,220,240,0.3);line-height:2'>
    ✅ No webcam needed<br>✅ 100% Free & Local<br>✅ MediaPipe ready<br>
    ✅ Train your own model<br>✅ Deploy on Streamlit Cloud</div>""", unsafe_allow_html=True)

# Main columns
col1, col2 = st.columns([2, 3], gap="large")

with col1:
    st.markdown("### 👁️ Hand Visualization")
    hand_placeholder = st.empty()
    conf_placeholder = st.empty()
    st.markdown("### 📊 Detection Stats")
    stats_placeholder = st.empty()

with col2:
    st.markdown("### 🔤 Current Prediction")
    pred_placeholder = st.empty()
    st.markdown("### 📝 Sentence Builder")
    sent_placeholder = st.empty()

    bc1, bc2, bc3, bc4 = st.columns(4)
    with bc1:
        if st.button("▶ START", use_container_width=True):
            st.session_state.running = True
    with bc2:
        if st.button("⏹ STOP", use_container_width=True):
            st.session_state.running = False
    with bc3:
        if st.button("⌫ DEL", use_container_width=True):
            if st.session_state.sentence: st.session_state.sentence.pop()
    with bc4:
        if st.button("🗑 CLR", use_container_width=True):
            st.session_state.sentence = []
            st.session_state.history  = []
            st.session_state.total    = 0

    st.markdown("### 🕐 History")
    hist_placeholder = st.empty()

# ── Demo Loop ─────────────────────────────────────────────────
LETTERS = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
letter_idx = 0

def render_all(letter, confidence):
    # Hand image
    hand_img = draw_hand(letter)
    hand_placeholder.image(hand_img, width=400)

    # Confidence
    conf_img = conf_chart(letter, confidence)
    conf_placeholder.image(conf_img, width=400)

    # Prediction box
    col = '#00ffe7' if confidence>0.85 else '#ffe600' if confidence>0.70 else '#ff006e'
    pred_placeholder.markdown(f"""
    <div style="background:#0a1628;border:2px solid {col};border-radius:12px;
         padding:24px;text-align:center;box-shadow:0 0 30px {col}25">
      <div style="font-family:'Orbitron',monospace;font-size:5.5rem;font-weight:900;
           color:{col};text-shadow:0 0 50px {col};line-height:1">{letter}</div>
      <div style="font-size:11px;color:{col}80;letter-spacing:3px;margin-top:8px">
        {confidence*100:.1f}% CONFIDENCE</div>
      <div style="font-size:11px;color:rgba(200,220,240,0.4);margin-top:6px">
        {ASL.get(letter,'Show hand gesture')}</div>
    </div>""", unsafe_allow_html=True)

    # Sentence
    txt = ''.join(st.session_state.sentence)
    disp = txt[-25:] if len(txt)>25 else txt
    sent_placeholder.markdown(f'<div class="sentence">{disp or "_"}</div>', unsafe_allow_html=True)

    # Stats
    elapsed = int(time.time() - st.session_state.start)
    m, s = divmod(elapsed, 60)
    stats_placeholder.markdown(f"""
    <div class="card" style="border-left:3px solid #00ffe7">
      <div style="font-family:'Orbitron',monospace;font-size:1.8rem;color:#00ffe7;text-shadow:0 0 10px rgba(0,255,231,0.5)">{st.session_state.total}</div>
      <div style="font-size:10px;letter-spacing:2px;color:#456;text-transform:uppercase">Signs Detected</div>
    </div>
    <div class="card" style="border-left:3px solid #ff006e">
      <div style="font-family:'Orbitron',monospace;font-size:1.8rem;color:#ff006e">{len(''.join(st.session_state.sentence).replace(' ',''))}</div>
      <div style="font-size:10px;letter-spacing:2px;color:#456;text-transform:uppercase">Letters Built</div>
    </div>
    <div class="card" style="border-left:3px solid #ffe600">
      <div style="font-family:'Orbitron',monospace;font-size:1.8rem;color:#ffe600">{m:02d}:{s:02d}</div>
      <div style="font-size:10px;letter-spacing:2px;color:#456;text-transform:uppercase">Session Time</div>
    </div>""", unsafe_allow_html=True)

    # History
    if st.session_state.history:
        rows = ''.join([f"""<div class="hist-row">
          <span style="font-family:'Orbitron',monospace;color:#00ffe7">{h['letter']}</span>
          <span style="color:rgba(0,255,231,0.4)">{h['conf']:.0%}</span>
          <span style="color:#456;font-size:10px">{h['time']}</span>
        </div>""" for h in reversed(st.session_state.history[-6:])])
        hist_placeholder.markdown(f'<div style="background:#060d1a;border:1px solid #0d2137;border-radius:8px;overflow:hidden">{rows}</div>', unsafe_allow_html=True)

# Initial render
render_all('A', 0.91)

# Auto-cycle loop
if st.session_state.running:
    speed_val = speed if auto_mode else 1.5
    for letter in LETTERS * 3:
        if not st.session_state.running: break
        confidence = random.uniform(0.75, 0.97)
        if confidence >= confidence_min:
            st.session_state.sentence.append(letter)
            st.session_state.total += 1
            st.session_state.history.append({
                'letter': letter, 'conf': confidence,
                'time': time.strftime('%H:%M:%S')
            })
        render_all(letter, confidence)
        time.sleep(speed_val)
