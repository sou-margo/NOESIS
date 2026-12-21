from __future__ import annotations
import json, sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(Path(__file__).resolve().parent))
import engine

st.set_page_config(page_title="NOESIS · Research discovery",page_icon="✳",layout="wide",initial_sidebar_state="expanded")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--ink:#eff8f7;--muted:#a7b8b8;--accent:#79d0c4;--line:rgba(136,205,195,.15);--panel:rgba(19,27,30,.8);--primary-color:#cf658f}
.stApp{background:radial-gradient(ellipse at 73% 7%,rgba(33,91,85,.22),transparent 34%),radial-gradient(ellipse at 4% 48%,rgba(37,88,104,.15),transparent 34%),#090e11;color:#eaf2f1;font-family:'DM Sans',sans-serif}.block-container{max-width:1420px;padding-top:1.55rem;padding-bottom:4rem}
header[data-testid=stHeader]{background:rgba(9,14,17,.96)}[data-testid=stToolbar]{background:transparent}
h1,h2,h3{font-family:Manrope,sans-serif!important;color:var(--ink)!important;letter-spacing:-.5px}p,li{color:#b6b8c8}
[data-testid=stSidebar]{background:linear-gradient(180deg,#101a1d 0%,#0b1215 100%);border-right:1px solid rgba(136,205,195,.14)}[data-testid=stSidebar] [data-testid=stVerticalBlock]{gap:.7rem}[data-testid=stSidebar] hr{border-color:var(--line)}
[data-testid=stSidebar] [data-baseweb=radio]{border-radius:10px;padding:8px 10px;transition:background .2s ease,color .2s ease}[data-testid=stSidebar] [data-baseweb=radio]:hover{background:rgba(105,194,181,.10)}[data-testid=stSidebar] [data-baseweb=radio]:has(input:checked){background:linear-gradient(90deg,rgba(82,171,159,.18),rgba(82,171,159,.04));color:#d9f1ed}[data-testid=stSidebar] [data-baseweb=radio]:has(input:checked)>div:first-child{background-color:#101a1d!important;border-color:#79d0c4!important}[data-testid=stSidebar] [data-baseweb=radio]:has(input:checked)>div:first-child>div:first-child{background-color:#79d0c4!important}
[data-testid=stMetric]{background:linear-gradient(145deg,rgba(22,34,37,.95),rgba(14,23,26,.95));border:1px solid var(--line);padding:18px 20px;border-radius:15px;box-shadow:0 12px 34px rgba(0,0,0,.13)}[data-testid=stMetricLabel]{color:#a7b8b8}[data-testid=stMetricValue]{font-family:Manrope,sans-serif;color:var(--ink)}
[data-testid=stVerticalBlockBorderWrapper]{background:linear-gradient(145deg,rgba(20,32,35,.9),rgba(13,22,25,.92));border:1px solid var(--line);border-radius:17px;box-shadow:0 15px 40px rgba(0,0,0,.12)}
.stButton button{min-height:42px;border-radius:11px;border:1px solid rgba(121,208,196,.3);background:linear-gradient(135deg,#388f85,#286b68);color:#f5fffd;font-weight:650;box-shadow:0 7px 22px rgba(48,135,124,.19);transition:transform .18s ease,box-shadow .18s ease,filter .18s ease}.stButton button:hover{background:linear-gradient(135deg,#4ca99d,#347d78);color:white;transform:translateY(-1px);box-shadow:0 10px 28px rgba(74,171,157,.27)}.stButton button:focus,.stButton button:focus-visible{border-color:#79d0c4!important;outline:2px solid #79d0c4!important;outline-offset:2px;box-shadow:0 0 0 2px rgba(121,208,196,.3),0 7px 22px rgba(48,135,124,.19)!important}.stButton button:active{transform:translateY(0)}
.stFormSubmitButton button,[data-testid=stFormSubmitButton] button,button[kind=primary]{background:linear-gradient(135deg,#388f85,#286b68)!important;background-color:#347d78!important;border:1px solid rgba(121,208,196,.45)!important;color:#f5fffd!important;box-shadow:0 7px 22px rgba(48,135,124,.19)!important}.stFormSubmitButton button:hover,[data-testid=stFormSubmitButton] button:hover,button[kind=primary]:hover{background:linear-gradient(135deg,#4ca99d,#347d78)!important;color:white!important}
[data-baseweb=input]>div,[data-baseweb=select]>div,[data-testid=stFileUploader] section{background:#111a1d;border-color:rgba(136,205,195,.18);border-radius:11px}[data-baseweb=input]>div:focus-within,[data-baseweb=select]>div:focus-within,[data-testid=stTextInputRootElement]:focus-within,[data-testid=stTextAreaRootElement]:focus-within,[data-testid=stNumberInputRootElement]:focus-within{border-color:#79d0c4!important;box-shadow:0 0 0 1px #79d0c4!important;outline:2px solid #79d0c4!important;outline-offset:1px}[data-testid=stTextInputRootElement] input:focus,[data-testid=stTextAreaRootElement] textarea:focus,[data-testid=stNumberInputRootElement] input:focus{outline:none!important;box-shadow:none!important}[data-testid=stSelectbox] [data-baseweb=select] > div,div[data-baseweb=select] > div{background-color:#172225!important;border-color:rgba(136,205,195,.2)!important;color:#eaf5f2!important}div[data-baseweb=select] span{color:#eaf5f2!important}input[type=radio]{accent-color:#79d0c4!important}
[data-testid=stTabs] [role=tab]{color:#a7b8b8}[data-testid=stTabs] [role=tab][aria-selected=true]{color:#d5f1ec}[data-testid=stDataFrame]{border:1px solid var(--line);border-radius:13px;overflow:hidden}
.eyebrow{color:#8bd8cc;font-size:10px;font-weight:700;letter-spacing:2.6px}.brand{font:800 23px Manrope,sans-serif;letter-spacing:2.3px;color:#a5e5dc}.tag{color:#89d6cb;font-size:11px;letter-spacing:1px;text-transform:uppercase}
.landing{position:relative;overflow:hidden;min-height:440px;margin:12px 0 25px;padding:36px clamp(24px,5vw,66px) 32px;border:1px solid rgba(136,205,195,.17);border-radius:25px;background:radial-gradient(ellipse at 85% 25%,rgba(47,129,118,.18),transparent 34%),radial-gradient(ellipse at 16% 100%,rgba(44,106,119,.13),transparent 34%),linear-gradient(135deg,rgba(19,30,33,.98),rgba(11,18,21,.98));box-shadow:0 28px 80px rgba(0,0,0,.24)}.landing:after{content:"";position:absolute;right:-100px;top:-160px;width:430px;height:430px;border:1px solid rgba(137,216,204,.10);border-radius:50%;box-shadow:0 0 0 42px rgba(137,216,204,.025),0 0 0 84px rgba(137,216,204,.018);pointer-events:none}.landing-top{display:flex;align-items:center;gap:11px;color:#a5b5b4;font-size:10px;font-weight:700;letter-spacing:2px}.landing-star{color:#91ddd2;font-size:19px;animation:star-turn 18s linear infinite}.landing-pill{margin-left:auto;padding:7px 11px;border:1px solid rgba(136,205,195,.17);border-radius:99px;color:#b0c0be;font-size:9px;letter-spacing:1.4px}.wordmark{position:relative;z-index:1;margin:38px 0 5px;font:800 clamp(62px,10vw,118px)/.92 Manrope,sans-serif;letter-spacing:-8px;color:#f1f8f7}.wordmark span{color:#80d7ca;text-shadow:0 0 32px rgba(99,205,190,.4)}.landing-subtitle{position:relative;z-index:1;color:#c5d4d2;font:500 clamp(17px,2.1vw,24px)/1.4 Manrope,sans-serif;letter-spacing:-.4px}.landing-divider{width:min(100%,640px);height:1px;margin:25px 0;background:linear-gradient(90deg,rgba(119,206,194,.5),rgba(119,206,194,.03))}.landing-question{position:relative;z-index:1;max-width:810px;color:#e2edeb;font:500 clamp(20px,2.5vw,29px)/1.5 Manrope,sans-serif;letter-spacing:-.7px}.landing-question em{font-style:normal;color:#8edbd0}.idea-stream{position:relative;z-index:1;display:flex;flex-wrap:wrap;gap:9px;margin-top:25px}.idea-stream span{display:inline-block;padding:8px 12px;border:1px solid rgba(136,205,195,.16);border-radius:99px;background:rgba(15,25,28,.76);color:#b3c2c0;font-size:11px;letter-spacing:.25px;animation:word-rise .7s both;animation-delay:var(--delay)}.idea-stream span:nth-child(3n+1){color:#92ded2}.idea-stream span:nth-child(3n+2){color:#92bdc3}.idea-stream span:nth-child(3n){color:#d1e0de}@keyframes word-rise{from{opacity:0;transform:translateY(10px);filter:blur(3px)}to{opacity:1;transform:translateY(0);filter:blur(0)}}@keyframes star-turn{to{transform:rotate(360deg)}}
.noesis-intro{position:fixed;inset:0;z-index:100000;display:grid;place-items:center;overflow:hidden;background:radial-gradient(ellipse at 50% 42%,rgba(42,104,98,.2),transparent 35%),#090e11;animation:intro-exit .8s cubic-bezier(.4,0,.2,1) 6.2s forwards}.intro-scene{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:26px;text-align:center}.intro-first{animation:first-scene 2.25s ease both}.intro-second{opacity:0;animation:second-scene 4.05s ease 2.15s both}.intro-name{margin:0;color:#f1f8f7;font:800 clamp(56px,12vw,132px)/.98 Manrope,sans-serif;letter-spacing:-.075em}.intro-name .period{color:#80d7ca}.intro-subtitle{margin-top:17px;color:#c5d4d2;font:500 clamp(15px,2vw,22px)/1.5 Manrope,sans-serif;letter-spacing:-.02em}.intro-question{max-width:760px;margin:23px auto 0;color:#aebfbd;font:400 italic clamp(15px,1.8vw,20px)/1.6 'DM Sans',sans-serif;letter-spacing:0;animation:intro-question 1s ease 4.25s both}.intro-written{width:min(82vw,760px);height:auto;overflow:visible}.intro-written text{font-family:Manrope,sans-serif;font-size:124px;font-weight:800;letter-spacing:-8px;fill:transparent;stroke:#92ded2;stroke-width:1.4;stroke-linejoin:round;stroke-dasharray:1200;stroke-dashoffset:1200;animation:ink-trace 1.55s cubic-bezier(.5,.02,.28,1) 2.32s forwards,ink-fill .42s ease 3.72s forwards}.intro-written .svg-period{fill:transparent;stroke:#80d7ca}
.intro-second .intro-subtitle{opacity:0;animation:intro-subtitle .75s ease 3.95s both}
@keyframes first-scene{0%{opacity:0;transform:translateY(9px)}12%,68%{opacity:1;transform:translateY(0)}100%{opacity:0;transform:translateY(-7px)}}@keyframes second-scene{0%{opacity:0;transform:translateY(7px)}10%,88%{opacity:1;transform:translateY(0)}100%{opacity:0;transform:translateY(-5px)}}@keyframes intro-subtitle{from{opacity:0;transform:translateY(5px)}to{opacity:1;transform:translateY(0)}}@keyframes intro-question{from{opacity:0;transform:translateY(5px)}to{opacity:1;transform:translateY(0)}}@keyframes ink-trace{to{stroke-dashoffset:0}}@keyframes ink-fill{to{fill:#f1f8f7;stroke-width:.6}}@keyframes intro-exit{to{opacity:0;visibility:hidden;pointer-events:none}}
@media(max-width:600px){.intro-subtitle{max-width:300px}.intro-name{letter-spacing:-.065em}.intro-question{max-width:340px}.intro-written text{font-size:118px}}@media(prefers-reduced-motion:reduce){.noesis-intro{animation:intro-exit .6s ease 2.2s forwards!important}.intro-first{animation:none!important;opacity:1!important}.intro-second{display:none!important}.intro-written text{animation:none!important;stroke-dashoffset:0;fill:#f1f8f7}.intro-second .intro-subtitle,.intro-question{animation:none!important;opacity:1}}
@media(max-width:700px){.landing{min-height:0;padding:25px 21px}.wordmark{letter-spacing:-5px;margin-top:34px}.landing-pill{font-size:8px}.idea-stream{gap:7px}}@media(prefers-reduced-motion:reduce){*,*:before,*:after{animation-duration:.01ms!important;animation-iteration-count:1!important;scroll-behavior:auto!important}}

/* Rose accents layered onto NOESIS’s dark teal identity. */
:root{--noesis-pink:#cf658f;--noesis-pink-soft:#f0b8ce}
[data-testid=stSidebar] [data-baseweb=radio]:hover{background:rgba(207,101,143,.12)!important}
[data-testid=stSidebar] [data-baseweb=radio]:has(input:checked){background:linear-gradient(90deg,rgba(207,101,143,.19),rgba(207,101,143,.045))!important;color:#f5d7e3!important}
[data-testid=stSidebar] [data-baseweb=radio]:has(input:checked)>div:first-child{border-color:var(--noesis-pink)!important}
[data-testid=stSidebar] [data-baseweb=radio]:has(input:checked)>div:first-child>div:first-child{background-color:var(--noesis-pink)!important}
.stButton button,.stDownloadButton button,[data-testid=stLinkButton] a{background:linear-gradient(135deg,#cf658f,#a94c73)!important;background-color:#b6537d!important;border:1px solid rgba(240,184,206,.42)!important;color:#fff8fb!important;box-shadow:0 7px 22px rgba(173,72,116,.22)!important}
.stButton button:hover,.stDownloadButton button:hover,[data-testid=stLinkButton] a:hover{background:linear-gradient(135deg,#dd7da3,#bd5d86)!important;color:white!important;box-shadow:0 10px 28px rgba(207,101,143,.3)!important}
.stButton button:focus,.stButton button:focus-visible,.stFormSubmitButton button:focus,[data-testid=stFormSubmitButton] button:focus{border-color:#f0b8ce!important;outline:2px solid #cf658f!important;outline-offset:2px;box-shadow:0 0 0 3px rgba(207,101,143,.2)!important}
[data-testid=stMetric]{border-color:rgba(207,101,143,.2)!important}[data-testid=stMetricLabel]{color:#dda0b9!important}
[data-testid=stVerticalBlockBorderWrapper]{border-color:rgba(207,101,143,.15)}
[data-testid=stTextAreaRootElement] textarea{background:#121a1d!important;color:#eff8f7!important;border-color:rgba(207,101,143,.22)!important}
[data-testid=stTextAreaRootElement] textarea::placeholder{color:#89989a!important}
[data-testid=stTextAreaRootElement]:focus-within{border-color:#cf658f!important;box-shadow:0 0 0 1px #cf658f!important;outline:2px solid rgba(207,101,143,.65)!important}
[data-testid=stTabs] [role=tab][aria-selected=true]{color:#f0b8ce!important;border-bottom-color:#cf658f!important}[data-testid=stTabs] [data-baseweb=tab-highlight]{background-color:#cf658f!important;border-color:#cf658f!important}[data-testid=stTabs] [role=tab][aria-selected=true]::after{background-color:#cf658f!important;border-color:#cf658f!important}
.eyebrow{color:#e78eaf!important}.brand{color:#f0b8ce!important}.intro-name .period{color:#e78eaf!important}.intro-written .svg-period{stroke:#e78eaf!important}

/* NOESIS: understanding emerging, connections coming into view. */
:root{--noesis-emerald:#8fb997;--noesis-sage:#adc2aa;--noesis-glow:rgba(126,176,137,.14)}
.landing{background:radial-gradient(ellipse at 78% 18%,rgba(72,119,82,.18),transparent 34%),radial-gradient(ellipse at 85% 25%,rgba(47,129,118,.13),transparent 38%),radial-gradient(ellipse at 16% 100%,rgba(44,106,119,.12),transparent 34%),linear-gradient(135deg,rgba(19,30,33,.98),rgba(11,18,21,.98));border-color:rgba(143,185,151,.18);box-shadow:0 28px 80px rgba(0,0,0,.24),0 0 34px rgba(92,133,98,.055)}
.landing:after{border-color:rgba(163,196,158,.12);box-shadow:0 0 0 42px rgba(163,196,158,.026),0 0 0 84px rgba(163,196,158,.018)}
.landing-star,.wordmark span{color:var(--noesis-emerald)!important;text-shadow:0 0 20px var(--noesis-glow)!important}
.name-origin{position:relative;z-index:1;margin-top:9px;color:#9caea0;font:400 12px/1.55 'DM Sans',sans-serif;letter-spacing:.12px}.name-origin i{color:#c0d2bd;font-family:Manrope,serif}
.landing-divider{background:linear-gradient(90deg,rgba(143,185,151,.52),rgba(143,185,151,.06))!important}
.landing-question em{color:#b2c8ad!important}.idea-stream span:nth-child(3n+1){color:#b4c9ae!important;border-color:rgba(143,185,151,.23)}
.intro-written text{stroke:#9fbea0!important;filter:drop-shadow(0 0 7px rgba(143,185,151,.14))}.intro-written .svg-period{stroke:#e78eaf!important}
</style>""",unsafe_allow_html=True)

if not st.session_state.get('_noesis_intro_seen', False):
    st.session_state['_noesis_intro_seen'] = True
    st.markdown('''<div class="noesis-intro" aria-hidden="true">
      <section class="intro-scene intro-first">
        <h1 class="intro-name">NOESIS<span class="period">.</span></h1>
        <div class="intro-subtitle">An Exploratory Knowledge Discovery Engine</div>
        <p class="intro-question">How can we retrieve information that is relevant enough to be useful, but different enough to reveal something new?</p>
      </section>
      <section class="intro-scene intro-second">
        <svg class="intro-written" viewBox="0 0 900 180" role="presentation" aria-label="NOESIS.">
          <text x="50%" y="137" text-anchor="middle">NOESIS<tspan class="svg-period">.</tspan></text>
        </svg>
        <div class="intro-subtitle">An Exploratory Knowledge Discovery Engine</div>
        <p class="intro-question">How can we retrieve information that is relevant enough to be useful, but different enough to reveal something new?</p>
      </section>
    </div>''',unsafe_allow_html=True)

if 'wid' not in st.session_state: st.session_state.wid=None

with st.sidebar:
    st.markdown('<div class="brand">✳ NOESIS</div>',unsafe_allow_html=True)
    st.caption('Exploratory knowledge discovery')
    pages=['Overview','Research workspace','Discoveries','Knowledge graph','Article library','Research corpus','About']
    nav_target=st.session_state.pop('nav_target',None)
    page=st.radio('Navigate',pages,index=pages.index(nav_target) if nav_target in pages else 0,label_visibility='collapsed')
    st.divider(); st.markdown('**Workspaces**')
    ws=engine.workspaces()
    if ws:
        names={f"{w['name']} · {w['paper_count']}":w['id'] for w in ws}
        labels=list(names); current=next((i for i,x in enumerate(labels) if names[x]==st.session_state.wid),0)
        selected=st.selectbox('Active workspace',labels,index=current,label_visibility='collapsed')
        st.session_state.wid=names[selected]
    else: st.caption('Create a workspace to begin.')

wid=st.session_state.wid
papers=engine.papers(wid) if wid else []
ready=[p for p in papers if p['status']=='ready']

if page=='Overview':
    st.markdown('''<section class="landing">
      <div class="landing-top"><span class="landing-star">✳</span><span>RESEARCH, RECONNECTED</span><span class="landing-pill">LOCAL · EVIDENCE FIRST</span></div>
      <div class="wordmark">NOESIS<span>.</span></div>
      <div class="landing-subtitle">An Exploratory Knowledge Discovery Engine</div>
      <div class="name-origin">Named for Greek <i>noēsis</i> (νόησις): when meaning comes into focus and connections begin to emerge.</div>
      <div class="landing-divider"></div>
      <div class="landing-question">How can we retrieve information that is <em>relevant enough to be useful</em>, but <em>different enough to reveal something new?</em></div>
      <div class="idea-stream"><span style="--delay:80ms">methods</span><span style="--delay:180ms">evidence</span><span style="--delay:280ms">ideas</span><span style="--delay:380ms">patterns</span><span style="--delay:480ms">disciplines</span><span style="--delay:580ms">new questions</span></div>
    </section>''',unsafe_allow_html=True)
    c1,c2,c3=st.columns(3); c1.metric('Workspaces',len(ws)); c2.metric('Your papers',len(ready)); c3.metric('Candidate connections',len(engine.discoveries(wid)) if wid else 0)
    st.write('')
    with st.container(border=True):
        st.markdown('#### Start with your own research')
        st.write('Create a workspace, add one or more PDFs, then run discovery to compare concepts, methods and findings with source passages in view.')
        if st.button('Open research workspace →',type='primary'): st.session_state['go_workspace']=True; st.rerun()
    if ws:
        st.subheader('Recent workspaces')
        cols=st.columns(min(3,len(ws)))
        for i,w in enumerate(ws[:3]):
            with cols[i]:
                with st.container(border=True): st.markdown(f"**{w['name']}**"); st.caption(f"{w['paper_count']} papers"); st.caption(f"Created {w['created_at']}")

elif page=='Research workspace':
    st.markdown('<div class="eyebrow">YOUR RESEARCH, CONNECTED</div>',unsafe_allow_html=True); st.title('Research workspace')
    with st.container(border=True):
        st.markdown('#### Create a workspace'); c1,c2=st.columns([4,1]); name=c1.text_input('Workspace name',placeholder='e.g. Climate adaptation methods')
        if c2.button('Create',use_container_width=True):
            st.session_state.wid=engine.create_workspace(name or 'Untitled research'); st.success('Workspace created.'); st.rerun()
    if not wid: st.info('Select or create a workspace to upload research.'); st.stop()
    st.subheader(next((w['name'] for w in ws if w['id']==wid),'Workspace'))
    files=st.file_uploader('Add research PDFs',type=['pdf'],accept_multiple_files=True,help='Multiple papers can be added at once. Original files and analysis persist on this device.')
    if files and st.button(f'Process {len(files)} PDF(s)',type='primary'):
        progress=st.progress(0); messages=[]
        for i,f in enumerate(files):
            result=engine.ingest(wid,f); messages.append(result); progress.progress((i+1)/len(files))
        for r in messages:
            if r.get('duplicate'): st.info(f"Already present: {r['title']}")
            elif r.get('error'): st.error(f"{r.get('title', 'PDF')}: {r['error']}")
            else: st.success(f"Processed {r['title']} · {r['pages']} pages" + (f" · {r['warning']}" if r.get('warning') else ''))
        st.rerun()
    st.caption('Scanned image PDFs need OCR; NOESIS flags files with little extractable text. Extraction and local model analysis stay on this device.')
    if papers and st.button('Rerun article analysis'):
        with st.spinner('Re-extracting papers and analyzing with the local model…'):
            updated=engine.reanalyze_workspace(wid)
        failures=[x for x in updated if x['status']=='error']
        if failures: st.error(f"{len(failures)} paper(s) need attention: {failures[0].get('error','')}")
        else: st.success(f'Reanalyzed {len(updated)} paper(s).')
        st.rerun()
    st.subheader('Papers in this workspace')
    if not papers: st.caption('No papers yet.')
    for p in papers:
        with st.container(border=True):
            a,b,c=st.columns([5,1,1]); a.markdown(f"**{p['title'] or p['filename']}**"); a.caption(f"{p['status']} · {p['filename']}"+(f" · {p['warning']}" if p['warning'] else ''))
            if b.button('Details',key='det'+p['id']): st.session_state['article_id']=p['id']; st.session_state['nav_target']='Article library'; st.rerun()
            if c.button('Remove',key='rm'+p['id']): engine.remove_paper(wid,p['id']); st.rerun()
    if len(ready)>=2:
        if st.button('Run discovery analysis →',type='primary'):
            with st.spinner('Comparing research content and retrieving evidence…'): found=engine.discover(wid)
            st.success(f'Analysis complete: {len(found)} evidence-backed candidate connections.'); st.session_state['nav_target']='Discoveries'; st.rerun()

elif page=='Discoveries':
    st.markdown('<div class="eyebrow">RELATIONSHIPS TO EXAMINE</div>',unsafe_allow_html=True); st.title('Discovery explorer')
    st.write('Candidate connections combine concept overlap with passages from both papers. Scores rank candidates; they are not probabilities or scientific validation.')
    if not wid or len(ready)<2: st.info('Add at least two papers to a workspace first.'); st.stop()
    if st.button('Refresh analysis'): engine.discover(wid); st.rerun()
    ds=engine.discoveries(wid)
    if not ds: st.info('Run discovery analysis to find evidence-backed connections. Similarity by itself is not treated as a discovery.')
    for d in ds:
        if not d['a'] or not d['b']: continue
        with st.container(border=True):
            st.markdown(f'<div class="tag">{d["kind"]} · evidence ranking {d["score"]:.2f}</div>',unsafe_allow_html=True)
            a,b=st.columns(2); a.markdown(f"**{d['a']['title']}**"); b.markdown(f"**{d['b']['title']}**")
            st.markdown('**Connection supported by the excerpts**'); st.write(d['explanation'])
            st.markdown('**Shared concepts**'); st.write(' · '.join(d['evidence'].get('concepts',[])))
            left,right=st.columns(2)
            for col,key,label in [(left,'paper_a','Paper A evidence'),(right,'paper_b','Paper B evidence')]:
                with col:
                    st.markdown(f'**{label}**')
                    for q in d['evidence'].get(key,[]):
                        if isinstance(q, dict):
                            st.caption(f"Source page {q.get('page', '?')}")
                            st.markdown('> '+q.get('text', ''))
                        else:
                            st.markdown('> '+str(q))
            st.markdown('**Interpretation (hypothesis)**'); st.write(d['evidence'].get('interpretation', ''))
            st.markdown('**Evidence strength**'); st.caption(d['evidence'].get('evidence_strength', 'Based on the retrieved passages; not a probability.'))
            st.markdown('**Possible next question**'); st.write(d['direction']); st.caption('Interpretation: a research lead only. Review full context and domain assumptions before relying on it.')

elif page=='Knowledge graph':
    st.markdown('<div class="eyebrow">EXPLORE THE KNOWLEDGE STRUCTURE</div>',unsafe_allow_html=True); st.title('Knowledge graph')
    if not wid or not ready: st.info('Upload papers to build a workspace graph.'); st.stop()
    import networkx as nx
    G=nx.Graph()
    for p in ready:
        G.add_node('p:'+p['id'],label=p['title'],kind='Paper')
        info=json.loads(p['analysis'] or '{}')
        for term in info.get('concepts',[])[:10]:
            n='c:'+term.casefold(); G.add_node(n,label=term,kind='Concept'); G.add_edge('p:'+p['id'],n,kind='contains concept')
    for d in engine.discoveries(wid):
        if d['a'] and d['b']: G.add_edge('p:'+d['a']['id'],'p:'+d['b']['id'],kind=d['kind'])
    # Streamlit renders DOT graphs in the browser, so this page does not need
    # an optional plotting package to be installed in the active environment.
    dot=['graph NOESIS {','rankdir=LR;','bgcolor="transparent";','overlap=false;','splines=true;','node [fontname="sans-serif", style="filled", fontcolor="#eef8f6", color="#8fbdb7"];','edge [color="#426b6d", fontcolor="#a9c4c0", fontsize=9];']
    for node,data in G.nodes(data=True):
        shape='box' if data['kind']=='Paper' else 'ellipse'
        fill='#285e59' if data['kind']=='Paper' else '#203f48'
        label=json.dumps(data['label'])
        dot.append(f'{json.dumps(node)} [label={label}, shape={shape}, fillcolor="{fill}"];')
    for u,v,data in G.edges(data=True):
        dot.append(f'{json.dumps(u)} -- {json.dumps(v)} [label={json.dumps(data.get("kind", ""))}];')
    dot.append('}')
    st.graphviz_chart('\n'.join(dot),use_container_width=True); st.caption('Teal nodes are papers; blue-green nodes are extracted concepts. Paper-to-paper edges appear after discovery analysis.')
    st.download_button('Download graph as GraphML','\n'.join(nx.generate_graphml(G)),file_name='noesis_workspace.graphml')

elif page=='Article library':
    st.markdown('<div class="eyebrow">PAPER LEVEL INSPECTION</div>',unsafe_allow_html=True); st.title('Article library')
    workspace_tab, corpus_tab=st.tabs(['Workspace papers','Preprocessed corpus'])
    with workspace_tab:
        if not ready:
            st.info('No uploaded or imported articles in this workspace yet.')
        else:
            selected=st.session_state.get('article_id'); opts={f"{p['title']}":p for p in ready}; labels=list(opts)
            label=next((k for k,v in opts.items() if v['id']==selected),labels[0]); p=opts[st.selectbox('Select article',labels,index=labels.index(label),key='workspace_article_select')]
            st.markdown(f'### {p["title"]}'); st.caption(f"{p['filename']} · {p['year'] or 'Year not extracted'}")
            info=json.loads(p['analysis'] or '{}'); st.caption('Analysis: '+info.get('analysis_mode','local'))
            for key,title in [('abstract','Abstract / extracted opening'),('research_question','Research question'),('methods','Methods'),('findings','Findings'),('limitations','Limitations')]:
                st.markdown('#### '+title); st.write(info.get(key) or ('Not clearly identified in extracted text.' if key!='abstract' else 'No text extracted.'))
            st.markdown('#### Concepts'); st.write(' · '.join(info.get('concepts',[])) or 'None extracted')
            if p['warning']: st.warning(p['warning'])
            with st.expander('Read extracted source text'): st.text_area('Extracted text',p['body'] or '',height=360,label_visibility='collapsed')
    with corpus_tab:
        f=ROOT/'data/processed/noesis_expanded.csv'
        if not f.exists():
            st.info('The preprocessed corpus was not found.')
        else:
            corpus=pd.read_csv(f).fillna('')
            st.caption(f'{len(corpus):,} existing preprocessed articles. These entries use stored abstracts and topic metadata; full PDFs are not included in this corpus.')
            query=st.text_input('Search preprocessed articles',placeholder='Search titles, abstracts and topics',key='library_corpus_search')
            if query:
                mask=corpus.astype(str).apply(lambda col:col.str.contains(query,case=False,regex=False)).any(axis=1)
                corpus=corpus[mask]
            if len(corpus):
                choices={f"{row.get('title','Untitled')} · {row.get('publication_year','')} · {row.get('primary_field','')}":row for _,row in corpus.iterrows()}
                item=choices[st.selectbox('Select preprocessed article',list(choices),key='library_corpus_article')]
                st.markdown(f"### {item.get('title','Untitled article')}")
                st.caption('Preprocessed OpenAlex corpus · '+str(item.get('publication_year') or 'Year not listed')+' · '+str(item.get('primary_field') or 'Field not listed'))
                if item.get('doi'): st.markdown(f"[Open article record]({item['doi']})")
                st.markdown('#### Abstract'); st.write(item.get('abstract') or 'No abstract available in this record.')
                st.markdown('#### Topics'); st.write(item.get('topics') or item.get('primary_topic') or 'No topic metadata available.')
                st.caption('This is the already-preprocessed corpus record. No new PDF extraction or preprocessing has been run.')
            else:
                st.info('No corpus articles match that search.')

elif page=='Research corpus':
    st.markdown('<div class="eyebrow">FOUNDATION CORPUS</div>',unsafe_allow_html=True); st.title('Research corpus')
    f=ROOT/'data/processed/noesis_expanded.csv'
    if not f.exists(): st.info('Existing corpus was not found.'); st.stop()
    df=pd.read_csv(f).fillna(''); st.caption(f'{len(df):,} papers in the preprocessed OpenAlex corpus. Select a record below to add its existing abstract and topic metadata to your active workspace.')
    q=st.text_input('Search titles, abstracts and concepts',placeholder='Search the foundation corpus')
    if q:
        mask=df.astype(str).apply(lambda s:s.str.contains(q,case=False,regex=False)).any(axis=1); df=df[mask]
    cols=[c for c in ['title','primary_field','publication_year','doi'] if c in df]
    st.dataframe(df[cols],use_container_width=True,hide_index=True)
    if not wid:
        st.info('Select or create a workspace before adding an article.')
    elif len(df):
        choices={f"{r.get('title','Untitled')} · {r.get('publication_year','')} · {r.get('primary_field','')}":r for _,r in df.iterrows()}
        selected_label=st.selectbox('Choose a preprocessed article',list(choices))
        selected_record=choices[selected_label].to_dict()
        st.caption('This imports the preprocessed abstract and topic metadata. The corpus record does not contain the full article PDF.')
        if st.button('Add selected article to active workspace',type='primary'):
            result=engine.import_preprocessed_record(wid,selected_record)
            if result.get('duplicate'): st.info(f"Already in this workspace: {result['title']}")
            elif result.get('error'): st.warning(result['error'])
            else:
                st.success(f"Added {result['title']} using the existing preprocessing.")
                st.session_state['nav_target']='Research workspace'; st.rerun()

else:
    st.markdown('<div class="eyebrow">PROJECT INFORMATION</div>',unsafe_allow_html=True)
    st.title('About NOESIS')
    st.markdown('<div class="sub">A space to describe the project, its research goals, the people behind it, and how to get in touch.</div>',unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown('#### The name and philosophy')
        st.write('NOESIS takes its name from the Greek noēsis (νόησις), a concept of understanding and intellectual perception. Here, it describes the moment meaning comes into focus: a researcher sees how one paper connects to another question, field, or perspective.')
    with st.container(border=True):
        st.markdown('#### Why NOESIS explores')
        st.write('NOESIS is motivated by serendipitous information: a researcher can encounter a paper or connection they were not deliberately seeking, then recognize it as unexpectedly useful. The system supports that possibility by combining query relevance with diversity and cross-domain exploration.')
        st.markdown('**Relevance** keeps results connected to a research need. **Difference** makes room for another perspective through MMR and cross-domain graph candidates. **Evidence** helps the researcher judge the lead using passages, shared concepts, and source pages.')
        st.caption('A ranking score is not proof of novelty, usefulness, or serendipity. The researcher reviews the full context and decides whether a lead matters.')
        st.markdown('[Toms on serendipitous information retrieval](https://www.ercim.eu/publication/ws-proceedings/DelNoe01/3_Toms.pdf) · [Systematic review of serendipity in human information behavior](https://doi.org/10.1108/JD-02-2021-0029) · [CLARIAH Media Suite study](https://mediasuite.clariah.nl/blog/2023/01/13/discovery-and-evaluation-of-serendipitous)')
    about_path=ROOT/'data'/'noesis_about.json'
    details={}
    if about_path.exists():
        try:
            details=json.loads(about_path.read_text(encoding='utf-8'))
        except (OSError,ValueError):
            details={}
    defaults={
        'overview': 'NOESIS (An Exploratory Knowledge Discovery Engine) is a local-first Information Retrieval project that helps researchers find relevant papers, reduce repetitive results, and inspect possible connections across research areas. It combines a preprocessed OpenAlex corpus with researcher-uploaded PDFs and presents evidence so users can judge each lead.',
        'motivation': 'Research search can miss useful work when papers use different vocabulary, while highly similar results can repeat the same perspective. NOESIS asks: “How can we retrieve information that is relevant enough to be useful, but different enough to reveal something new?” Its design is inspired by serendipitous information: encountering an unexpected paper or connection and recognizing it as useful in context. The system supports such encounters; its scores do not prove novelty or usefulness.',
        'how_it_works': 'The project collected and preprocessed research records from OpenAlex (the source earlier referred to as “Apex”). The expanded corpus contains 390 records with abstracts and topic metadata across 18 fields and 4 domains. In the workspace, PyMuPDF extracts text from uploaded PDFs and NOESIS identifies concepts and evidence passages. Retrieval experiments compare TF-IDF, BM25, and sentence-transformer semantic similarity. Maximum Marginal Relevance balances query relevance with similarity to already selected papers. Evaluation uses Precision@5, judged-pool Recall@5, nDCG@5, intra-list similarity, and topic diversity. The knowledge graph connects papers to topics, fields, and domains and ranks cross-domain candidate pairs. The dashboard supports workspaces, discoveries, graph exploration, article inspection, corpus search, and About details. Discovery candidates are research leads for human review, not scientific validation.',
        'team': 'Abdelmalek Souad Nour\nZerrari Samah Maria\n5th-Year Engineering · Artificial Intelligence · Group 3',
    }
    st.write('')
    with st.container(border=True):
        st.markdown('#### Add project details')
        st.caption('These details are saved locally with NOESIS and can be edited at any time.')
        with st.form('about_details_form'):
            overview=st.text_area('Project overview',value=details.get('overview') or defaults['overview'],placeholder='What is NOESIS, and who is it for?',height=110)
            motivation=st.text_area('Research motivation',value=details.get('motivation') or defaults['motivation'],placeholder='What question or challenge led to this project?',height=110)
            how_it_works=st.text_area('How NOESIS works',value=details.get('how_it_works') or defaults['how_it_works'],placeholder='Describe the corpus, preprocessing, retrieval, and discovery workflow.',height=110)
            team=st.text_area('Team and acknowledgements',value=details.get('team') or defaults['team'],placeholder='Add names, roles, affiliations, or acknowledgements.',height=90)
            contact=st.text_area('Contact details',value=details.get('contact',''),placeholder='Add a project email, website, or other contact information.',height=80)
            if st.form_submit_button('Save About details',type='primary'):
                about_path.parent.mkdir(parents=True,exist_ok=True)
                about_path.write_text(json.dumps({'overview':overview,'motivation':motivation,'how_it_works':how_it_works,'team':team,'contact':contact},ensure_ascii=False,indent=2),encoding='utf-8')
                st.success('About details saved.')
