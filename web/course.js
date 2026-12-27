/* Custom YouTube Course Routes ("Make Your Own Route") — Phase 1: Hub, Verification Wizard,
 * Managed llama-server Settings, Course Roadmap, and Progress-Tracked Embedded YouTube Player.
 */
window.Course=(()=>{
  let ctx=null;
  const $=(s,r=document)=>r.querySelector(s),$$=(s,r=document)=>[...r.querySelectorAll(s)];

  /* ---- Time & formatting helpers ---- */
  function fmtTs(sec){
    const s=Math.max(0,Math.floor(Number(sec)||0));
    const h=Math.floor(s/3600),m=Math.floor((s%3600)/60),r=s%60;
    return h?`${h}:${String(m).padStart(2,'0')}:${String(r).padStart(2,'0')}`:`${m}:${String(r).padStart(2,'0')}`;
  }
  function fmtDur(sec){
    const s=Math.max(0,Math.round(Number(sec)||0));
    if(!s)return'—';
    const h=Math.floor(s/3600),m=Math.round((s%3600)/60);
    return h?`${h}h ${m}m`:`${Math.max(1,m)} min`;
  }
  function parseTsStr(str){
    const p=String(str).split(':').map(Number);
    if(p.length===3)return p[0]*3600+p[1]*60+p[2];
    if(p.length===2)return p[0]*60+p[1];
    return 0;
  }
  /* Render markdown and turn [MM:SS], [H:MM:SS], and [V# MM:SS] citations into clickable jump pills */
  function renderAnswerMd(text){
    let html=ctx.md(text||'');
    html=html.replace(/\[V(\d+)\s+(\d{1,2}:\d{2}(?::\d{2})?)\]/g,(_,vn,ts)=>{
      const sec=parseTsStr(ts);
      return`<button type="button" class="ts-pill cite" data-cite-v="${Number(vn)-1}" data-seek="${sec}">V${vn} ${ts}</button>`;
    });
    html=html.replace(/\[(\d{1,2}:\d{2}(?::\d{2})?)\]/g,(_,ts)=>{
      const sec=parseTsStr(ts);
      return`<button type="button" class="ts-pill cite" data-seek="${sec}">${ts}</button>`;
    });
    return html;
  }
  /* Read SSE stream from a POST fetch (preserves X-Lab CSRF header) */
  async function streamPost(path,body,onEvent){
    const r=await fetch('/api/'+path,{
      method:'POST',
      headers:{'X-Lab':'1','Content-Type':'application/json'},
      body:JSON.stringify(body),
    });
    if(!r.ok){
      let msg=String(r.status);
      try{const j=await r.json();msg=j.error||msg}catch(_){}
      throw new Error(msg);
    }
    const reader=r.body.getReader(),dec=new TextDecoder();
    let buf='';
    while(true){
      const {value,done}=await reader.read();
      if(done)break;
      buf+=dec.decode(value,{stream:true});
      const parts=buf.split('\n\n');
      buf=parts.pop()||'';
      for(const part of parts){
        const line=part.split('\n').find(l=>l.startsWith('data:'));
        if(!line)continue;
        try{onEvent(JSON.parse(line.slice(5).trim()))}catch(_){}
      }
    }
  }
  function statusBadge(st){
    const map={
      ready:['ok','Ready'],
      skipped_non_instructional:['','Skipped'],
      downloading:['info','Downloading…'],
      transcribing:['info','Transcribing…'],
      vision:['info','Analyzing slides…'],
      synthesizing:['info','Synthesizing…'],
      failed:['warn','Failed'],
      pending:['','Queued'],
    };
    const [cls,lbl]=map[st]||['',st||'Pending'];
    return`<span class="badge ${cls}">${ctx.esc(lbl)}</span>`;
  }
  function vidBar(sc){
    const w=Math.min(100,Math.max(0,sc?.watch_pct||0));
    const c=sc?.checkpoint_pct!=null?Math.min(100,Math.max(0,sc.checkpoint_pct)):0;
    const q=sc?.quiz_pct!=null?Math.min(100,Math.max(0,sc.quiz_pct)):0;
    return`<div class="bar" role="img" aria-label="Watch ${w}%, checkpoints ${c}%, quiz ${q}%"><i class="a" style="width:${w/3}%"></i><i class="b" style="width:${c/3}%"></i><i class="c" style="width:${q/3}%"></i></div>`;
  }

  /* ---- YouTube IFrame Player API lazy loader ---- */
  let ytReadyPromise=null;
  function loadYTApi(){
    if(window.YT&&window.YT.Player)return Promise.resolve(window.YT);
    if(ytReadyPromise)return ytReadyPromise;
    ytReadyPromise=new Promise((resolve,reject)=>{
      const prev=window.onYouTubeIframeAPIReady;
      window.onYouTubeIframeAPIReady=()=>{
        if(typeof prev==='function')try{prev()}catch(_){}
        resolve(window.YT);
      };
      const sc=document.createElement('script');
      sc.src='https://www.youtube.com/iframe_api';
      sc.async=true;
      sc.onerror=()=>reject(new Error('Failed to load YouTube IFrame Player API.'));
      document.head.append(sc);
      setTimeout(()=>{if(!(window.YT&&window.YT.Player))reject(new Error('YouTube Player API timed out.'))},15000);
    });
    return ytReadyPromise;
  }

  /* ---- Modal helper ---- */
  function openModal(title,bodyHtml,onBind){
    closeModal();
    const bg=document.createElement('div');
    bg.className='modal-bg';
    bg.id='course-modal';
    bg.innerHTML=`<div class="modal" role="dialog" aria-modal="true" aria-label="${ctx.esc(title)}">
      <div class="modal-head row sb"><h2>${ctx.esc(title)}</h2><button type="button" class="sm" id="modal-x" aria-label="Close">✕</button></div>
      <div class="modal-body">${bodyHtml}</div>
    </div>`;
    document.body.append(bg);
    const onKey=e=>{if(e.key==='Escape')closeModal()};
    bg._cleanup=()=>removeEventListener('keydown',onKey);
    addEventListener('keydown',onKey);
    $('#modal-x',bg).onclick=closeModal;
    bg.onclick=e=>{if(e.target===bg)closeModal()};
    onBind?.(bg);
    return bg;
  }
  function closeModal(){
    const m=$('#course-modal');
    if(m){m._cleanup?.();m.remove()}
  }

  /* ---- 1. Route Hub Cards ---- */
  function renderHubCards(customRoutes){
    const cards=(customRoutes||[]).map(r=>{
      const s=r.summary||{};
      const wPct=s.watch_pct||0,qAvg=s.quiz_avg;
      const qPct=qAvg!=null?qAvg:0;
      const res=s.resume;
      const resumeHref=res?`#course/${r.id}/v/${res.video_id}`:`#course/${r.id}`;
      return`<article class="route-card course-card">
        <div class="row sb"><h2>${ctx.esc(r.title)}</h2><span class="badge ok">YouTube Course</span></div>
        <p class="sm">${ctx.esc(r.tagline||r.channel||'Custom YouTube Course')}</p>
        <div class="sm num">${s.total_videos||0} videos · ${fmtDur(s.total_duration_s)} · ${s.ready_videos||0}/${s.total_videos||0} processed · Rank: <b>${ctx.esc(s.rank||'Enrolled')}</b></div>
        <div class="stats">
          <div class="stat"><div class="row sb sm"><span>Watched</span><span class="num">${s.completed_videos||0}/${s.total_videos||0} done</span></div><div class="pbar"><i style="width:${wPct}%"></i></div><span class="sm num">${wPct}% watched</span></div>
          <div class="stat"><div class="row sb sm"><span>Quizzes</span><span class="num">${s.quizzes_taken||0} taken</span></div><div class="pbar learn"><i style="width:${qPct}%"></i></div><span class="sm num">${qAvg!=null?qAvg+'% avg':'Not started'}</span></div>
        </div>
        <div class="row"><button class="go" data-nav="${resumeHref}">${res&&res.resume_s>5?`Resume (${fmtTs(res.resume_s)}) →`:'Open Course →'}</button><button data-nav="#course/${r.id}">Course Roadmap</button></div>
      </article>`;
    }).join('');
    return cards;
  }

  function renderAddCard(){
    return`<article class="route-card add-course-card">
      <div class="row sb"><h2>Make your own route</h2><span class="badge">Local AI</span></div>
      <p class="sm">Paste any YouTube course playlist. Digital Eng Dojo verifies it is a real course, processes one lecture at a time with local models (deleting raw video right after), and saves notes, timestamped Q&amp;A, and quizzes locally.</p>
      <div class="row" style="margin-top:auto"><button class="go" id="hub-add-course">+ Add YouTube Course</button><button id="hub-import-bundle">Import bundle</button><button id="hub-models">Local models</button></div>
      <input type="file" id="hub-import-file" accept=".json,application/json" hidden>
    </article>`;
  }

  function bindHub(root){
    const add=$('#hub-add-course',root);if(add)add.onclick=()=>openWizard();
    const lm=$('#hub-models',root);if(lm)lm.onclick=()=>openSettings();
    const imp=$('#hub-import-bundle',root),finp=$('#hub-import-file',root);
    if(imp&&finp){
      imp.onclick=()=>finp.click();
      finp.onchange=async()=>{
        const f=finp.files?.[0];finp.value='';
        if(!f)return;
        try{
          const bundle=JSON.parse(await f.text());
          const r=await ctx.api('custom-routes/import',{bundle});
          await ctx.refreshState();
          ctx.toast(`Imported course "${r.route.title}"!`);
          location.hash=`course/${r.route.id}`;
        }catch(err){ctx.toast('Import failed: '+err.message)}
      };
    }
  }

  /* ---- 2. Local Models & Managed llama-server Settings Modal ---- */
  async function openSettings(){
    let data;
    try{data=await ctx.api('custom-routes/settings')}catch(e){return ctx.toast(e.message)}
    let {settings,health,ggufs}=data;

    const ggufOpts=(list,cur)=>`<option value="">— Select discovered local file —</option>`+(list||[]).map(g=>`<option value="${ctx.esc(g.path)}" ${g.path===cur?'selected':''}>${ctx.esc(g.name)} (${g.size_gb} GB · ${ctx.esc(g.parent)})</option>`).join('');
    const slotBadge=st=>{
      const m={ready:['ok','Ready'],starting:['info','Starting…'],stopped:['','Stopped (auto-starts)'],unreachable:['bad','Unreachable'],unconfigured:['warn','Not configured'],disabled:['','Disabled']};
      const [c,t]=m[st]||['',st||''];
      return`<span class="badge ${c}">${ctx.esc(t)}</span>`;
    };

    const render=bg=>{
      const h=health,s=settings,srv=h.server?.slots||{};
      const pre=`<div class="preflight row">
        <span class="badge ${h.yt_dlp?'ok':'warn'}">yt-dlp ${h.yt_dlp?'✓':'missing'}</span>
        <span class="badge ${h.ffmpeg?'ok':'warn'}">ffmpeg ${h.ffmpeg?'✓':'missing'}</span>
        <span class="badge ${h.llama_server_bin?'ok':'warn'}">llama-server ${h.llama_server_bin?'✓':'not in PATH'}</span>
        <span class="badge ${h.faster_whisper?'ok':'warn'}">faster-whisper ${h.faster_whisper==='direct'?'✓':h.faster_whisper==='uv_isolated'?'✓ (via uv)':'missing'}</span>
      </div>`;

      const slotCard=(slot,title,desc,modes)=>{
        const c=s[slot]||{},st=srv[slot]||{};
        const isManaged=c.mode==='managed',isExt=c.mode==='external';
        return`<section class="cfg-card" data-slot="${slot}">
          <div class="row sb"><div><b>${ctx.esc(title)}</b> <span class="sm">${ctx.esc(desc)}</span></div><div class="row" style="gap:6px">${slotBadge(st.state)}${c.mode!=='disabled'&&c.mode!=='same_as_llm'?`<button type="button" class="sm" data-act="test" data-s="${slot}">Test</button>`:''}${isManaged?`<button type="button" class="sm" data-act="start" data-s="${slot}">Start</button><button type="button" class="sm" data-act="stop" data-s="${slot}">Stop</button>`:''}</div></div>
          <div class="cfg-grid">
            <label class="sm">Mode<select data-f="${slot}.mode">${modes.map(([v,l])=>`<option value="${v}" ${c.mode===v?'selected':''}>${l}</option>`).join('')}</select></label>
            ${isExt?`<label class="sm">OpenAI-compatible Base URL<input type="text" data-f="${slot}.endpoint" value="${ctx.esc(c.endpoint||'')}" placeholder="http://127.0.0.1:8080/v1"></label>
              <label class="sm">Model ID (optional)<input type="text" data-f="${slot}.model" value="${ctx.esc(c.model||'')}" placeholder="e.g. qwen3 / gemma4"></label>
              <label class="sm">API Key (optional)<input type="password" data-f="${slot}.api_key" value="${ctx.esc(c.api_key||'')}"></label>`:''}
            ${isManaged?`<label class="sm full">Local GGUF file (discovered)<select data-pick="${slot}.gguf_path">${ggufOpts(ggufs.models,c.gguf_path)}</select></label>
              <label class="sm full">Or GGUF file path<input type="text" data-f="${slot}.gguf_path" value="${ctx.esc(c.gguf_path||'')}" placeholder="/path/to/model.gguf"></label>
              <label class="sm full">Or Hugging Face repo (--hf-repo, auto-downloads mmproj)<input type="text" data-f="${slot}.hf_repo" value="${ctx.esc(c.hf_repo||'')}" placeholder="e.g. unsloth/Qwen3.5-4B-GGUF:Q4_K_M"></label>
              ${slot!=='embeddings'?`<label class="sm full">Multimodal projector (--mmproj, optional for Vision)<select data-pick="${slot}.mmproj_path">${ggufOpts(ggufs.mmprojs,c.mmproj_path)}</select></label>
              <label class="sm full">Or mmproj path<input type="text" data-f="${slot}.mmproj_path" value="${ctx.esc(c.mmproj_path||'')}" placeholder="/path/to/mmproj.gguf"></label>`:''}
              <label class="sm">Context size<input type="number" data-f="${slot}.ctx_size" value="${c.ctx_size||16384}" min="2048" step="1024"></label>
              <label class="sm">GPU layers (-ngl)<input type="number" data-f="${slot}.gpu_layers" value="${c.gpu_layers??99}" min="0" max="200"></label>
              <label class="sm">Port<input type="number" data-f="${slot}.port" value="${c.port||18080}" min="1025" max="65535"></label>
              <label class="sm">Idle auto-stop (sec)<input type="number" data-f="${slot}.idle_timeout_s" value="${c.idle_timeout_s||600}" min="60" step="60"></label>`:''}
          </div>
          <div class="sm" data-out="${slot}" style="margin-top:4px"></div>
        </section>`;
      };

      const asr=s.asr||{},pr=s.processing||{};
      $('.modal-body',bg).innerHTML=`${pre}
        <p class="sm">Single-GPU friendly: managed <code>llama-server</code> instances auto-start on demand, swap cleanly when Vision and Overall LLM use different models, auto-stop when idle, and yield VRAM before PyTorch lab runs. To download &amp; auto-configure recommended local models upfront, run <code>uv run python tools/setup_models.py</code> (or <code>--list</code>).</p>
        ${slotCard('llm','Overall LLM','Verification, chapters, quizzes, and Ask-the-Video Q&A',[['managed','Managed llama-server (auto-start/stop)'],['external','External OpenAI-compatible URL']])}
        ${slotCard('vision','Vision Model (VLM)','Reads slides, code, diagrams, and whiteboards from keyframes',[['same_as_llm','Same multimodal server as Overall LLM'],['managed','Separate managed llama-server'],['external','External OpenAI-compatible Vision URL'],['disabled','Disabled (audio + transcript only)']])}
        <section class="cfg-card">
          <div><b>Audio Transcription (ASR)</b> <span class="sm">Converts lecture speech to timestamped transcripts</span></div>
          <div class="cfg-grid">
            <label class="sm">Strategy<select data-f="asr.mode">
              <option value="smart_hybrid" ${asr.mode==='smart_hybrid'?'selected':''}>Smart Hybrid (manual YT captions else faster-whisper)</option>
              <option value="faster_whisper" ${asr.mode==='faster_whisper'?'selected':''}>Always local faster-whisper</option>
              <option value="openai_audio" ${asr.mode==='openai_audio'?'selected':''}>External OpenAI /v1/audio/transcriptions</option>
              <option value="youtube_captions" ${asr.mode==='youtube_captions'?'selected':''}>YouTube captions only (fastest)</option>
            </select></label>
            <label class="sm">Whisper model<input type="text" data-f="asr.whisper_model" value="${ctx.esc(asr.whisper_model||'large-v3-turbo')}"></label>
            <label class="sm">Language (blank = auto)<input type="text" data-f="asr.language" value="${ctx.esc(asr.language||'')}" placeholder="en"></label>
            ${asr.mode==='openai_audio'?`<label class="sm full">Audio endpoint<input type="text" data-f="asr.endpoint" value="${ctx.esc(asr.endpoint||'')}" placeholder="http://127.0.0.1:8000/v1"></label>`:''}
          </div>
        </section>
        ${slotCard('embeddings','Embeddings (Optional)','Hybrid semantic search across playlist (SQLite FTS5 always active)',[['disabled','Disabled (SQLite FTS5 only)'],['external','External /v1/embeddings URL'],['managed','Managed llama-server --embedding']])}
        <section class="cfg-card">
          <div><b>Processing &amp; Verification Defaults</b></div>
          <div class="cfg-grid">
            <label class="sm">Temp video quality<select data-f="processing.video_quality"><option value="480p" ${pr.video_quality==='480p'?'selected':''}>480p (faster downloads)</option><option value="720p" ${pr.video_quality==='720p'?'selected':''}>720p (sharper code/slides)</option></select></label>
            <label class="sm">Delay between videos (sec)<input type="number" data-f="processing.delay_between_videos_s" value="${pr.delay_between_videos_s??3}" min="0" max="60"></label>
            <label class="sm">Extra GGUF scan dirs (comma-sep)<input type="text" data-f="processing.model_scan_dirs" value="${ctx.esc((pr.model_scan_dirs||[]).join(', '))}" placeholder="~/models"></label>
            <label class="sm">yt-dlp cookies browser (optional)<input type="text" data-f="processing.cookies_from_browser" value="${ctx.esc(pr.cookies_from_browser||'')}" placeholder="chrome or firefox"></label>
            <label class="sm row full"><input type="checkbox" data-f="processing.keep_thumbnails" ${pr.keep_thumbnails?'checked':''}> Keep tiny compressed WebP slide thumbnails (~0.5 MB/lecture)</label>
            <label class="sm row full"><input type="checkbox" data-f="processing.strict_verification" ${pr.strict_verification?'checked':''}> Strict verification (also block borderline series like conference talks)</label>
          </div>
        </section>
        <div class="row sb" style="margin-top:8px"><button type="button" id="cfg-stop-all" class="sm">Stop all managed servers</button><div class="row"><button type="button" id="cfg-cancel">Close</button><button type="button" class="go" id="cfg-save">Save settings</button></div></div>`;

      const collect=()=>{
        const next=JSON.parse(JSON.stringify(settings));
        $$('[data-f]',bg).forEach(el=>{
          const [sec,key]=el.dataset.f.split('.');
          next[sec]=next[sec]||{};
          if(el.type==='checkbox')next[sec][key]=el.checked;
          else if(el.type==='number')next[sec][key]=Number(el.value);
          else if(sec==='processing'&&key==='model_scan_dirs')next[sec][key]=el.value.split(',').map(x=>x.trim()).filter(Boolean);
          else next[sec][key]=el.value.trim();
        });
        return next;
      };
      $$('[data-pick]',bg).forEach(sel=>sel.onchange=()=>{
        if(!sel.value)return;
        const inp=$(`[data-f="${sel.dataset.pick}"]`,bg);
        if(inp)inp.value=sel.value;
      });
      $$('[data-f$=".mode"]',bg).forEach(sel=>sel.onchange=()=>{settings=collect();render(bg)});
      const save=async()=>{
        const r=await ctx.api('custom-routes/settings',{settings:collect()});
        settings=r.settings;health=r.health;ggufs=r.ggufs;
        render(bg);
      };
      $('#cfg-save',bg).onclick=async()=>{try{await save();ctx.toast('Local model settings saved.')}catch(e){ctx.toast(e.message)}};
      $('#cfg-cancel',bg).onclick=closeModal;
      $('#cfg-stop-all',bg).onclick=async()=>{try{const r=await ctx.api('custom-routes/models/action',{slot:'all',action:'stop'});health=r.health;render(bg);ctx.toast('Managed servers stopped.')}catch(e){ctx.toast(e.message)}};
      $$('[data-act]',bg).forEach(b=>b.onclick=async()=>{
        const slot=b.dataset.s,act=b.dataset.act,out=$(`[data-out="${slot}"]`,bg);
        b.disabled=true;if(out)out.textContent=act==='start'?'Starting llama-server…':act==='test'?'Testing model…':'Stopping…';
        try{
          await save();
          const r=await ctx.api('custom-routes/models/action',{slot,action:act});
          health=r.health;render(bg);
          const out2=$(`[data-out="${slot}"]`,bg);
          if(out2)out2.innerHTML=`<span class="good">${act==='test'?`Reply: ${ctx.esc(r.reply||'OK')}`:`${act} succeeded.`}</span>`;
        }catch(e){
          const out2=$(`[data-out="${slot}"]`,bg);
          if(out2)out2.innerHTML=`<span class="bad">${ctx.esc(e.message)}</span>`;
        }
      });
    };
    openModal('Local Models & Course Settings','',render);
  }

  /* ---- 3. Make Your Own Route Wizard (with Course Verification Gate) ---- */
  function openWizard(){
    let preview=null,busy=false;
    const render=bg=>{
      const body=$('.modal-body',bg);
      let resultHtml='';
      if(preview){
        const pl=preview.playlist,v=preview.verification,h=preview.health;
        const excl=new Set(v.suggested_exclusions||[]);
        const playable=(pl.videos||[]).filter(x=>!x.unavailable);
        let boxCls='verify-box',badge='',extra='';
        if(v.verdict==='verified_course'){
          boxCls+=' ok';
          badge=`<span class="badge ok">Verified Course</span> <span class="badge info">${ctx.esc(v.classification||'course')}</span> <span class="badge">Coherence ${v.coherence_score}/100</span>`;
        }else if(v.verdict==='borderline_learning'){
          boxCls+=' warn';
          badge=`<span class="badge warn">Borderline Learning Series</span> <span class="badge">${ctx.esc(v.classification||'series')}</span> <span class="badge">Coherence ${v.coherence_score}/100</span>`;
          extra=`<label class="row sm" style="margin-top:8px"><input type="checkbox" id="wz-confirm"> <b>I understand this is not a sequential course — create route anyway</b></label>`;
        }else if(v.verdict==='needs_llm'){
          boxCls+=' warn';
          badge=`<span class="badge warn">Local LLM Required for Verification</span>`;
          extra=`<div class="row" style="margin-top:8px"><button type="button" id="wz-open-cfg">Configure Local Models →</button></div>`;
        }else{
          boxCls+=' bad';
          badge=`<span class="badge warn">Rejected — Not a Course</span> ${v.classification?`<span class="badge">${ctx.esc(v.classification)}</span>`:''}`;
        }

        resultHtml=`<section class="${boxCls}">
          <div class="row" style="gap:6px">${badge}</div>
          <h3 style="margin-top:8px">${ctx.esc(pl.title)}${v.subject_domain?` <span class="sm">· ${ctx.esc(v.subject_domain)}</span>`:''}</h3>
          <p class="sm" style="margin-top:4px">${ctx.esc(v.reason||'')}</p>
          ${(v.pedagogical_signals||[]).length?`<div class="row" style="gap:5px;margin-top:8px">${v.pedagogical_signals.map(x=>`<span class="badge ok">${ctx.esc(x)}</span>`).join('')}</div>`:''}
          ${(v.red_flags||[]).length?`<div class="row" style="gap:5px;margin-top:6px">${v.red_flags.map(x=>`<span class="badge warn">${ctx.esc(x)}</span>`).join('')}</div>`:''}
          ${extra}
        </section>`;

        if(v.can_create){
          const totDur=playable.reduce((a,x)=>a+(x.duration_s||0),0);
          resultHtml+=`<div class="cfg-grid" style="margin-top:10px">
            <label class="sm">Processing preset<select id="wz-preset">
              <option value="full">Full Multimodal (Audio + Slide Vision + LLM)</option>
              <option value="audio_llm">Audio + LLM (skip vision keyframes)</option>
              <option value="captions_llm">Fast (YouTube captions + LLM)</option>
            </select></label>
            <label class="sm">Temp video quality<select id="wz-qual">
              <option value="480p">480p (faster)</option>
              <option value="720p">720p (sharper code/slides)</option>
            </select></label>
            <label class="sm row full"><input type="checkbox" id="wz-thumbs"> Keep tiny compressed WebP slide thumbnails (~0.5 MB/lecture)</label>
          </div>
          <details open style="margin-top:10px"><summary class="sm"><b>Videos to include</b> (${playable.length} playable · ${fmtDur(totDur)}${pl.unavailable_count?` · ${pl.unavailable_count} unavailable skipped`:''})</summary>
            <div class="vid-pick">${playable.map((x,i)=>{
              const isExcl=excl.has(x.id);
              return`<label class="row sm"><input type="checkbox" data-vid="${ctx.esc(x.id)}" ${isExcl?'':'checked'}><span class="num">${i+1}.</span><span style="flex:1">${ctx.esc(x.title)}</span>${isExcl?'<span class="badge warn">Trailer/Promo</span>':''}<span class="num">${fmtTs(x.duration_s)}</span></label>`;
            }).join('')}</div>
          </details>
          <div class="row sb" style="margin-top:12px">
            <span class="sm">Raw videos are never kept on disk — only local notes, transcripts, and quizzes.</span>
            <button type="button" class="go" id="wz-create" ${v.requires_confirmation?'disabled':''}>Create Course Route →</button>
          </div>`;
        }
      }

      body.innerHTML=`<p class="sm">Paste a public or unlisted YouTube course playlist URL. We inspect playlist metadata and run the local LLM <b>Course Verification Gate</b> before downloading anything.</p>
        <form id="wz-form" class="row" style="margin-top:8px">
          <input type="url" id="wz-url" style="flex:1;min-width:240px" placeholder="https://www.youtube.com/playlist?list=..." value="${ctx.esc(preview?.playlist?.url||'')}" required>
          <button type="submit" class="go" id="wz-go" ${busy?'disabled':''}>${busy?'Verifying…':'Verify playlist'}</button>
        </form>
        <div id="wz-err" class="bad sm" style="margin-top:6px"></div>
        ${resultHtml}`;

      $('#wz-form',bg).onsubmit=async e=>{
        e.preventDefault();
        if(busy)return;
        const url=$('#wz-url',bg).value.trim();
        if(!url)return;
        busy=true;$('#wz-go',bg).disabled=true;$('#wz-go',bg).textContent='Verifying playlist…';$('#wz-err',bg).textContent='';
        try{
          preview=await ctx.api('custom-routes/preview',{url});
          busy=false;render(bg);
        }catch(err){
          busy=false;$('#wz-go',bg).disabled=false;$('#wz-go',bg).textContent='Verify playlist';
          $('#wz-err',bg).textContent=err.message;
        }
      };
      if($('#wz-open-cfg',bg))$('#wz-open-cfg',bg).onclick=()=>{closeModal();openSettings()};
      if($('#wz-confirm',bg))$('#wz-confirm',bg).onchange=e=>{$('#wz-create',bg).disabled=!e.target.checked};
      if($('#wz-create',bg))$('#wz-create',bg).onclick=async()=>{
        const sel=$$('[data-vid]:checked',bg).map(x=>x.dataset.vid);
        if(!sel.length)return ctx.toast('Select at least one video.');
        const btn=$('#wz-create',bg);btn.disabled=true;btn.textContent='Creating…';
        try{
          const res=await ctx.api('custom-routes',{
            preview_token:preview.preview_token,
            selected_video_ids:sel,
            preset:$('#wz-preset',bg).value,
            video_quality:$('#wz-qual',bg).value,
            keep_thumbnails:$('#wz-thumbs',bg).checked,
            confirmed_borderline:!!$('#wz-confirm',bg)?.checked,
          });
          await ctx.refreshState();
          closeModal();
          ctx.toast('Course route created!');
          location.hash=`course/${res.route.id}`;
        }catch(err){
          btn.disabled=false;btn.textContent='Create Course Route →';
          ctx.toast(err.message);
        }
      };
    };
    openModal('Make Your Own Route — YouTube Course','',render);
  }

  /* ---- 4. Course Roadmap View (#course/<rid>) ---- */
  function courseRoadmap(rid){
    let alive=true,es=null,lastData=null;
    const encR=encodeURIComponent(rid);

    const renderQueueBanner=(q,videos)=>{
      const box=$('#c-queue');if(!box)return;
      const byId=Object.fromEntries((videos||[]).map(v=>[v.id,v]));
      const pending=(videos||[]).filter(v=>v.status==='pending'||v.status==='failed').length;
      if(!q?.active&&!q?.queued_count&&!pending){box.hidden=true;return}
      box.hidden=false;
      const act=q?.active;
      const actVid=act?byId[act.vid]:null;
      const pct=act&&act.frac!=null?Math.round(100*act.frac):null;
      box.innerHTML=`<div class="row sb">
        <div><b>${act?`Processing: ${ctx.esc(actVid?.title||act.vid)}`:q?.paused?'Processing queue paused':`${pending} lecture${pending===1?'':'s'} waiting to be processed`}</b>
          <div class="sm">${ctx.esc(act?`${act.stage} · ${act.detail||''}`:`${q?.queued_count||0} queued · Raw videos are deleted right after each lecture finishes.`)}</div>
        </div>
        <div class="row">
          ${act||q?.queued_count?`<button type="button" class="sm" id="q-toggle">${q?.paused?'Resume queue':'Pause queue'}</button>`:`<button type="button" class="go sm" id="q-start">Process lectures</button>`}
        </div>
      </div>
      ${act?`<div class="prog ${pct==null?'busy':''}" style="margin-top:8px"><i style="${pct!=null?`width:${pct}%`:''}"></i></div>`:''}`;
      if($('#q-toggle',box))$('#q-toggle',box).onclick=async()=>{
        await ctx.api(`custom-routes/${encR}/process`,{action:q?.paused?'resume':'pause'});
      };
      if($('#q-start',box))$('#q-start',box).onclick=async()=>{
        await ctx.api(`custom-routes/${encR}/process`,{action:'start'});
      };
    };

    const draw=async()=>{
      let data;
      try{data=await ctx.api(`custom-routes/${encR}`)}catch(e){
        if(!alive)return;
        ctx.app.innerHTML=`<header class="top"><a href="#">← Routes</a><h2>Course not found</h2></header><main class="home one"><p class="bad">${ctx.esc(e.message)}</p></main>`;
        return;
      }
      if(!alive)return;
      lastData=data;
      const {route:R,summary:S,videos:V,queue:Q}=data;
      const byId=Object.fromEntries(V.map(v=>[v.id,v]));
      const res=S.resume;
      document.title=`${R.title} · Digital Eng Dojo`;
      const acts=(R.acts&&R.acts.length)?R.acts:[{n:1,title:'Course Lectures',desc:'',video_ids:V.map(v=>v.id)}];

      ctx.app.innerHTML=`<header class="top">
        <a href="#">← Routes</a>
        <h2>${ctx.esc(R.title)}</h2>
        <span class="badge ok">YouTube Course</span>
        <span>${ctx.esc(S.rank||'Enrolled')}</span>
        <span class="sm num" id="c-stat">${S.watch_pct||0}% watched · ${S.ready_videos||0}/${S.total_videos||0} processed</span>
        <button id="c-models" class="sm">Local models</button>
        <button id="c-reset" class="sm">Reset progress</button>
        <button id="c-del" class="sm">Delete route</button>
        <button id="th">Light / dark</button>
      </header>
      <main class="home one">
        <h1>${ctx.esc(R.title)}</h1>
        <p class="lead">${ctx.esc(R.tagline||R.channel||'')} · ${S.total_videos} lessons · ${fmtDur(S.total_duration_s)}${R.verification?.coherence_score?` · Verified course (${R.verification.coherence_score}/100)`:''}</p>
        <div class="row" style="margin-bottom:14px">
          ${res?`<button class="go" id="c-resume">${res.resume_s>5?`Continue at ${fmtTs(res.resume_s)}`:'Start'}: ${ctx.esc(res.title)}</button>`:''}
          <button type="button" id="c-ask">Ask the course</button>
          ${R.playlist_url?`<button type="button" id="c-sync" title="Check YouTube playlist for newly added lectures without touching processed ones">Sync playlist</button>`:''}
          <a class="sm" href="/api/custom-routes/${encR}/export" download="${ctx.esc(rid)}-course-bundle.json" title="Export processed metadata (zero video files)">Export bundle</a>
          ${R.playlist_url?`<a class="sm" href="${ctx.esc(R.playlist_url)}" target="_blank" rel="noopener">Open playlist on YouTube ↗</a>`:''}
        </div>
        <div id="c-queue" class="queue-box" hidden></div>
        ${acts.map(a=>{
          const items=(a.video_ids||[]).map(id=>byId[id]).filter(Boolean);
          if(!items.length)return'';
          return`<section class="act"><h2>${a.n}. ${ctx.esc(a.title)}</h2>${a.desc?`<p class="sm" style="margin-bottom:10px">${ctx.esc(a.desc)}</p>`:''}
            ${items.map(v=>{
              const vp=v.progress||{},sc=v.scores||{};
              const isNext=res&&res.video_id===v.id;
              const canPrio=v.status==='pending'||v.status==='failed';
              return`<div class="vrow"><button class="layer ${vp.completed?'done':''} ${isNext?'next':''}" data-vid="${ctx.esc(v.id)}">
                <span><b>${v.index+1}. ${ctx.esc(v.title)}</b> <span data-vst="${ctx.esc(v.id)}">${statusBadge(v.status)}</span>${vp.completed?' <span class="badge ok">Watched</span>':''}<br>
                  <span class="sm">${vp.resume_s>5&&!vp.completed?`Resume at ${fmtTs(vp.resume_s)} · `:''}${sc.watch_pct||0}% watched${sc.quiz_pct!=null?` · Quiz ${sc.quiz_pct}%`:''}${(v.concepts_preview||[]).length?` · ${v.concepts_preview.slice(0,3).map(c=>ctx.esc(c)).join(', ')}`:''}${v.error?` · <span class="bad">${ctx.esc(v.error.slice(0,90))}</span>`:''}</span>
                </span>
                <span class="sm r num">${fmtTs(v.duration_s)}</span>
                <span>${vidBar(sc)}</span>
              </button>${canPrio?`<button type="button" class="sm vprio" data-prio="${ctx.esc(v.id)}" title="${v.status==='failed'?'Retry processing':'Move to front of processing queue'}">${v.status==='failed'?'Retry':'Process now'}</button>`:''}</div>`;
            }).join('')}
          </section>`;
        }).join('')}
        <p class="sm" style="margin-top:14px">Bars: watch progress (blue), in-video checkpoints (green), end-of-video quiz (yellow). Videos stream directly from YouTube; only processed metadata &amp; progress are stored locally.</p>
      </main>`;

      renderQueueBanner(Q,V);
      $('#th').onclick=ctx.theme;
      $('#c-models').onclick=openSettings;
      if($('#c-resume'))$('#c-resume').onclick=()=>location.hash=`course/${rid}/v/${res.video_id}`;
      if($('#c-ask'))$('#c-ask').onclick=()=>openAskCourseModal(rid,R,V);
      if($('#c-sync'))$('#c-sync').onclick=async e=>{
        const btn=e.target;btn.disabled=true;btn.textContent='Syncing…';
        try{
          const r=await ctx.api(`custom-routes/${encR}/sync`,{});
          ctx.toast(r.added_count?`Added ${r.added_count} new lecture${r.added_count===1?'':'s'} and queued them for processing.`:'Playlist is already up to date.');
          draw();
        }catch(err){btn.disabled=false;btn.textContent='Sync playlist';ctx.toast(err.message)}
      };
      $$('[data-vid]').forEach(b=>b.onclick=()=>location.hash=`course/${rid}/v/${b.dataset.vid}`);
      $$('[data-prio]').forEach(b=>b.onclick=async e=>{
        e.stopPropagation();
        await ctx.api(`custom-routes/${encR}/process`,{action:'prioritize',video_id:b.dataset.prio});
        ctx.toast('Moved lecture to front of processing queue.');
      });
      $('#c-reset').onclick=async e=>{
        if(!e.target.dataset.s){e.target.dataset.s=1;e.target.textContent='Reset watch & quiz progress?';setTimeout(()=>{if(e.target.isConnected&&e.target.dataset.s){delete e.target.dataset.s;e.target.textContent='Reset progress'}},4000);return}
        await ctx.api(`custom-routes/${encR}/reset-progress`,{});
        await ctx.refreshState();
        ctx.toast('Course progress reset.');
        draw();
      };
      $('#c-del').onclick=async e=>{
        if(!e.target.dataset.s){e.target.dataset.s=1;e.target.textContent='Delete route & local notes?';setTimeout(()=>{if(e.target.isConnected&&e.target.dataset.s){delete e.target.dataset.s;e.target.textContent='Delete route'}},4000);return}
        await ctx.api(`custom-routes/${encR}/delete`,{});
        await ctx.refreshState();
        ctx.toast('Course route deleted.');
        location.hash='';
      };
      if(!es){
        es=new EventSource(`/api/custom-routes/${encR}/events`);
        es.onmessage=x=>{
          if(!alive)return;
          const ev=JSON.parse(x.data);
          if(ev.t==='queue')renderQueueBanner(ev.state,lastData?.videos);
          else if(ev.t==='progress'){
            const sp=$(`[data-vst="${ev.video_id}"]`);
            if(sp)sp.innerHTML=statusBadge(ev.stage);
            renderQueueBanner({active:{rid,vid:ev.video_id,stage:ev.stage,detail:ev.detail,frac:ev.frac},queued_count:1,paused:false},lastData?.videos);
          }else if(ev.t==='video_done'||ev.t==='video_error'){
            draw();
          }
        };
      }
      scrollTo(0,0);
    };
    draw();
    return{leave(){alive=false;es?.close();es=null}};
  }

  /* ---- 4b. Ask-the-Course Modal (course-wide RAG across all processed lectures) ---- */
  function openAskCourseModal(rid,route,videos){
    const encR=encodeURIComponent(rid);
    let busy=false,msgs=[];
    openModal(`Ask the Course — ${route.title}`,`<div class="col">
      <p class="sm">Searches across all processed lectures in this playlist. Click any <code>[V# MM:SS]</code> citation to jump straight to that lecture and timestamp.</p>
      <div class="row" style="gap:6px">
        <button type="button" class="sm chip-btn" data-cq="What are the core themes and progression across this course?">Course progression</button>
        <button type="button" class="sm chip-btn" data-cq="Compare the key concepts taught so far across the lectures.">Compare key concepts</button>
      </div>
      <div id="cq-log" class="chat-log" style="max-height:46vh"></div>
      <form id="cq-form" class="row"><input type="text" id="cq-in" style="flex:1" placeholder="Ask anything across the playlist…"><button type="submit" class="go" id="cq-go">Ask</button></form>
    </div>`,bg=>{
      const bindCites=()=>{
        $$('[data-seek]',$('#cq-log',bg)).forEach(b=>b.onclick=()=>{
          const vi=b.dataset.citeV!=null?+b.dataset.citeV:0;
          const target=videos[vi]||videos[0];
          if(!target)return;
          closeModal();
          location.hash=`course/${rid}/v/${target.id}?t=${Math.floor(+b.dataset.seek||0)}`;
        });
      };
      const draw=()=>{
        $('#cq-log',bg).innerHTML=msgs.length?msgs.map(m=>`<div class="chat-msg ${m.role}"><div class="sm"><b>${m.role==='user'?'You':'Course Tutor'}</b></div><div>${m.role==='user'?ctx.esc(m.content):renderAnswerMd(m.content)}</div></div>`).join(''):'<p class="sm">Ask a question to search across all processed lectures.</p>';
        bindCites();
        const lg=$('#cq-log',bg);lg.scrollTop=lg.scrollHeight;
      };
      const ask=async q=>{
        if(busy||!q.trim())return;
        busy=true;$('#cq-go',bg).disabled=true;
        msgs.push({role:'user',content:q},{role:'assistant',content:'Thinking…'});
        draw();
        let acc='';
        try{
          await streamPost(`custom-routes/${encR}/ask`,{question:q,scope:'course'},ev=>{
            if(ev.t==='delta'){acc+=ev.text;msgs[msgs.length-1].content=acc;draw()}
            else if(ev.t==='error'){msgs[msgs.length-1].content='Error: '+ev.error;draw()}
          });
        }catch(err){msgs[msgs.length-1].content='Error: '+err.message;draw()}
        busy=false;$('#cq-go',bg).disabled=false;
      };
      $('#cq-form',bg).onsubmit=e=>{e.preventDefault();const inp=$('#cq-in',bg);const q=inp.value;inp.value='';ask(q)};
      $$('[data-cq]',bg).forEach(b=>b.onclick=()=>ask(b.dataset.cq));
      draw();
    });
  }

  /* ---- 5. Interactive Video Dojo (#course/<rid>/v/<vid>) ---- */
  function videoDojo(rid,vid,startOverride=null){
    let alive=true,player=null,pollTimer=null,es=null,lastTickS=null,lastDur=0,curTime=0,vp=null,meta=null,routeData=null,vdata=null,selectedConcept=null,chatScope='up_to_now',chatBusy=false,activeCp=null,dismissedCps=new Set();
    const encR=encodeURIComponent(rid),encV=encodeURIComponent(vid);

    function flushProgress(extra={}){
      const payload={current_s:curTime,duration_s:lastDur||meta?.duration_s||0,...extra};
      fetch(`/api/custom-routes/${encR}/video/${encV}/progress`,{
        method:'POST',
        headers:{'X-Lab':'1','Content-Type':'application/json'},
        body:JSON.stringify(payload),
        keepalive:true,
      }).catch(()=>{});
    }

    async function saveHeartbeat(interval=null,extra={}){
      try{
        const rate=player&&typeof player.getPlaybackRate==='function'?player.getPlaybackRate():undefined;
        const r=await ctx.api(`custom-routes/${encR}/video/${encV}/progress`,{
          current_s:curTime,
          interval,
          duration_s:lastDur||meta?.duration_s||0,
          playback_rate:rate,
          ...extra,
        });
        vp=r.progress;
        syncProgressHeader();
      }catch(_){}
    }

    function syncProgressHeader(){
      const el=$('#v-pct');
      if(el&&vp){
        const pct=vp.completed?100:Math.round(100*(vp.watch_pct||0));
        el.textContent=`${pct}% watched`;
      }
      const btn=$('#v-done');
      if(btn&&vp)btn.textContent=vp.completed?'Watched ✓':'Mark watched';
    }

    function seekTo(sec){
      const t=Math.max(0,Number(sec)||0);
      curTime=t;lastTickS=t;
      if(player&&typeof player.seekTo==='function'){
        player.seekTo(t,true);
        if(typeof player.playVideo==='function')player.playVideo();
      }
      const ct=$('#v-cur');if(ct)ct.textContent=fmtTs(t);
    }

    const mount=async()=>{
      try{
        [routeData,vdata]=await Promise.all([
          ctx.api(`custom-routes/${encR}`),
          ctx.api(`custom-routes/${encR}/video/${encV}`),
        ]);
      }catch(e){
        if(!alive)return;
        ctx.app.innerHTML=`<header class="top"><a href="#course/${rid}">← Course</a><h2>Lesson error</h2></header><main class="home one"><p class="bad">${ctx.esc(e.message)}</p></main>`;
        return;
      }
      if(!alive)return;
      meta=vdata.meta;vp=vdata.progress;
      curTime=startOverride!=null?Math.max(0,startOverride):(vp.resume_s||0);lastDur=meta.duration_s||0;
      const V=routeData.videos||[],idx=V.findIndex(x=>x.id===vid);
      const prevV=idx>0?V[idx-1]:null,nextV=idx>=0&&idx<V.length-1?V[idx+1]:null;
      document.title=`${meta.title} · ${routeData.route.title}`;

      ctx.app.innerHTML=`<header class="top">
        <a href="#course/${rid}">← ${ctx.esc(routeData.route.title)}</a>
        <h2>${idx+1}. ${ctx.esc(meta.title)}</h2>
        <span id="v-st">${statusBadge(meta.status)}</span>
        <span class="sm num" id="v-pct"></span>
        <button id="v-done" class="sm"></button>
        <button id="th">Light / dark</button>
      </header>
      <div class="vlab">
        <section class="vleft">
          <div class="vframe"><div id="yt-player"></div><div id="yt-fallback" class="vfallback" hidden></div></div>
          <div id="v-timeline" class="vtimeline" hidden></div>
          <div id="v-cp-inline" hidden></div>
          <div id="v-proc" class="queue-box" hidden></div>
          <div class="vcontrols row sb">
            <div class="row">
              <span class="badge num" id="v-cur">${fmtTs(curTime)}</span>
              <button type="button" id="v-bm">+ Bookmark</button>
              <label class="sm row" style="gap:5px;cursor:pointer" title="Automatically pause video when reaching an unanswered concept checkpoint"><input type="checkbox" id="v-autopause" ${vp.auto_pause_checkpoints!==false?'checked':''}> Auto-pause checkpoints</label>
              <button type="button" class="sm" id="v-reproc" title="Download & re-process this lecture from scratch">${meta.status==='ready'?'Re-process':'Process now'}</button>
              ${meta.has_transcript?`<button type="button" class="sm" id="v-resynth" title="Regenerate chapters, concepts, and quiz from cached transcript &amp; visuals (zero re-download)">Re-synthesize notes</button>`:''}
            </div>
            <div class="row">
              ${prevV?`<button type="button" id="v-prev">← Prev</button>`:''}
              ${nextV?`<button type="button" class="go" id="v-next">Next lesson →</button>`:''}
            </div>
          </div>
          <div class="vmeta-box" id="v-summary"></div>
        </section>
        <section class="vright">
          <div class="tabs" role="tablist">
            <button role="tab" data-t="ask" aria-selected="true">Ask the Video</button>
            <button role="tab" data-t="quiz">Quiz <span id="v-qbadge" class="sm"></span></button>
            <button role="tab" data-t="outline">Chapters &amp; Visuals</button>
            <button role="tab" data-t="transcript">Transcript</button>
            <button role="tab" data-t="notes">Notes</button>
          </div>
          <div class="pane chat-pane" id="vp-ask"></div>
          <div class="pane" id="vp-quiz" hidden></div>
          <div class="pane" id="vp-outline" hidden></div>
          <div class="pane" id="vp-transcript" hidden></div>
          <div class="pane" id="vp-notes" hidden></div>
        </section>
      </div>`;

      $('#th').onclick=ctx.theme;
      syncProgressHeader();
      if($('#v-prev'))$('#v-prev').onclick=()=>location.hash=`course/${rid}/v/${prevV.id}`;
      if($('#v-next'))$('#v-next').onclick=()=>location.hash=`course/${rid}/v/${nextV.id}`;
      $('#v-done').onclick=async()=>{
        await saveHeartbeat(null,{completed:!vp.completed});
        ctx.toast(vp.completed?'Marked as watched.':'Marked as unwatched.');
      };
      $('#v-autopause').onchange=async e=>{
        await saveHeartbeat(null,{auto_pause_checkpoints:e.target.checked});
      };
      $('#v-reproc').onclick=async()=>{
        const act=meta.status==='ready'?'reprocess':'prioritize';
        await ctx.api(`custom-routes/${encR}/process`,{action:act,video_id:vid});
        ctx.toast(act==='reprocess'?'Queued full re-processing for this lecture.':'Prioritized this lecture in processing queue.');
      };
      if($('#v-resynth'))$('#v-resynth').onclick=async()=>{
        await ctx.api(`custom-routes/${encR}/process`,{action:'resynthesize',video_id:vid});
        ctx.toast('Re-synthesizing notes & quiz from cached transcript/visuals (no video download)…');
      };

      const showTab=t=>{
        $$('[role=tab]').forEach(b=>b.setAttribute('aria-selected',b.dataset.t===t));
        for(const x of['ask','quiz','outline','transcript','notes'])$('#vp-'+x).hidden=x!==t;
      };
      $$('[role=tab]').forEach(b=>b.onclick=()=>showTab(b.dataset.t));

      const renderTimeline=()=>{
        const el=$('#v-timeline');if(!el)return;
        const dur=lastDur||meta.duration_s||0;
        const chs=vdata.study_guide?.chapters||meta.yt_chapters||[];
        const cps=vdata.study_guide?.checkpoints||[];
        if(dur<=0||(!chs.length&&!cps.length)){el.hidden=true;return}
        el.hidden=false;
        const pct=t=>Math.max(0,Math.min(100,(100*(t||0))/dur));
        const ranges=(vp.watched_ranges||[]).map(([a,b])=>`<i class="tl-w" style="left:${pct(a)}%;width:${Math.max(0.4,pct(b)-pct(a))}%"></i>`).join('');
        const segs=chs.map((c,i)=>{
          const st=c.start_s??c.start_time??0,en=c.end_s??c.end_time??(chs[i+1]?.start_s??dur);
          return`<button type="button" class="tl-seg" style="left:${pct(st)}%;width:${Math.max(1,pct(en)-pct(st))}%" data-seek="${st}" title="${ctx.esc(c.title)} (${fmtTs(st)})"></button>`;
        }).join('');
        const dots=cps.map((cp,i)=>{
          const ans=(vp.checkpoints||{})[cp.id];
          const cls=ans?(ans.correct?'ok':'no'):'todo';
          return`<button type="button" class="tl-dot ${cls}" style="left:${pct(cp.trigger_s)}%" data-cp="${ctx.esc(cp.id)}" title="Checkpoint ${i+1}: ${ctx.esc(cp.concept||cp.prompt.slice(0,48))} (${fmtTs(cp.trigger_s)})"></button>`;
        }).join('');
        el.innerHTML=`<div class="tl-track">${ranges}${segs}<span class="tl-playhead" id="tl-ph" style="left:${pct(curTime)}%"></span>${dots}</div>
          <div class="row sb sm" style="margin-top:4px"><span>${chs.length?`${chs.length} chapters`:''}${chs.length&&cps.length?' · ':''}${cps.length?`${cps.length} pause-and-check points`:''}</span><span>Click bar to seek · dots open checkpoints</span></div>`;
        $$('[data-seek]',el).forEach(b=>b.onclick=()=>seekTo(+b.dataset.seek));
        $$('[data-cp]',el).forEach(b=>b.onclick=()=>{
          const cp=cps.find(x=>x.id===b.dataset.cp);
          if(cp){activeCp=cp;renderInlineCheckpoint()}
        });
      };

      const renderInlineCheckpoint=()=>{
        const box=$('#v-cp-inline');if(!box)return;
        if(!activeCp){box.hidden=true;box.innerHTML='';return}
        const cp=activeCp,ans=(vp.checkpoints||{})[cp.id];
        box.hidden=false;
        box.innerHTML=`<div class="check" style="margin:0;max-width:none">
          <div class="row sb"><div class="sm"><b>Pause &amp; check</b> · ${ctx.esc(cp.concept||'Checkpoint')} (${fmtTs(cp.trigger_s)})</div><button type="button" class="sm" id="cp-close">Dismiss</button></div>
          <div style="margin-top:6px"><b>${ctx.inl(cp.prompt)}</b></div>
          <div class="opts">${(cp.options||[]).map((o,j)=>{
            const cls=!ans?'':j===cp.answer_idx?'ok':j===ans.selected_idx?'no':'';
            return`<button type="button" data-cp-opt="${j}" class="${cls}">${ctx.inl(o)}</button>`;
          }).join('')}</div>
          ${ans?`<p class="sm" style="margin-top:8px"><b class="${ans.correct?'good':'bad'}">${ans.correct?'Spot on.':'Not quite.'}</b> ${ctx.inl(cp.explanation||'')}</p>`:''}
          <div class="row" style="margin-top:8px">
            <button type="button" class="go sm" id="cp-resume">Continue video ▶</button>
            <button type="button" class="sm" id="cp-rewatch">Re-watch ${fmtTs(cp.review_s||0)}</button>
            <button type="button" class="sm" id="cp-ask">Ask tutor why</button>
          </div>
        </div>`;
        $('#cp-close',box).onclick=()=>{dismissedCps.add(cp.id);activeCp=null;renderInlineCheckpoint()};
        $('#cp-resume',box).onclick=()=>{dismissedCps.add(cp.id);activeCp=null;renderInlineCheckpoint();try{player?.playVideo?.()}catch(_){}};
        $('#cp-rewatch',box).onclick=()=>{dismissedCps.add(cp.id);activeCp=null;renderInlineCheckpoint();seekTo(cp.review_s||0)};
        $('#cp-ask',box).onclick=()=>{showTab('ask');sendQuestion(`Explain the answer to this checkpoint question: "${cp.prompt}"`)};
        $$('[data-cp-opt]',box).forEach(b=>b.onclick=async()=>{
          try{
            const r=await ctx.api(`custom-routes/${encR}/video/${encV}/checkpoint`,{checkpoint_id:cp.id,selected_idx:+b.dataset.cpOpt});
            vp=r.progress;
            renderInlineCheckpoint();renderTimeline();renderQuiz();
          }catch(err){ctx.toast(err.message)}
        });
      };

      const renderQuiz=()=>{
        const g=vdata.study_guide;
        const cps=g?.checkpoints||[];
        const mcqs=g?.quiz?.mcq||[];
        const frees=g?.quiz?.free_response||[];
        const qb=$('#v-qbadge');
        if(qb){
          const bp=vp.quiz?.best_pct;
          qb.textContent=bp!=null?`(${bp}%)`:(mcqs.length||cps.length?`(${mcqs.length+frees.length})`:'');
        }
        if(!cps.length&&!mcqs.length&&!frees.length){
          $('#vp-quiz').innerHTML='<p class="sm">No checkpoints or quiz generated yet. Process this lecture locally to create concept-boundary Pause &amp; Check prompts and an end-of-video Mastery Quiz.</p>';
          return;
        }
        const cpDone=cps.filter(c=>vp.checkpoints?.[c.id]?.correct).length;
        const qBest=vp.quiz?.best_pct;
        const mcqAns=vp.quiz?.mcq||{};
        const freeAns=vp.quiz?.free||{};

        const cpHtml=cps.length?`<section class="col" style="margin-bottom:18px">
          <div class="row sb"><h3>In-video checkpoints</h3><span class="sm num">${cpDone}/${cps.length} correct</span></div>
          ${cps.map((cp,i)=>{
            const a=vp.checkpoints?.[cp.id];
            return`<div class="bm-card">
              <div class="row sb sm"><b>#${i+1} · ${ctx.esc(cp.concept||'Checkpoint')}</b><button type="button" class="ts-pill" data-seek="${cp.review_s||cp.trigger_s}">${fmtTs(cp.trigger_s)}</button></div>
              <div style="margin-top:6px">${ctx.inl(cp.prompt)}</div>
              <div class="check-opts">${(cp.options||[]).map((o,j)=>{
                const cls=!a?'':j===cp.answer_idx?'ok':j===a.selected_idx?'no':'';
                return`<button type="button" data-qcp="${ctx.esc(cp.id)}" data-opt="${j}" class="${cls}">${ctx.inl(o)}</button>`;
              }).join('')}</div>
              ${a?`<p class="sm" style="margin-top:6px"><b class="${a.correct?'good':'bad'}">${a.correct?'Correct.':'Not quite.'}</b> ${ctx.inl(cp.explanation||'')} <button type="button" class="link-btn" data-seek="${cp.review_s||0}">Re-watch ${fmtTs(cp.review_s||0)}</button></p>`:''}
            </div>`;
          }).join('')}
        </section>`:'';

        const mcqHtml=mcqs.length?`<section class="col" style="margin-bottom:18px">
          <div class="row sb"><h3>End-of-video mastery quiz</h3><span class="sm num">${qBest!=null?`Best score: ${qBest}%`:`${mcqs.length} questions`}</span></div>
          ${mcqs.map((q,i)=>{
            const a=mcqAns[q.id];
            return`<div class="bm-card">
              <div class="row sb sm"><b>Q${i+1}${q.concept?` · ${ctx.esc(q.concept)}`:''}</b><button type="button" class="ts-pill" data-seek="${q.review_s||0}">Review ${fmtTs(q.review_s||0)}</button></div>
              <div style="margin-top:6px">${ctx.inl(q.prompt)}</div>
              <div class="check-opts">${(q.options||[]).map((o,j)=>{
                const cls=!a?'':j===q.answer_idx?'ok':j===a.selected_idx?'no':'';
                return`<button type="button" data-mcq="${ctx.esc(q.id)}" data-opt="${j}" class="${cls}">${ctx.inl(o)}</button>`;
              }).join('')}</div>
              ${a?`<p class="sm" style="margin-top:6px"><b class="${a.correct?'good':'bad'}">${a.correct?'Correct.':'Needs review.'}</b> ${ctx.inl(q.explanation||'')} <button type="button" class="link-btn" data-seek="${q.review_s||0}">Jump to ${fmtTs(q.review_s||0)}</button></p>`:''}
            </div>`;
          }).join('')}
        </section>`:'';

        const freeHtml=frees.length?`<section class="col" style="margin-bottom:18px">
          <h3>Explain it back (Feynman check · Local LLM graded)</h3>
          ${frees.map((f,i)=>{
            const gRes=freeAns[f.id];
            return`<div class="bm-card col" style="gap:8px">
              <div class="row sb sm"><b>F${i+1}${f.concept?` · ${ctx.esc(f.concept)}`:''}</b><button type="button" class="ts-pill" data-seek="${f.review_s||0}">Review ${fmtTs(f.review_s||0)}</button></div>
              <div>${ctx.inl(f.prompt)}</div>
              <textarea rows="3" data-fr-in="${ctx.esc(f.id)}" placeholder="Explain this concept in your own words (2–4 sentences)…">${ctx.esc(gRes?.answer||'')}</textarea>
              <div class="row sb">
                <button type="button" class="go sm" data-fr-go="${ctx.esc(f.id)}">Grade with local LLM</button>
                ${gRes?`<span class="badge ${gRes.score_0_100>=75?'ok':gRes.score_0_100>=50?'warn':'bad'}">${gRes.score_0_100}/100 · ${ctx.esc(gRes.verdict||'Graded')}</span>`:''}
              </div>
              ${gRes?`<div class="feyn-res">
                <p class="sm">${ctx.inl(gRes.feedback||'')}</p>
                ${(gRes.strengths||[]).length?`<p class="sm good" style="margin-top:4px"><b>Nailed:</b> ${gRes.strengths.map(x=>ctx.esc(x)).join('; ')}</p>`:''}
                ${(gRes.missing||[]).length?`<p class="sm bad" style="margin-top:4px"><b>Revisit:</b> ${gRes.missing.map(x=>ctx.esc(x)).join('; ')}</p>`:''}
                ${f.model_answer?`<details style="margin-top:6px"><summary class="sm">Reference explanation</summary><p class="sm" style="margin-top:4px">${ctx.inl(f.model_answer)}</p></details>`:''}
              </div>`:''}
            </div>`;
          }).join('')}
        </section>`:'';

        $('#vp-quiz').innerHTML=`${cpHtml}${mcqHtml}${freeHtml}
          <div class="row sb" style="padding-top:8px;border-top:1px solid var(--rule)">
            <span class="sm">Want more practice on this lecture?</span>
            <button type="button" id="q-gen" class="sm">+ Generate extra practice questions</button>
          </div>`;

        $$('[data-seek]',$('#vp-quiz')).forEach(b=>b.onclick=()=>seekTo(+b.dataset.seek));
        $$('[data-qcp]',$('#vp-quiz')).forEach(b=>b.onclick=async()=>{
          try{
            const r=await ctx.api(`custom-routes/${encR}/video/${encV}/checkpoint`,{checkpoint_id:b.dataset.qcp,selected_idx:+b.dataset.opt});
            vp=r.progress;renderQuiz();renderTimeline();if(activeCp?.id===b.dataset.qcp)renderInlineCheckpoint();
          }catch(err){ctx.toast(err.message)}
        });
        $$('[data-mcq]',$('#vp-quiz')).forEach(b=>b.onclick=async()=>{
          try{
            const r=await ctx.api(`custom-routes/${encR}/video/${encV}/quiz`,{mcq_answers:{[b.dataset.mcq]:+b.dataset.opt}});
            vp=r.progress;renderQuiz();
          }catch(err){ctx.toast(err.message)}
        });
        $$('[data-fr-go]',$('#vp-quiz')).forEach(b=>b.onclick=async()=>{
          const fid=b.dataset.frGo,inp=$(`[data-fr-in="${fid}"]`,$('#vp-quiz'));
          const ans=inp?.value?.trim()||'';
          if(ans.length<8)return ctx.toast('Write a couple of sentences first.');
          b.disabled=true;b.textContent='Grading…';
          try{
            const r=await ctx.api(`custom-routes/${encR}/video/${encV}/quiz`,{free_question_id:fid,answer:ans});
            vp=r.progress;renderQuiz();
          }catch(err){b.disabled=false;b.textContent='Grade with local LLM';ctx.toast(err.message)}
        });
        if($('#q-gen',$('#vp-quiz')))$('#q-gen',$('#vp-quiz')).onclick=async e=>{
          const btn=e.target;btn.disabled=true;btn.textContent='Generating…';
          const missed=mcqs.filter(q=>mcqAns[q.id]&&!mcqAns[q.id].correct).map(q=>q.concept).filter(Boolean);
          try{
            const r=await ctx.api(`custom-routes/${encR}/video/${encV}/quiz-generate`,{focus_concepts:missed,count:3});
            vdata.study_guide=r.study_guide;
            renderQuiz();ctx.toast(`Added ${r.added.length} fresh practice questions!`);
          }catch(err){btn.disabled=false;btn.textContent='+ Generate extra practice questions';ctx.toast(err.message)}
        };
      };

      const checkTriggeredCheckpoint=()=>{
        const cps=vdata.study_guide?.checkpoints||[];
        if(!cps.length)return;
        for(const cp of cps){
          if(vp.checkpoints?.[cp.id]||dismissedCps.has(cp.id))continue;
          if(curTime>=cp.trigger_s&&curTime<=cp.trigger_s+8){
            activeCp=cp;
            if(vp.auto_pause_checkpoints!==false){
              try{player?.pauseVideo?.()}catch(_){}
            }
            renderInlineCheckpoint();
            return;
          }
        }
      };

      const renderProcBanner=(stage,detail,frac)=>{
        const box=$('#v-proc');if(!box)return;
        if(!stage||stage==='ready'||stage==='skipped_non_instructional'){box.hidden=true;return}
        if(stage==='pending'){
          box.hidden=false;
          box.innerHTML=`<div class="row sb"><span class="sm">This lecture is queued for local multimodal processing (audio + slides + chapters + quiz).</span><button type="button" class="go sm" id="vp-go">Process this lecture now</button></div>`;
          $('#vp-go',box).onclick=async()=>{await ctx.api(`custom-routes/${encR}/process`,{action:'prioritize',video_id:vid})};
          return;
        }
        if(stage==='failed'){
          box.hidden=false;
          box.innerHTML=`<div class="row sb"><span class="bad sm">Processing failed: ${ctx.esc(meta.error||detail||'Unknown error')}</span><button type="button" class="sm" id="vp-retry">Retry</button></div>`;
          $('#vp-retry',box).onclick=async()=>{await ctx.api(`custom-routes/${encR}/process`,{action:'reprocess',video_id:vid})};
          return;
        }
        box.hidden=false;
        const pct=frac!=null?Math.round(100*frac):null;
        box.innerHTML=`<div class="row sb"><b class="sm">${ctx.esc(stage)}: ${ctx.esc(detail||'Working…')}</b>${pct!=null?`<span class="sm num">${pct}%</span>`:''}</div><div class="prog ${pct==null?'busy':''}" style="margin-top:6px"><i style="${pct!=null?`width:${pct}%`:''}"></i></div>`;
      };

      const renderSummary=()=>{
        const g=vdata.study_guide;
        const concepts=g?.concepts||[];
        const sel=selectedConcept!=null?concepts[selectedConcept]:null;
        $('#v-summary').innerHTML=`<h3>${ctx.esc(meta.title)}</h3>
          <p class="sm">${ctx.esc(meta.channel||routeData.route.channel||'')} · Duration ${fmtTs(meta.duration_s)}${meta.transcript_source?` · Transcript: ${ctx.esc(meta.transcript_source)}`:''}${meta.keyframes_count?` · ${meta.keyframes_count} visual slides analyzed`:''} · <a href="${ctx.esc(meta.url)}" target="_blank" rel="noopener">YouTube ↗</a></p>
          ${g?.tldr?`<p style="margin-top:8px">${ctx.inl(g.tldr)}</p>`:'<p class="sm" style="margin-top:8px">Watch progress, exact resume, and bookmarks are active. Process this lecture locally to unlock main concepts, chapters, slide notes, and synced transcript.</p>'}
          ${(g?.learning_objectives||[]).length?`<details style="margin-top:8px"><summary class="sm"><b>Learning objectives (${g.learning_objectives.length})</b></summary><ul class="sm" style="margin:6px 0 0;padding-left:18px">${g.learning_objectives.map(o=>`<li>${ctx.inl(o)}</li>`).join('')}</ul></details>`:''}
          ${concepts.length?`<div style="margin-top:10px"><div class="sm" style="margin-bottom:4px"><b>Main concepts</b> (click to inspect &amp; jump):</div><div class="row" style="gap:6px">${concepts.map((c,i)=>`<button type="button" class="concept-chip ${selectedConcept===i?'on':''}" data-ci="${i}">${ctx.esc(c.name)}</button>`).join('')}</div>${sel?`<div class="concept-card"><div class="row sb"><b>${ctx.esc(sel.name)}</b><div class="row" style="gap:4px">${(sel.timestamps||[sel.first_seen_s]).map(ts=>`<button type="button" class="ts-pill" data-seek="${ts}">${fmtTs(ts)}</button>`).join('')}<button type="button" class="sm" id="ask-concept">Ask deeper →</button></div></div><p class="sm" style="margin-top:6px">${ctx.inl(sel.summary||'')}</p>${sel.formula_or_code?`<pre class="src" style="margin-top:6px">${ctx.esc(sel.formula_or_code)}</pre>`:''}</div>`:''}</div>`:''}`;
        $$('[data-ci]',$('#v-summary')).forEach(b=>b.onclick=()=>{const i=+b.dataset.ci;selectedConcept=selectedConcept===i?null:i;renderSummary()});
        $$('[data-seek]',$('#v-summary')).forEach(b=>b.onclick=()=>seekTo(+b.dataset.seek));
        if($('#ask-concept',$('#v-summary')))$('#ask-concept',$('#v-summary')).onclick=()=>{showTab('ask');sendQuestion(`Explain "${sel.name}" clearly using the lecture's examples and intuition.`)};
      };

      const renderNotes=()=>{
        const bms=vp.bookmarks||[];
        $('#vp-notes').innerHTML=`<form id="bm-form" class="col" style="margin-bottom:16px">
          <div class="row sb"><b class="sm">Add note at <span class="num" id="bm-ts">${fmtTs(curTime)}</span></b></div>
          <textarea id="bm-txt" rows="3" placeholder="Jot down a takeaway, equation, or question anchored to this moment…"></textarea>
          <div class="row"><button type="submit" class="go">Save bookmark</button></div>
        </form>
        <div class="col">${bms.length?bms.map(b=>`<div class="bm-card">
          <div class="row sb"><button type="button" class="ts-pill" data-seek="${b.t_s}">${fmtTs(b.t_s)}</button><button type="button" class="sm" data-del-bm="${ctx.esc(b.id)}">Delete</button></div>
          <div style="margin-top:6px">${ctx.md(b.text)}</div>
        </div>`).join(''):'<p class="sm">No bookmarks yet. Click <b>+ Bookmark timestamp</b> while watching to save notes anchored to exact seconds.</p>'}</div>`;

        $('#bm-form').onsubmit=async e=>{
          e.preventDefault();
          const txt=$('#bm-txt').value.trim();
          if(!txt)return;
          try{
            const r=await ctx.api(`custom-routes/${encR}/video/${encV}/bookmarks`,{op:'add',t_s:curTime,text:txt});
            vp.bookmarks=r.bookmarks;
            renderNotes();
            ctx.toast(`Saved bookmark at ${fmtTs(curTime)}.`);
          }catch(err){ctx.toast(err.message)}
        };
        $$('[data-seek]',$('#vp-notes')).forEach(b=>b.onclick=()=>seekTo(+b.dataset.seek));
        $$('[data-del-bm]',$('#vp-notes')).forEach(b=>b.onclick=async()=>{
          const r=await ctx.api(`custom-routes/${encR}/video/${encV}/bookmarks`,{op:'delete',bookmark_id:b.dataset.delBm});
          vp.bookmarks=r.bookmarks;renderNotes();
        });
      };

      const renderOutline=()=>{
        const chs=vdata.study_guide?.chapters||meta.yt_chapters||[];
        const vis=(vdata.visuals||[]).filter(v=>v.kind!=='speaker_only'&&(v.description||v.ocr_text||v.code_or_math));
        const chHtml=chs.length?`<div class="col">${chs.map((c,i)=>`<div class="bm-card">
          <div class="row sb"><b>${i+1}. ${ctx.esc(c.title)}</b><button type="button" class="ts-pill" data-seek="${c.start_s||c.start_time||0}">${fmtTs(c.start_s||c.start_time||0)}</button></div>
          ${c.summary?`<p class="sm" style="margin-top:5px">${ctx.inl(c.summary)}</p>`:''}
          ${(c.visual_highlights||[]).length?`<ul class="sm" style="margin:6px 0 0;padding-left:18px">${c.visual_highlights.map(h=>`<li>${ctx.inl(h)}</li>`).join('')}</ul>`:''}
        </div>`).join('')}</div>`:'<p class="sm">No processed chapters yet. Click <b>Process now</b> to extract chapters, slide/code visual notes, and transcript locally.</p>';

        const visHtml=vis.length?`<details style="margin-top:16px"><summary class="sm"><b>Extracted visual slides, code &amp; diagrams (${vis.length})</b></summary><div class="col" style="margin-top:8px">${vis.map(v=>`<div class="bm-card">
          <div class="row sb"><div><span class="badge info">${ctx.esc(v.kind)}</span> ${v.title?`<b>${ctx.esc(v.title)}</b>`:''}</div><button type="button" class="ts-pill" data-seek="${v.t_s}">${fmtTs(v.t_s)}</button></div>
          ${v.thumb_file?`<img class="slide-thumb" src="/api/custom-routes/${encR}/thumb/${encV}/${encodeURIComponent(v.thumb_file)}" alt="Slide at ${fmtTs(v.t_s)}" loading="lazy">`:''}
          ${v.description?`<p class="sm" style="margin-top:5px">${ctx.esc(v.description)}</p>`:''}
          ${v.code_or_math?`<pre class="src" style="margin-top:6px">${ctx.esc(v.code_or_math)}</pre>`:''}
          ${v.ocr_text?`<details style="margin-top:4px"><summary class="sm">OCR slide text</summary><pre class="con">${ctx.esc(v.ocr_text)}</pre></details>`:''}
        </div>`).join('')}</div></details>`:'';

        $('#vp-outline').innerHTML=chHtml+visHtml;
        $$('[data-seek]',$('#vp-outline')).forEach(b=>b.onclick=()=>seekTo(+b.dataset.seek));
      };

      const renderTranscript=()=>{
        const tr=vdata.transcript||[];
        if(!tr.length){
          $('#vp-transcript').innerHTML='<p class="sm">No transcript stored yet. Process this lecture to generate a searchable, click-to-seek timestamped transcript.</p>';
          return;
        }
        $('#vp-transcript').innerHTML=`<div class="row" style="margin-bottom:10px"><input type="text" id="tr-q" placeholder="Search transcript…"><span class="sm num" id="tr-cnt">${tr.length} lines</span></div><div class="col" id="tr-list" style="gap:4px"></div>`;
        const drawList=q=>{
          const ql=(q||'').trim().toLowerCase();
          const filt=ql?tr.filter(s=>(s.text||'').toLowerCase().includes(ql)):tr;
          $('#tr-cnt').textContent=`${filt.length} / ${tr.length}`;
          $('#tr-list').innerHTML=filt.map(s=>`<button type="button" class="tr-line" data-st="${s.start_s}" data-en="${s.end_s}"><span class="ts-pill">${fmtTs(s.start_s)}</span><span>${ctx.esc(s.text)}</span></button>`).join('');
          $$('.tr-line',$('#tr-list')).forEach(b=>b.onclick=()=>seekTo(+b.dataset.st));
        };
        drawList('');
        $('#tr-q').oninput=e=>drawList(e.target.value);
      };

      const syncActiveTranscriptLine=()=>{
        const list=$('#tr-list');if(!list||$('#vp-transcript')?.hidden)return;
        $$('.tr-line',list).forEach(el=>{
          const st=+el.dataset.st,en=+el.dataset.en;
          const on=curTime>=st&&curTime<=Math.max(en,st+2);
          el.classList.toggle('now',on);
        });
      };

      const renderChat=()=>{
        const hist=vdata.chat||[];
        const scopeBtn=(id,lbl)=>`<button type="button" data-sc="${id}" aria-pressed="${chatScope===id}">${lbl}</button>`;
        $('#vp-ask').innerHTML=`<div class="chat-top row sb">
          <div class="seg" aria-label="Q&A Scope">${scopeBtn('up_to_now','Up to now')}${scopeBtn('video','Full video')}${scopeBtn('course','Whole course')}</div>
          ${hist.length?`<button type="button" class="sm" id="chat-clr">Clear</button>`:''}
        </div>
        <div class="row" style="gap:6px;margin:8px 0">
          <button type="button" class="sm chip-btn" data-qq="What are the main concepts in this video?">Main concepts?</button>
          <button type="button" class="sm chip-btn" data-qq="Summarize everything covered up to where I am paused.">Summarize so far</button>
          <button type="button" class="sm chip-btn" data-qq="Explain what is being shown on screen right now.">Explain current slide</button>
          <button type="button" class="sm chip-btn" data-qq="Give me a concrete example of what was just explained.">Concrete example</button>
        </div>
        <div class="chat-log" id="chat-log">${hist.length?hist.map((m,i)=>`<div class="chat-msg ${m.role}">
          <div class="row sb sm"><b>${m.role==='user'?'You':'Video Tutor'}</b><span class="num">${m.t_s!=null?`at ${fmtTs(m.t_s)}`:''}${m.role==='assistant'?` · <button type="button" class="link-btn" data-pin="${i}">Pin to notes</button>`:''}</span></div>
          <div style="margin-top:4px">${m.role==='user'?ctx.esc(m.content):renderAnswerMd(m.content)}</div>
        </div>`).join(''):`<p class="sm">Ask anything about this lecture. Answers know your current playback time (both speech and slides on screen) and cite clickable <code>[MM:SS]</code> timestamps.</p>`}</div>
        <form id="chat-form" class="row chat-form">
          <input type="text" id="chat-in" style="flex:1" placeholder="Ask about what's happening at ${fmtTs(curTime)}…" ${chatBusy?'disabled':''}>
          <button type="submit" class="go" id="chat-go" ${chatBusy?'disabled':''}>${chatBusy?'…':'Ask'}</button>
        </form>`;

        $$('[data-sc]',$('#vp-ask')).forEach(b=>b.onclick=()=>{chatScope=b.dataset.sc;renderChat()});
        $$('[data-qq]',$('#vp-ask')).forEach(b=>b.onclick=()=>sendQuestion(b.dataset.qq));
        if($('#chat-clr',$('#vp-ask')))$('#chat-clr',$('#vp-ask')).onclick=async()=>{
          const r=await ctx.api(`custom-routes/${encR}/video/${encV}/chat-clear`,{});
          vdata.chat=r.chat;renderChat();
        };
        $$('[data-seek]',$('#chat-log')).forEach(b=>b.onclick=()=>{
          if(b.dataset.citeV!=null){
            const target=V[+b.dataset.citeV];
            if(target&&target.id!==vid){location.hash=`course/${rid}/v/${target.id}?t=${Math.floor(+b.dataset.seek||0)}`;return}
          }
          seekTo(+b.dataset.seek);
        });
        $$('[data-pin]',$('#chat-log')).forEach(b=>b.onclick=async()=>{
          const m=hist[+b.dataset.pin];if(!m)return;
          const r=await ctx.api(`custom-routes/${encR}/video/${encV}/bookmarks`,{op:'add',t_s:m.t_s??curTime,text:m.content,pinned_from_chat:true});
          vp.bookmarks=r.bookmarks;renderNotes();ctx.toast('Pinned answer to Notes.');
        });
        $('#chat-form').onsubmit=e=>{
          e.preventDefault();
          const inp=$('#chat-in');const q=inp.value.trim();if(!q)return;
          inp.value='';sendQuestion(q);
        };
        const lg=$('#chat-log');if(lg)lg.scrollTop=lg.scrollHeight;
      };

      const sendQuestion=async q=>{
        if(chatBusy||!q.trim())return;
        chatBusy=true;
        vdata.chat=vdata.chat||[];
        const atS=curTime;
        vdata.chat.push({role:'user',content:q,t_s:atS,scope:chatScope},{role:'assistant',content:'Thinking…',t_s:atS,scope:chatScope});
        renderChat();
        let acc='';
        try{
          await streamPost(`custom-routes/${encR}/ask`,{question:q,video_id:vid,current_s:atS,scope:chatScope},ev=>{
            if(!alive)return;
            if(ev.t==='delta'){acc+=ev.text;vdata.chat[vdata.chat.length-1].content=acc;renderChat()}
            else if(ev.t==='done'&&ev.chat){vdata.chat=ev.chat;renderChat()}
            else if(ev.t==='error'){vdata.chat[vdata.chat.length-1].content='Error: '+ev.error;renderChat()}
          });
        }catch(err){
          if(alive){vdata.chat[vdata.chat.length-1].content='Error: '+err.message;renderChat()}
        }
        chatBusy=false;
        if(alive)renderChat();
      };

      const reloadArtifacts=async()=>{
        try{
          vdata=await ctx.api(`custom-routes/${encR}/video/${encV}`);
          if(!alive)return;
          meta=vdata.meta;
          const st=$('#v-st');if(st)st.innerHTML=statusBadge(meta.status);
          const rp=$('#v-reproc');if(rp)rp.textContent=meta.status==='ready'?'Re-process':'Process now';
          renderProcBanner(meta.status,meta.stage_detail,null);
          renderTimeline();renderSummary();renderOutline();renderTranscript();renderChat();renderQuiz();
        }catch(_){}
      };

      renderProcBanner(meta.status,meta.stage_detail,null);
      renderTimeline();
      renderSummary();
      renderChat();
      renderQuiz();
      renderNotes();
      renderOutline();
      renderTranscript();
      $('#v-bm').onclick=()=>{showTab('notes');const t=$('#bm-ts');if(t)t.textContent=fmtTs(curTime);$('#bm-txt')?.focus()};

      es=new EventSource(`/api/custom-routes/${encR}/events`);
      es.onmessage=x=>{
        if(!alive)return;
        const ev=JSON.parse(x.data);
        if(ev.video_id!==vid)return;
        if(ev.t==='progress'){
          const st=$('#v-st');if(st)st.innerHTML=statusBadge(ev.stage);
          renderProcBanner(ev.stage,ev.detail,ev.frac);
        }else if(ev.t==='video_done'||ev.t==='video_error'){
          reloadArtifacts();
          if(ev.t==='video_done')ctx.toast('Lecture processed! Notes, chapters, and transcript are ready.');
        }
      };

      /* Mount embedded YouTube player */
      const showFallback=msg=>{
        const fb=$('#yt-fallback');
        if(!fb)return;
        fb.hidden=false;
        fb.innerHTML=`<p><b>${ctx.esc(msg)}</b></p><p class="sm" style="max-width:44ch">You can still use bookmarks, notes, Q&amp;A, and quizzes here while watching directly on YouTube.</p><a class="sm" href="https://www.youtube.com/watch?v=${encodeURIComponent(vid)}&t=${Math.floor(curTime)}s" target="_blank" rel="noopener">Open on YouTube at ${fmtTs(curTime)} ↗</a>`;
      };

      try{
        const YT=await loadYTApi();
        if(!alive||!$('#yt-player'))return;
        player=new YT.Player('yt-player',{
          videoId:vid,
          playerVars:{
            rel:0,
            modestbranding:1,
            start:Math.floor(curTime),
            origin:location.origin,
          },
          events:{
            onReady:ev=>{
              if(!alive)return;
              const d=ev.target.getDuration?.()||0;
              if(d>0)lastDur=d;
              if(vp.playback_rate&&vp.playback_rate!==1)try{ev.target.setPlaybackRate(vp.playback_rate)}catch(_){}
            },
            onStateChange:ev=>{
              if(!alive)return;
              const st=ev.data;
              const t=ev.target.getCurrentTime?.()||0;
              curTime=t;
              const ct=$('#v-cur');if(ct)ct.textContent=fmtTs(t);
              if(st===YT.PlayerState.PLAYING){
                lastTickS=t;
              }else if(st===YT.PlayerState.PAUSED||st===YT.PlayerState.ENDED){
                const iv=(lastTickS!=null&&t>lastTickS&&(t-lastTickS)<=25)?[lastTickS,t]:null;
                lastTickS=null;
                saveHeartbeat(iv,st===YT.PlayerState.ENDED?{completed:true}:{}).then(()=>renderTimeline());
                if(st===YT.PlayerState.ENDED&&(vdata.study_guide?.quiz?.mcq?.length||vdata.study_guide?.quiz?.free_response?.length)){
                  showTab('quiz');
                  ctx.toast('Lecture finished — test your understanding with the Mastery Quiz!');
                }
              }
            },
            onError:ev=>{
              if(ev.data===101||ev.data===150)showFallback('The video owner disabled embedded playback.');
              else showFallback(`YouTube player error (code ${ev.data}).`);
            },
          },
        });
      }catch(err){
        showFallback(err.message);
      }

      pollTimer=setInterval(()=>{
        if(!alive||!player||typeof player.getCurrentTime!=='function')return;
        const st=player.getPlayerState?.();
        const t=player.getCurrentTime()||0;
        const d=player.getDuration?.()||0;
        if(d>0)lastDur=d;
        curTime=t;
        const ct=$('#v-cur');if(ct)ct.textContent=fmtTs(t);
        const bt=$('#bm-ts');if(bt&&!$('#bm-txt')?.value)bt.textContent=fmtTs(t);
        const ph=$('#tl-ph');if(ph&&lastDur>0)ph.style.left=Math.max(0,Math.min(100,(100*t)/lastDur))+'%';
        syncActiveTranscriptLine();
        if(st===1&&document.visibilityState==='visible'){
          checkTriggeredCheckpoint();
          if(lastTickS!=null&&t>lastTickS&&(t-lastTickS)<=15){
            saveHeartbeat([lastTickS,t]).then(()=>renderTimeline());
          }
          lastTickS=t;
        }
      },2000);
      const onKey=e=>{
        if(e.ctrlKey||e.metaKey||e.altKey||e.target.closest('input,textarea,select,[contenteditable]'))return;
        if(e.key===' '){
          e.preventDefault();
          const st=player?.getPlayerState?.();
          if(st===1)player?.pauseVideo?.();else player?.playVideo?.();
        }else if(e.key==='['){
          e.preventDefault();seekTo(Math.max(0,curTime-10));
        }else if(e.key===']'){
          e.preventDefault();seekTo(curTime+10);
        }else if(e.key==='b'||e.key==='B'){
          e.preventDefault();showTab('notes');$('#bm-txt')?.focus();
        }
      };
      addEventListener('keydown',onKey);
      ctx._vKeyCleanup=()=>removeEventListener('keydown',onKey);
      scrollTo(0,0);
    };

    mount();
    return{
      leave(){
        alive=false;
        clearInterval(pollTimer);
        es?.close();es=null;
        ctx._vKeyCleanup?.();ctx._vKeyCleanup=null;
        if(player&&typeof player.getCurrentTime==='function'){
          try{curTime=player.getCurrentTime()||curTime}catch(_){}
        }
        flushProgress();
        try{player?.destroy?.()}catch(_){}
        player=null;
      },
    };
  }

  return{
    init(c){ctx=c},
    renderHubCards,
    renderAddCard,
    bindHub,
    openWizard,
    openSettings,
    route(seg,q){
      const rid=seg[1];
      if(seg[2]==='v'&&seg[3]){
        const t=q&&q.get('t')!=null?Number(q.get('t')):null;
        return videoDojo(rid,seg[3],Number.isFinite(t)?t:null);
      }
      return courseRoadmap(rid);
    },
  };
})();
