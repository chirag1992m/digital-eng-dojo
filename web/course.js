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
    const addCard=`<article class="route-card add-course-card">
      <div class="row sb"><h2>Make your own route</h2><span class="badge">Local AI</span></div>
      <p class="sm">Paste any YouTube course playlist. Digital Eng Dojo verifies it is a real course, processes one lecture at a time with local models (deleting raw video right after), and saves notes, timestamped Q&amp;A, and quizzes locally.</p>
      <div class="row" style="margin-top:auto"><button class="go" id="hub-add-course">+ Add YouTube Course</button><button id="hub-models">Local models</button></div>
    </article>`;
    return cards+addCard;
  }

  function bindHub(root){
    const add=$('#hub-add-course',root);if(add)add.onclick=()=>openWizard();
    const lm=$('#hub-models',root);if(lm)lm.onclick=()=>openSettings();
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
        <p class="sm">Single-GPU friendly: managed <code>llama-server</code> instances auto-start on demand, swap cleanly when Vision and Overall LLM use different models, auto-stop when idle, and yield VRAM before PyTorch lab runs.</p>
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
    let alive=true;
    const draw=async()=>{
      let data;
      try{data=await ctx.api(`custom-routes/${encodeURIComponent(rid)}`)}catch(e){
        if(!alive)return;
        ctx.app.innerHTML=`<header class="top"><a href="#">← Routes</a><h2>Course not found</h2></header><main class="home one"><p class="bad">${ctx.esc(e.message)}</p></main>`;
        return;
      }
      if(!alive)return;
      const {route:R,summary:S,videos:V}=data;
      const byId=Object.fromEntries(V.map(v=>[v.id,v]));
      const res=S.resume;
      document.title=`${R.title} · Digital Eng Dojo`;
      const acts=(R.acts&&R.acts.length)?R.acts:[{n:1,title:'Course Lectures',desc:'',video_ids:V.map(v=>v.id)}];

      ctx.app.innerHTML=`<header class="top">
        <a href="#">← Routes</a>
        <h2>${ctx.esc(R.title)}</h2>
        <span class="badge ok">YouTube Course</span>
        <span>${ctx.esc(S.rank||'Enrolled')}</span>
        <span class="sm num">${S.watch_pct||0}% watched · ${S.ready_videos||0}/${S.total_videos||0} processed</span>
        <button id="c-models" class="sm">Local models</button>
        <button id="c-reset" class="sm">Reset progress</button>
        <button id="c-del" class="sm">Delete route</button>
        <button id="th">Light / dark</button>
      </header>
      <main class="home one">
        <h1>${ctx.esc(R.title)}</h1>
        <p class="lead">${ctx.esc(R.tagline||R.channel||'')} · ${S.total_videos} lessons · ${fmtDur(S.total_duration_s)}${R.verification?.coherence_score?` · Verified course (${R.verification.coherence_score}/100)`:''}</p>
        <div class="row" style="margin-bottom:18px">
          ${res?`<button class="go" id="c-resume">${res.resume_s>5?`Continue at ${fmtTs(res.resume_s)}`:'Start'}: ${ctx.esc(res.title)}</button>`:''}
          ${R.playlist_url?`<a class="sm" href="${ctx.esc(R.playlist_url)}" target="_blank" rel="noopener">Open playlist on YouTube ↗</a>`:''}
        </div>
        ${acts.map(a=>{
          const items=(a.video_ids||[]).map(id=>byId[id]).filter(Boolean);
          if(!items.length)return'';
          return`<section class="act"><h2>${a.n}. ${ctx.esc(a.title)}</h2>${a.desc?`<p class="sm" style="margin-bottom:10px">${ctx.esc(a.desc)}</p>`:''}
            ${items.map(v=>{
              const vp=v.progress||{},sc=v.scores||{};
              const isNext=res&&res.video_id===v.id;
              return`<button class="layer ${vp.completed?'done':''} ${isNext?'next':''}" data-vid="${ctx.esc(v.id)}">
                <span><b>${v.index+1}. ${ctx.esc(v.title)}</b> ${statusBadge(v.status)}${vp.completed?' <span class="badge ok">Watched</span>':''}<br>
                  <span class="sm">${vp.resume_s>5&&!vp.completed?`Resume at ${fmtTs(vp.resume_s)} · `:''}${sc.watch_pct||0}% watched${sc.quiz_pct!=null?` · Quiz ${sc.quiz_pct}%`:''}${(v.concepts_preview||[]).length?` · ${v.concepts_preview.slice(0,3).map(c=>ctx.esc(c)).join(', ')}`:''}</span>
                </span>
                <span class="sm r num">${fmtTs(v.duration_s)}</span>
                <span>${vidBar(sc)}</span>
              </button>`;
            }).join('')}
          </section>`;
        }).join('')}
        <p class="sm" style="margin-top:14px">Bars: watch progress (blue), in-video checkpoints (green), end-of-video quiz (yellow). Videos stream directly from YouTube; only processed metadata &amp; progress are stored locally.</p>
      </main>`;

      $('#th').onclick=ctx.theme;
      $('#c-models').onclick=openSettings;
      if($('#c-resume'))$('#c-resume').onclick=()=>location.hash=`course/${rid}/v/${res.video_id}`;
      $$('[data-vid]').forEach(b=>b.onclick=()=>location.hash=`course/${rid}/v/${b.dataset.vid}`);
      $('#c-reset').onclick=async e=>{
        if(!e.target.dataset.s){e.target.dataset.s=1;e.target.textContent='Reset watch & quiz progress?';setTimeout(()=>{if(e.target.isConnected&&e.target.dataset.s){delete e.target.dataset.s;e.target.textContent='Reset progress'}},4000);return}
        await ctx.api(`custom-routes/${encodeURIComponent(rid)}/reset-progress`,{});
        await ctx.refreshState();
        ctx.toast('Course progress reset.');
        draw();
      };
      $('#c-del').onclick=async e=>{
        if(!e.target.dataset.s){e.target.dataset.s=1;e.target.textContent='Delete route & local notes?';setTimeout(()=>{if(e.target.isConnected&&e.target.dataset.s){delete e.target.dataset.s;e.target.textContent='Delete route'}},4000);return}
        await ctx.api(`custom-routes/${encodeURIComponent(rid)}/delete`,{});
        await ctx.refreshState();
        ctx.toast('Course route deleted.');
        location.hash='';
      };
      scrollTo(0,0);
    };
    draw();
    return{leave(){alive=false}};
  }

  /* ---- 5. Interactive Video Dojo (#course/<rid>/v/<vid>) ---- */
  function videoDojo(rid,vid){
    let alive=true,player=null,pollTimer=null,lastTickS=null,lastDur=0,curTime=0,vp=null,meta=null,routeData=null;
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
      let vdata;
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
      curTime=vp.resume_s||0;lastDur=meta.duration_s||0;
      const V=routeData.videos||[],idx=V.findIndex(x=>x.id===vid);
      const prevV=idx>0?V[idx-1]:null,nextV=idx>=0&&idx<V.length-1?V[idx+1]:null;
      document.title=`${meta.title} · ${routeData.route.title}`;

      ctx.app.innerHTML=`<header class="top">
        <a href="#course/${rid}">← ${ctx.esc(routeData.route.title)}</a>
        <h2>${idx+1}. ${ctx.esc(meta.title)}</h2>
        ${statusBadge(meta.status)}
        <span class="sm num" id="v-pct"></span>
        <button id="v-done" class="sm"></button>
        <button id="th">Light / dark</button>
      </header>
      <div class="vlab">
        <section class="vleft">
          <div class="vframe"><div id="yt-player"></div><div id="yt-fallback" class="vfallback" hidden></div></div>
          <div class="vcontrols row sb">
            <div class="row">
              <span class="badge num" id="v-cur">${fmtTs(curTime)}</span>
              <button type="button" id="v-bm">+ Bookmark timestamp</button>
            </div>
            <div class="row">
              ${prevV?`<button type="button" id="v-prev">← Prev</button>`:''}
              ${nextV?`<button type="button" class="go" id="v-next">Next lesson →</button>`:''}
            </div>
          </div>
          <div class="vmeta-box">
            <h3>${ctx.esc(meta.title)}</h3>
            <p class="sm">${ctx.esc(meta.channel||routeData.route.channel||'')} · Duration ${fmtTs(meta.duration_s)} · <a href="${ctx.esc(meta.url)}" target="_blank" rel="noopener">Watch on YouTube ↗</a></p>
            ${vdata.study_guide?.tldr?`<p style="margin-top:8px">${ctx.inl(vdata.study_guide.tldr)}</p>`:`<p class="sm" style="margin-top:8px">Watch progress, exact resume timestamps, and bookmarks are active now. Run local multimodal processing (Phase 2) to generate chapters, visual slide notes, Q&amp;A, and quizzes.</p>`}
          </div>
        </section>
        <section class="vright">
          <div class="tabs" role="tablist">
            <button role="tab" data-t="notes" aria-selected="true">Bookmarks &amp; Notes</button>
            <button role="tab" data-t="outline">Chapters &amp; Transcript</button>
          </div>
          <div class="pane" id="vp-notes"></div>
          <div class="pane" id="vp-outline" hidden></div>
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

      const showTab=t=>{
        $$('[role=tab]').forEach(b=>b.setAttribute('aria-selected',b.dataset.t===t));
        $('#vp-notes').hidden=t!=='notes';
        $('#vp-outline').hidden=t!=='outline';
      };
      $$('[role=tab]').forEach(b=>b.onclick=()=>showTab(b.dataset.t));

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
        $('#vp-outline').innerHTML=chs.length
          ?`<div class="col">${chs.map(c=>`<div class="bm-card"><div class="row sb"><b>${ctx.esc(c.title)}</b><button type="button" class="ts-pill" data-seek="${c.start_s||0}">${fmtTs(c.start_s||0)}</button></div>${c.summary?`<p class="sm" style="margin-top:4px">${ctx.esc(c.summary)}</p>`:''}</div>`).join('')}</div>`
          :`<p class="sm">No processed chapters or transcript yet for this lecture. Full multimodal extraction (audio transcript, slide/code vision notes, chapters, Q&amp;A, and quizzes) arrives in the next phase.</p>`;
        $$('[data-seek]',$('#vp-outline')).forEach(b=>b.onclick=()=>seekTo(+b.dataset.seek));
      };

      renderNotes();
      renderOutline();
      $('#v-bm').onclick=()=>{showTab('notes');const t=$('#bm-ts');if(t)t.textContent=fmtTs(curTime);$('#bm-txt')?.focus()};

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
                saveHeartbeat(iv,st===YT.PlayerState.ENDED?{completed:true}:{});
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
        if(st===1&&document.visibilityState==='visible'){
          if(lastTickS!=null&&t>lastTickS&&(t-lastTickS)<=15){
            saveHeartbeat([lastTickS,t]);
          }
          lastTickS=t;
        }
      },4000);
      scrollTo(0,0);
    };

    mount();
    return{
      leave(){
        alive=false;
        clearInterval(pollTimer);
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
    bindHub,
    openWizard,
    openSettings,
    route(seg){
      const rid=seg[1];
      if(seg[2]==='v'&&seg[3])return videoDojo(rid,seg[3]);
      return courseRoadmap(rid);
    },
  };
})();
