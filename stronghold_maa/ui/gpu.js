(() => {
  const el = id => document.getElementById(id);
  const dlg = el('settingsDialog'), fields = el('gpuFields'), dev = el('gpuDevice');
  const options = [...fields.querySelectorAll('[data-accel]')];
  const labels = {native:'原生经济',vision:'数字识别',policy:'ONNX 策略',ocr:'Maa OCR'};
  let pending = false, dirty = false, loaded = false;
  function message(txt, error=false) {
    el('gpuMsg').textContent = txt;
    el('gpuMsg').dataset.error = String(error);
  }
  async function request(body) {
    const res = await fetch('/api/gpu-settings',body ? {
      method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)
    } : {cache:'no-store'});
    const data = await res.json();
    if (!res.ok || data.error) throw new Error(data.error || '请求失败');
    return data;
  }
  function values() {
    const settings = {enabled:el('gpuEnabled').checked, device:Number(dev.value)};
    for (const input of options) settings[input.dataset.accel] = input.checked;
    return settings;
  }
  function badge(s) {
    el('gpuBadge').textContent = s.enabled ? '已保存 · DirectML' : '已保存 · CPU';
  }
  async function load() {
    if (!dlg.open || pending) return;
    pending = true;
    try {
      const {settings:s,devices,states} = await request();
      badge(s);
      const status = Object.entries(states).map(([k,v]) => labels[k]+' · '+v);
      el('gpuCurrent').hidden = !status.length;
      el('gpuCurrent').textContent = ['当前对局',...status].join('\n');
      if (!dirty) {
        dev.replaceChildren(new Option('自动选择（优先独立显存较大者）','-1'));
        for(const d of devices) dev.add(new Option('GPU '+d.id+' · '+d.name+' · '+Math.round(d.mib/1024)+' GB',d.id));
        if(s.device!==-1 && !devices.some(d=>d.id===s.device)) dev.add(new Option('GPU '+s.device+' · 已断开',s.device));
        dev.value = String(s.device);
        el('gpuEnabled').checked = s.enabled;
        for (const input of options) input.checked = s[input.dataset.accel];
        message(devices.length ? '' : '未检测到可用设备，将使用 CPU。',!devices.length);
      }
      loaded = true;
    } catch(e) { message(e.message,true); el('gpuBadge').textContent='读取失败'; }
    finally { fields.disabled = !loaded; pending=false; }
  }
  function render(data) {
    const box = el('gpuResults');
    const table = document.createElement('table');
    table.innerHTML = '<thead><tr><th>样本</th><th>CPU / ms</th><th>GPU / ms</th></tr></thead>';
    let failed = false;
    for (const [k,r] of Object.entries(data.rows)) {
      const row = table.insertRow();
      row.insertCell().textContent = labels[k];
      if (r.failure) {
        const cell=row.insertCell(); cell.colSpan=2; cell.textContent=r.failure;
        failed=true; continue;
      }
      for (const side of ['cpu','gpu']) {
        const cell=row.insertCell(), tag=document.createElement(r[side]===Math.min(r.cpu,r.gpu)?'strong':'span');
        tag.textContent=r[side].toFixed(2); cell.append(tag);
      }
    }
    box.replaceChildren(table, document.createTextNode('固定样本预热后取 7 次中位数。仅测试本机已安装的编码器或数字识别，不代表整局耗时。'));
    box.hidden=false;
    message('GPU '+data.device+(failed?' · 部分项目未通过':' · 数值对比通过')+'，测试不改变设置。',failed);
  }
  async function submit(action) {
    if (pending || !loaded) return;
    pending=true; fields.disabled=true;
    const settings=values();
    message(action==='save'?'正在保存…':'正在对比 CPU 和 DirectML，请稍候…');
    try {
      const result=await request({action,settings});
      if(action==='test') render(result);
      else { dirty=false; badge(settings); message(result.message); }
    } catch(e) { message(e.message,true); }
    finally { pending=false; fields.disabled=false; }
  }
  fields.addEventListener('change',()=>{dirty=true; message('尚未保存'); el('gpuResults').hidden=true;});
  el('gpuSave').addEventListener('click',()=>submit('save'));
  el('gpuTest').addEventListener('click',()=>submit('test'));
  new MutationObserver(load).observe(dlg,{attributes:true,attributeFilter:['open']});
  el('gpuPanel').addEventListener('toggle',()=>{if(el('gpuPanel').open) load();});
  load();
})();
