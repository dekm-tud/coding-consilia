/* Chat providers of the Ask page (chat.html), a plain script without a bundler. The reader supplies
   the key, which is stored in localStorage and sent only to the chosen provider. Three wire formats:

     "openai"     POST {endpoint}/chat/completions, GET {endpoint}/models: OpenAI and every compatible
                  server (OpenRouter, Mistral, Groq, DeepSeek, Ollama, LM Studio, vLLM, GPUStack)
     "anthropic"  POST {endpoint}/v1/messages with the browser opt-in header
     "google"     POST {endpoint}/v1beta/models/{model}:generateContent, key in x-goog-api-key

   The conversation is kept in the OpenAI shape ({role, content, tool_calls} and {role: 'tool'}) and
   translated per provider. An assistant message keeps the provider's own blocks in `_raw`, because
   Claude's thinking blocks and Gemini's thought signatures must be sent back unchanged.

   LLM.chatTurn(messages, config, {system, tools, toolMode}) -> assistant message
   LLM.listModels(config) -> [{id, label}]      LLM.testConnection(config) -> {models, model, tested, ms}
   config: {provider, endpoint, key, model, signal}. A model is never chosen automatically. */
(function () {
  const PROVIDERS = {
    anthropic: { label: 'Anthropic (Claude)', kind: 'anthropic', endpoint: 'https://api.anthropic.com', keyHint: 'sk-ant-…', keyUrl: 'https://platform.claude.com/settings/keys' },
    openai: { label: 'OpenAI', kind: 'openai', endpoint: 'https://api.openai.com/v1', keyHint: 'sk-…', keyUrl: 'https://platform.openai.com/api-keys' },
    google: { label: 'Google Gemini', kind: 'google', endpoint: 'https://generativelanguage.googleapis.com', keyHint: 'AIza…', keyUrl: 'https://aistudio.google.com/apikey' },
    ollama: { label: 'Ollama (local)', kind: 'openai', endpoint: 'http://localhost:11434/v1', keyHint: 'no key needed', keyOptional: true, editableEndpoint: true,
      note: 'Uses the Ollama running on this computer, so nothing leaves your machine. Ollama answers pages served from localhost. For the public website, start it with OLLAMA_ORIGINS set to the origin of this site. Choose a model with tool support and a large context window, because the search results of one question can reach many thousand tokens.' },
    custom: { label: 'OpenAI-compatible endpoint (other models)', kind: 'openai', endpoint: '', keyHint: 'API key (leave empty for a local server)', keyOptional: true, editableEndpoint: true,
      note: 'Any server that speaks the OpenAI chat-completions format and accepts requests from web pages. Enter its base URL, which is the part before /chat/completions.' },
  };
  /* base URLs suggested for the custom provider; all answered the CORS preflight on 2026-12-07 */
  const ENDPOINT_PRESETS = [
    { label: 'OpenRouter', url: 'https://openrouter.ai/api/v1' },
    { label: 'Mistral', url: 'https://api.mistral.ai/v1' },
    { label: 'Groq', url: 'https://api.groq.com/openai/v1' },
    { label: 'DeepSeek', url: 'https://api.deepseek.com/v1' },
    { label: 'Uni Bern GPUStack', url: 'https://gpustack.unibe.ch/v1' },
    { label: 'SAIA / AcademicCloud', url: 'https://chat-ai.academiccloud.de/v1' },
    { label: 'LM Studio (local)', url: 'http://localhost:1234/v1' },
  ];

  /* ── errors ──────────────────────────────────────────────────────────── */
  class LlmError extends Error {
    /* kind: network | auth | not_found | rate_limit | bad_request | server | refusal | empty | aborted | config */
    constructor(kind, message, status = null) { super(message); this.kind = kind; this.status = status; }
  }
  function kindForStatus(s) { return s === 401 || s === 403 ? 'auth' : s === 404 ? 'not_found' : s === 429 ? 'rate_limit' : s >= 500 ? 'server' : 'bad_request'; }
  async function errorFromResponse(resp) {
    const raw = await resp.text().catch(() => '');
    let detail = raw.slice(0, 300);
    try { const b = JSON.parse(raw); const e = Array.isArray(b) ? b[0] && b[0].error : b.error; detail = (typeof e === 'string' ? e : e && e.message) || b.message || detail; } catch (e) { /* not JSON */ }
    // Google answers an invalid key with 400, not 401
    const kind = resp.status === 400 && /api[ _-]?key/i.test(detail) ? 'auth' : kindForStatus(resp.status);
    return new LlmError(kind, `${resp.status}: ${detail || resp.statusText}`, resp.status);
  }
  async function request(url, init, signal) {
    let resp;
    try { resp = await fetch(url, { ...init, signal }); }
    catch (err) { if (err.name === 'AbortError') throw new LlmError('aborted', 'Stopped.'); throw new LlmError('network', err.message || 'Failed to fetch'); }
    if (!resp.ok) throw await errorFromResponse(resp);
    return resp.json();
  }
  /* a sentence the reader can act on */
  function explainError(err, config = {}) {
    let host = 'the endpoint'; try { host = new URL(config.endpoint).host; } catch (e) {}
    const local = /^(localhost|127\.0\.0\.1)/.test(host);
    switch (err && err.kind) {
      case 'aborted': return 'Stopped.';
      case 'config': case 'refusal': case 'empty': return err.message;
      case 'network': return `The browser could not reach ${host}. Either the base URL is wrong, the server is not running, a content blocker stops the request, or the server does not allow requests from web pages (CORS).` + (local ? ' For Ollama, start it with OLLAMA_ORIGINS set to the origin of this page.' : '');
      case 'auth': return `${host} rejected the API key (${err.message}). Check that the key is complete, belongs to this provider and has credit or access to the model.`;
      case 'not_found': return `Not found (${err.message}). Either the model ID does not exist for this key or the base URL is wrong. "Test connection" loads the models this key can use.`;
      case 'rate_limit': return `Rate limit or quota reached (${err.message}). Wait a moment or check the limits of the account.`;
      case 'server': return `${host} had a server error (${err.message}). Try again shortly.`;
      default: return `The provider rejected the request (${(err && err.message) || err}).`;
    }
  }

  /* ── helpers ─────────────────────────────────────────────────────────── */
  /* accepts a pasted full URL: strips trailing slashes and a trailing /chat/completions or /models */
  function normalizeEndpoint(e) { return String(e || '').trim().replace(/\/+$/, '').replace(/\/(chat\/completions|models)$/, ''); }
  function kindOf(provider) { return (PROVIDERS[provider] || PROVIDERS.custom).kind; }
  function requireConfig(c, needModel) {
    const p = PROVIDERS[c.provider] || PROVIDERS.custom, ep = normalizeEndpoint(c.endpoint);
    if (!ep) throw new LlmError('config', 'Enter the base URL of the endpoint first.');
    if (!/^https?:\/\//.test(ep)) throw new LlmError('config', 'The base URL must start with http:// or https://.');
    if (!c.key && !p.keyOptional) throw new LlmError('config', `Enter an API key for ${p.label} first.`);
    if (needModel && !c.model) throw new LlmError('config', 'Choose a model first. "Test connection" loads the list.');
  }
  function parseArgs(s) { try { const j = JSON.parse(s || '{}'); return j && typeof j === 'object' && !Array.isArray(j) ? j : {}; } catch (e) { return {}; } }
  function assistant(text, tool_calls, raw) {
    const m = { role: 'assistant', content: text || '' };
    if (tool_calls && tool_calls.length) m.tool_calls = tool_calls;
    if (raw) m._raw = raw;
    return m;
  }

  /* ── OpenAI-compatible ───────────────────────────────────────────────── */
  const noTemperature = new Set();      // models that reject a temperature, remembered for the session
  function openAiHeaders(key) { const h = { 'Content-Type': 'application/json' }; if (key) h.Authorization = `Bearer ${key}`; return h; }
  function toOpenAi(system, msgs) {
    const out = system ? [{ role: 'system', content: system }] : [];
    for (const m of msgs) {
      if (m.role === 'tool') out.push({ role: 'tool', tool_call_id: m.tool_call_id, content: m.content });
      else if (m.role === 'assistant' && m.tool_calls && m.tool_calls.length) out.push({ role: 'assistant', content: m.content || null,
        // extra_content carries Gemini's thought signature on its OpenAI-compatible endpoint
        tool_calls: m.tool_calls.map(tc => ({ id: tc.id, type: 'function', function: { name: tc.function.name, arguments: tc.function.arguments || '{}' }, ...(tc.extra_content ? { extra_content: tc.extra_content } : {}) })) });
      else out.push({ role: m.role, content: m.content || '' });
    }
    return out;
  }
  function openAiMessage(data) {
    const choice = data.choices && data.choices[0], msg = (choice && choice.message) || {};
    if (msg.refusal) throw new LlmError('refusal', `The model declined this request: ${msg.refusal}`);
    let raw = msg.content; if (Array.isArray(raw)) raw = raw.map(p => (p && p.text) || '').join(''); raw = raw || '';
    // reasoning models behind vLLM, GPUStack or Ollama: the answer follows a <think> block
    let text = raw.replace(/<think>[\s\S]*?<\/think>/g, '').trim();
    if (!text && raw.includes('</think>')) text = raw.slice(raw.lastIndexOf('</think>') + 8).trim();
    const calls = (msg.tool_calls || []).filter(tc => tc && tc.function && tc.function.name).map((tc, i) => ({ id: tc.id || `call_${Date.now()}_${i}`, type: 'function', function: { name: tc.function.name, arguments: typeof tc.function.arguments === 'string' ? tc.function.arguments : JSON.stringify(tc.function.arguments || {}) }, ...(tc.extra_content ? { extra_content: tc.extra_content } : {}) }));
    if (!text && !calls.length) {       // a server whose reasoning parser files the whole reply under "reasoning"
      const r = msg.reasoning_content != null ? msg.reasoning_content : msg.reasoning; text = (typeof r === 'string' ? r : '').trim();
    }
    if (!text && !calls.length) {
      const fields = Object.keys(msg).filter(k => msg[k] != null && msg[k] !== '').join(', ') || 'none';
      const why = choice && choice.finish_reason === 'length' ? 'it used up its output tokens before answering' : !choice ? 'the response contains no choices, so this may not be a chat model' : `finish reason: ${choice.finish_reason || 'unknown'}, non-empty message fields: ${fields}`;
      throw new LlmError('empty', `The model returned no text, because ${why}. Try another model.`);
    }
    return assistant(text, calls);
  }
  async function chatOpenAi(msgs, c, o) {
    const url = `${normalizeEndpoint(c.endpoint)}/chat/completions`;
    const body = { model: c.model, messages: toOpenAi(o.system, msgs) };
    // final round: no tools at all, because some servers ignore tool_choice "none" and keep calling tools
    if (o.tools && o.toolMode === 'auto') { body.tools = o.tools.map(t => ({ type: 'function', function: { name: t.name, description: t.description, parameters: t.parameters } })); body.tool_choice = 'auto'; }
    const send = withTemp => request(url, { method: 'POST', headers: openAiHeaders(c.key), body: JSON.stringify(withTemp ? { ...body, temperature: 0.2 } : body) }, c.signal);
    if (noTemperature.has(c.model)) return openAiMessage(await send(false));
    try { return openAiMessage(await send(true)); }
    catch (err) {
      if (err.kind === 'bad_request' && /temperature/i.test(err.message)) { noTemperature.add(c.model); return openAiMessage(await send(false)); }
      throw err;
    }
  }
  const OPENAI_NON_CHAT = /embedding|whisper|tts|dall-e|gpt-image|audio|realtime|moderation|transcribe|davinci|babbage|sora|computer-use|rerank|guard|embed|(^|[/:])bge-|minilm|nomic/i;
  async function listOpenAi(c) {
    const data = await request(`${normalizeEndpoint(c.endpoint)}/models`, { headers: openAiHeaders(c.key) }, c.signal);
    const rows = (data.data || data.models || []).map(m => ({ id: m.id || m.name, created: m.created || 0 })).filter(m => m.id && !OPENAI_NON_CHAT.test(m.id));
    const dated = rows.some(m => m.created);          // newest first where the server reports dates
    rows.sort((a, b) => (dated ? b.created - a.created : 0) || a.id.localeCompare(b.id));
    return rows.map(m => ({ id: m.id, label: m.id }));
  }

  /* ── Anthropic ───────────────────────────────────────────────────────── */
  /* models whose safety classifiers can decline a request and for which the API offers server-side fallbacks */
  const ANTHROPIC_FALLBACK_MODELS = /^claude-(fable-5-[12]|opus-5-5|opus-5|sonnet-5-5)$/;
  const ANTHROPIC_FALLBACK_BETA = 'server-side-fallback-2026-07-01';
  function anthropicHeaders(key, beta) {
    return { 'x-api-key': key, 'anthropic-version': '2023-06-01', 'anthropic-dangerous-direct-browser-access': 'true', 'Content-Type': 'application/json', ...(beta ? { 'anthropic-beta': beta } : {}) };
  }
  /* blocks of an earlier answer as they go back to the API: unchanged, except that after a server-side
     fallback the thinking and tool_use blocks before the last fallback block are left out */
  function echoBlocks(blocks) {
    let cut = -1; blocks.forEach((b, i) => { if (b.type === 'fallback') cut = i; });
    return blocks.filter((b, i) => i > cut || b.type === 'text' || b.type === 'fallback');
  }
  function toAnthropic(msgs) {
    const out = [];
    for (const m of msgs) {
      if (m.role === 'tool') {
        const block = { type: 'tool_result', tool_use_id: m.tool_call_id, content: m.content };
        const last = out[out.length - 1];       // all results of one round go into one user message
        if (last && last.role === 'user' && Array.isArray(last.content) && last.content[0].type === 'tool_result') last.content.push(block);
        else out.push({ role: 'user', content: [block] });
      } else if (m.role === 'assistant') {
        if (m._raw && m._raw.kind === 'anthropic') { out.push({ role: 'assistant', content: echoBlocks(m._raw.content) }); continue; }
        const content = []; if (m.content) content.push({ type: 'text', text: m.content });
        (m.tool_calls || []).forEach(tc => content.push({ type: 'tool_use', id: tc.id, name: tc.function.name, input: parseArgs(tc.function.arguments) }));
        out.push({ role: 'assistant', content: content.length ? content : [{ type: 'text', text: '(no text)' }] });
      } else out.push({ role: 'user', content: m.content || '' });
    }
    return out;
  }
  async function chatAnthropic(msgs, c, o) {
    const url = `${normalizeEndpoint(c.endpoint)}/v1/messages`;
    /* No sampling parameters, which current Claude models reject. Thinking is on by default and counts
       against max_tokens. System prompt and tools stay identical in every request of a conversation and
       the history is only appended to, since thinking blocks are bound to what preceded them. */
    const body = { model: c.model, max_tokens: 16000, cache_control: { type: 'ephemeral' }, messages: toAnthropic(msgs) };
    if (o.system) body.system = o.system;
    if (o.tools && o.toolMode !== 'off') { body.tools = o.tools.map(t => ({ name: t.name, description: t.description, input_schema: t.parameters })); if (o.toolMode === 'none') body.tool_choice = { type: 'none' }; }
    const send = fb => request(url, { method: 'POST', headers: anthropicHeaders(c.key, fb ? ANTHROPIC_FALLBACK_BETA : null), body: JSON.stringify(fb ? { ...body, fallbacks: 'default' } : body) }, c.signal);
    let data;
    if (ANTHROPIC_FALLBACK_MODELS.test(c.model)) {
      try { data = await send(true); }
      catch (err) { if (err.kind !== 'bad_request' || !/fallback|beta/i.test(err.message)) throw err; data = await send(false); }   // account without the beta
    } else data = await send(false);
    if (data.stop_reason === 'refusal') throw new LlmError('refusal', `The model declined this request${data.stop_details && data.stop_details.category ? ` (${data.stop_details.category})` : ''}.`);
    const blocks = data.content || [];
    const text = blocks.filter(b => b.type === 'text').map(b => b.text).join('').trim();
    const calls = blocks.filter(b => b.type === 'tool_use').map(b => ({ id: b.id, type: 'function', function: { name: b.name, arguments: JSON.stringify(b.input || {}) } }));
    if (!text && !calls.length) throw new LlmError('empty', `The model returned no text (stop reason: ${data.stop_reason || 'unknown'}).`);
    return assistant(text, calls, { kind: 'anthropic', content: blocks });
  }
  async function listAnthropic(c) {
    const data = await request(`${normalizeEndpoint(c.endpoint)}/v1/models?limit=1000`, { headers: anthropicHeaders(c.key) }, c.signal);
    return (data.data || []).map(m => ({ id: m.id, label: m.display_name ? `${m.display_name} (${m.id})` : m.id }));   // newest first, as the API returns them
  }

  /* ── Google Gemini ───────────────────────────────────────────────────── */
  const GOOGLE_NON_CHAT = /embedding|aqa|imagen|veo|tts|image|live|audio|robotics|computer-use/i;
  function googleSchema(s) {            // the subset of JSON schema that functionDeclarations accept
    if (!s || typeof s !== 'object') return s;
    const out = {};
    if (s.type) out.type = String(s.type).toUpperCase();
    if (s.description) out.description = s.description;
    if (s.enum) out.enum = s.enum;
    if (s.items) out.items = googleSchema(s.items);
    if (s.required) out.required = s.required;
    if (s.properties) out.properties = Object.fromEntries(Object.entries(s.properties).map(([k, v]) => [k, googleSchema(v)]));
    return out;
  }
  function googleTools(tools) {
    return [{ functionDeclarations: tools.map(t => {
      const d = { name: t.name, description: t.description };
      if (Object.keys((t.parameters && t.parameters.properties) || {}).length) d.parameters = googleSchema(t.parameters);   // an object without properties is rejected
      return d;
    }) }];
  }
  function toGoogle(msgs) {
    const out = [], native = {};        // native: tool_call_id -> {name, id} of calls that Gemini itself made
    const push = (role, parts) => { const last = out[out.length - 1]; if (last && last.role === role) last.parts.push(...parts); else out.push({ role, parts: [...parts] }); };
    for (const m of msgs) {
      if (m.role === 'assistant') {
        if (m._raw && m._raw.kind === 'google') { (m.tool_calls || []).forEach(tc => { native[tc.id] = { name: tc.function.name, id: tc._gid }; }); push('model', m._raw.parts); continue; }
        // calls made by another provider carry no thought signature and are passed on as text
        const t = [m.content || '', ...(m.tool_calls || []).map(tc => `[tool call ${tc.function.name}(${tc.function.arguments || '{}'})]`)].filter(Boolean).join('\n');
        push('model', [{ text: t || '(no text)' }]);
      } else if (m.role === 'tool') {
        const n = native[m.tool_call_id];
        if (!n) { push('user', [{ text: `TOOL RESULT: ${m.content}` }]); continue; }
        let response; try { response = JSON.parse(m.content); } catch (e) { response = null; }
        if (!response || typeof response !== 'object' || Array.isArray(response)) response = { result: response == null ? m.content : response };
        push('user', [{ functionResponse: { ...(n.id ? { id: n.id } : {}), name: n.name, response } }]);
      } else push('user', [{ text: m.content || '' }]);
    }
    return out;
  }
  async function chatGoogle(msgs, c, o) {
    const url = `${normalizeEndpoint(c.endpoint)}/v1beta/models/${encodeURIComponent(c.model)}:generateContent`;
    const body = { contents: toGoogle(msgs) };       // no temperature: Google advises the default for current Gemini models
    if (o.system) body.systemInstruction = { parts: [{ text: o.system }] };
    if (o.tools && o.toolMode !== 'off') { body.tools = googleTools(o.tools); if (o.toolMode === 'none') body.toolConfig = { functionCallingConfig: { mode: 'NONE' } }; }
    const data = await request(url, { method: 'POST', headers: { 'Content-Type': 'application/json', 'x-goog-api-key': c.key }, body: JSON.stringify(body) }, c.signal);
    if (data.promptFeedback && data.promptFeedback.blockReason) throw new LlmError('refusal', `Gemini blocked the request (${data.promptFeedback.blockReason}).`);
    const cand = data.candidates && data.candidates[0], parts = (cand && cand.content && cand.content.parts) || [];
    const text = parts.filter(p => !p.thought).map(p => p.text || '').join('').trim();     // thought summaries are not part of the answer
    const calls = parts.filter(p => p.functionCall).map((p, i) => ({ id: p.functionCall.id || `call_${Date.now()}_${i}`, _gid: p.functionCall.id || null, type: 'function', function: { name: p.functionCall.name, arguments: JSON.stringify(p.functionCall.args || {}) } }));
    if (!text && !calls.length) {
      const reason = (cand && cand.finishReason) || 'unknown';
      throw new LlmError(/SAFETY|RECITATION|BLOCK|PROHIBITED/.test(reason) ? 'refusal' : 'empty', `Gemini returned no text (finish reason: ${reason}).`);
    }
    return assistant(text, calls, { kind: 'google', parts });
  }
  async function listGoogle(c) {
    const base = `${normalizeEndpoint(c.endpoint)}/v1beta/models?pageSize=1000`, rows = []; let token = '';
    for (let page = 0; page < 5; page++) {
      const data = await request(base + (token ? `&pageToken=${encodeURIComponent(token)}` : ''), { headers: { 'x-goog-api-key': c.key } }, c.signal);
      rows.push(...(data.models || [])); token = data.nextPageToken || ''; if (!token) break;
    }
    return rows.filter(m => (m.supportedGenerationMethods || []).includes('generateContent'))
      .map(m => ({ id: m.name.replace(/^models\//, ''), name: m.displayName })).filter(m => !GOOGLE_NON_CHAT.test(m.id))
      .map(m => ({ id: m.id, label: m.name && m.name !== m.id ? `${m.name} (${m.id})` : m.id }))
      .sort((a, b) => b.id.localeCompare(a.id, undefined, { numeric: true }));
  }

  /* ── public API ──────────────────────────────────────────────────────── */
  /* One model turn. opts: {system, tools: [{name, description, parameters}], toolMode}. toolMode is
     'auto', 'none' (the model must answer in text) or 'off' (no tool definitions are sent). */
  async function chatTurn(messages, config, opts = {}) {
    requireConfig(config, true);
    const o = { system: opts.system || '', tools: opts.tools && opts.tools.length ? opts.tools : null, toolMode: opts.toolMode || (opts.tools ? 'auto' : 'off') };
    const kind = kindOf(config.provider);
    return kind === 'anthropic' ? chatAnthropic(messages, config, o) : kind === 'google' ? chatGoogle(messages, config, o) : chatOpenAi(messages, config, o);
  }
  async function listModels(config) {
    requireConfig(config, false);
    const kind = kindOf(config.provider);
    return kind === 'anthropic' ? listAnthropic(config) : kind === 'google' ? listGoogle(config) : listOpenAi(config);
  }
  /* Step 1 lists the models, which proves URL, CORS and key. Step 2 runs only when a model is chosen:
     a one-line chat proves that this model answers. */
  async function testConnection(config) {
    requireConfig(config, false);
    let models = [], listError = null;
    try { models = await listModels(config); }
    catch (err) {
      if (['auth', 'network', 'aborted', 'config'].includes(err.kind)) throw err;     // a server without a /models route is not final
      if (!config.model) throw new LlmError('config', `The endpoint offers no model list (${err.message}). Choose "Other (type a model ID)" in the model field, enter the model ID and test again.`);
      listError = err;
    }
    const model = config.model || '';
    if (!model) return { models, model, tested: false, reply: '', ms: 0, listError };
    const t0 = performance.now();
    const reply = await chatTurn([{ role: 'user', content: 'Connection test. Reply with the single word OK.' }], config);
    return { models, model, tested: true, reply: reply.content.slice(0, 80), ms: Math.round(performance.now() - t0), listError };
  }

  window.LLM = { PROVIDERS, ENDPOINT_PRESETS, LlmError, explainError, normalizeEndpoint, kindOf, chatTurn, listModels, testConnection };
})();
