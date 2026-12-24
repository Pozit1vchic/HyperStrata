/* Local single-turn attachment client. It never writes prompts, keys, or images to storage. */
(() => {
  "use strict";
  let app = null, active = null;
  const $ = id => document.getElementById("hyper-chat-" + id);
  const ru = () => (document.documentElement.lang || "").toLowerCase().startsWith("ru");
  const tr = (en, russian) => ru() ? russian : en;
  const formats = new Set(["image/png","image/jpeg","image/webp","image/gif","image/bmp","image/x-ms-bmp"]);
  const mib = 1024 * 1024;
  function refresh() {
    if (!app) return;
    const ok = app.health().images === true;
    $("files").disabled = !!active || !ok;
    $("cap").textContent = ok
      ? tr("Up to 8 images, 24 MiB combined. Listed order is prompt order.", "До 8 картинок, суммарно до 24 МиБ. Порядок вложений сохраняется.")
      : tr("Text only: this model has no available vision reader.", "Только текст: для этой модели не подключён обработчик изображений.");
    $("stop").disabled = !active;
    $("send").disabled = !!active;
    $("clear").disabled = !!active;
    $("prompt").disabled = !!active;
    $("limit").disabled = !!active;
  }
  function dataURL(file, signal) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      const canceled = () => reject(new DOMException("Aborted", "AbortError"));
      if (signal.aborted) { canceled(); return; }
      const abort = () => reader.abort();
      signal.addEventListener("abort", abort, {once:true});
      reader.onloadend = () => signal.removeEventListener("abort", abort);
      reader.onabort = canceled;
      reader.onerror = () => reject(new Error(tr("Could not read the selected file.", "Не удалось прочитать выбранный файл.")));
      reader.onload = () => resolve(reader.result);
      reader.readAsDataURL(file);
    });
  }
  let telemetrySeq = 0;
  async function refreshTelemetry() {
    if (!app || document.getElementById("view-chat").hidden) return;
    const seq = ++telemetrySeq;
    // Status reads must not activate the vision encoder.
    try {
      const r = await fetch("v1/telemetry", {headers:app.headers(), cache:"no-store"});
      if (!r.ok) throw new Error();
      const v = (await r.json()).vision_reader; if (seq!==telemetrySeq || !v) return;
      $("reader").textContent = v.available
        ? tr("Reader: ","Обработчик: ") + [v.implementation, v.state, v.active_device, v.cpu_fallback_active ? "CPU fallback" : ""].filter(Boolean).join(" · ")
        : tr("Reader: not configured.", "Обработчик не настроен.");
    } catch (_) {
      if (seq===telemetrySeq) $("reader").textContent = tr("Reader telemetry unavailable.", "Телеметрия обработчика недоступна.");
    }
  }
  async function send(e) {
    e.preventDefault();
    if (active) return;
    const h = app.health(), prompt = $("prompt").value.trim(), files = [...$("files").files];
    if (!prompt) return;
    const controller = new AbortController();
    active = controller; refresh();
    $("answer").textContent = ""; $("timing").textContent = "";
    let reader = null, flushHandle = 0, pending = "";
    function flush() {
      if (flushHandle) cancelAnimationFrame(flushHandle);
      flushHandle = 0;
      if (pending) { $("answer").append(document.createTextNode(pending)); pending = ""; }
    }
    try {
      if (files.length && !h.images) throw new Error(tr("The selected model does not read images.", "Активная модель не принимает картинки."));
      if (files.length > 8 || files.reduce((n,f) => n + f.size, 0) > 24*mib)
        throw new Error(tr("Select at most 8 images and 24 MiB in total.", "Выбери не более 8 картинок, суммарно до 24 МиБ."));
      if (files.some(f => !f.size || !formats.has(f.type.toLowerCase())))
        throw new Error(tr("Choose a non-empty PNG, JPEG, WebP, BMP or GIF.", "Выбери непустой PNG, JPEG, WebP, BMP или GIF."));
      $("status").textContent = tr("Preparing request…", "Подготовка запроса…");
      const content = [{type:"text", text:prompt}];
      for (const f of files) content.push({type:"image_url",image_url:{url:await dataURL(f, controller.signal)}});
      const limit = Number($("limit").value);
      if (!Number.isInteger(limit) || limit < 1 || limit > 4096) throw new Error(tr("Invalid token limit.", "Неверный лимит токенов."));
      if (controller.signal.aborted) throw new DOMException("Aborted", "AbortError");
      const body = {model:h.model || "strata", messages:[{role:"user",content}], max_tokens:limit, stream:true, stream_options:{include_usage:true}};
      const sent = performance.now();
      $("status").textContent = tr("Waiting for the local server…", "Ожидаю локальный сервер…");
      const res = await fetch("v1/chat/completions",{method:"POST",headers:app.headers(true),body:JSON.stringify(body),signal:controller.signal,cache:"no-store"});
      if (!res.ok) {
        const err = await res.json().catch(() => null);
        throw new Error(err?.error?.message || ("HTTP " + res.status));
      }
      if (!res.body) throw new Error(tr("Streaming is unavailable in this browser.", "Этот браузер не поддерживает потоковое чтение."));
      reader = res.body.getReader();
      const decoder = new TextDecoder();
      let rest = "", done = false, finish = null, first = null, timings = null, count = null;
      function eventLine(line) {
        if (!line.startsWith("data:")) return;
        const data = line.slice(5).trim();
        if (data === "[DONE]") { done = true; return; }
        if (!data) return;
        const chunk = JSON.parse(data); if (chunk.error) throw new Error(chunk.error.message || "Stream error");
        if (chunk.timings) timings = chunk.timings;
        if (chunk.usage) count = chunk.usage.completion_tokens;
        const choice = chunk.choices?.[0], delta = choice?.delta;
        if (choice?.finish_reason) finish = choice.finish_reason;
        if (!delta) return;
        if (delta.content || delta.reasoning_content) {
          if (first === null) first = performance.now() - sent;
          $("status").textContent = delta.content ? tr("Answering…","Ответ…") : tr("Thinking…","Модель думает…");
        }
        if (typeof delta.content === "string" && delta.content) {
          pending += delta.content;
          if (!flushHandle) flushHandle = requestAnimationFrame(flush);
        }
      }
      while (!done) {
        const part = await reader.read();
        rest += part.done ? decoder.decode() : decoder.decode(part.value,{stream:true});
        let p;
        while ((p=rest.indexOf("\n")) >= 0) { const line = rest.slice(0,p); rest=rest.slice(p+1); eventLine(line); }
        if (part.done) { if (rest) eventLine(rest); break; }
      }
      if (!done || !finish) throw new Error(tr("Incomplete stream (no finish and [DONE]).", "Поток оборвался: нет подтверждённого завершения."));
      flush();
      $("status").textContent = finish === "length" ? tr("Output limit reached.","Достигнут лимит ответа.") : tr("Done.","Готово.");
      const metrics = [], num = n => typeof n === "number" && Number.isFinite(n) && n > 0;
      if (first !== null) metrics.push("TTFT (HTTP): " + Math.round(first) + " ms");
      if (num(timings?.prompt_per_second)) metrics.push("prefill: "+timings.prompt_per_second.toFixed(1)+" tok/s");
      if (num(timings?.predicted_per_second)) metrics.push("decode: "+timings.predicted_per_second.toFixed(1)+" tok/s");
      if (Number.isInteger(count)) metrics.push(tr("generated","сгенерировано")+": "+count);
      $("timing").textContent = metrics.join(" · ");
    } catch (err) {
      $("status").textContent = err.name === "AbortError" ? tr("Stopped.", "Остановлено.") : String(err.message || err);
    } finally {
      if (reader) { try { await reader.cancel(); } catch (_) {} reader.releaseLock(); }
      flush(); active = null; refresh(); refreshTelemetry();
    }
  }
  window.HyperChat = {
    init(options) {
      app=options; $("form").addEventListener("submit",send);
      $("stop").onclick=()=>active?.abort();
      $("clear").onclick=()=>{ for(const k of ["prompt","files"]) $(k).value=""; for(const k of ["answer","status","timing"]) $(k).textContent=""; };
      refresh();
    },
    refresh, refreshTelemetry, busy:()=>!!active
  };
})();
