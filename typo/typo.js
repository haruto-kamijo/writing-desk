/*
 * 誤字の確かめ（ページの中だけで動く）
 * モデル：sbintuitions/ja-typo-detector-modernbert-ja-base-70m（MIT）を ONNX にして int8 に縮めたもの（build/ で作る）
 * 実行：onnxruntime-web 1.20.1（wasm・1 スレッド）。トークナイザーは transformers.js 3.2.4
 * Artifact のページは CDN から wasm やモデルを取れないので、実行ファイルとモデルはページと一緒に置く。
 * 1 ファイル 15MB までなので、モデルは 5 つに分けて置き、ここでつなぐ。
 * 返すのは「誤字かもしれない場所」だけで、直した文は作らない（直すのは書き手）。
 */
const BASE = new URL("./", import.meta.url).href;
const PARTS = 5;
const THRESHOLD = 0.7; // 作者の書きなぐり（26 文）で、実際の誤字 2 つを拾い余計な指摘が 0 だった値
const LABEL = {
  deletion: "字が抜けているかも",
  insertion_a: "余計な字があるかも",
  insertion_b: "余計な字があるかも",
  "kanji-conversion_a": "変換ちがいかも",
  "kanji-conversion_b": "変換ちがいかも",
  substitution: "字の取りちがえかも",
  transposition: "字の順番が入れかわっているかも",
  others: "誤字かも",
};
const SENTENCE = /[^\n。！？]+[。！？]*/g;
// 表記の決まり（日本語と英字・数字の間に空白を入れない）。モデルでは拾えないので規則で見る
const JA = "ぁ-んァ-ヶー一-龠々〆〇";
const SPACE_RULE = new RegExp(`(?<=[${JA}])[ \\u3000]+(?=[A-Za-z0-9])|(?<=[A-Za-z0-9])[ \\u3000]+(?=[${JA}])`, "g");

let loading = null;

async function load(onStatus) {
  const t0 = performance.now();
  onStatus && onStatus("誤字のモデルを読み込んでいます…（初回は数秒）");
  const ort = await import(BASE + "lib/ort.wasm.min.mjs");
  ort.env.wasm.wasmPaths = BASE + "lib/";
  ort.env.wasm.numThreads = 1;
  const tf = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.2.4/dist/transformers.min.js");
  const get = (p, kind) => fetch(BASE + p).then((r) => { if (!r.ok) throw new Error(p + " " + r.status); return r[kind](); });
  const [tj, tc, ...parts] = await Promise.all([
    get("model/tokenizer.json", "json"), get("model/tokenizer_config.json", "json"),
    ...Array.from({ length: PARTS }, (_, i) => get(`model/model.q8.part${i}.wasm`, "arrayBuffer")),
  ]);
  const buf = new Uint8Array(parts.reduce((n, p) => n + p.byteLength, 0));
  let o = 0; for (const p of parts) { buf.set(new Uint8Array(p), o); o += p.byteLength; }
  const sess = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"] });
  const tok = new tf.PreTrainedTokenizer(tj, tc);
  const special = new Set(tok.all_special_ids);
  const labels = ["OK", "deletion", "insertion_a", "insertion_b", "kanji-conversion_a", "kanji-conversion_b", "substitution", "transposition", "others"];

  // transformers.js は文字の位置を返さないので、トークンを本文に順に当てて位置を出す
  const offsetsOf = (text, ids) => {
    const out = []; let cur = 0; let bytes = [];
    for (const id of ids) {
      if (special.has(id)) { out.push([0, 0]); continue; }
      const t = tok.model.convert_ids_to_tokens([id])[0];
      const m = /^<0x([0-9A-F]{2})>$/.exec(t);
      if (m) {
        bytes.push(parseInt(m[1], 16));
        const s = new TextDecoder().decode(new Uint8Array(bytes));
        if (!s.includes("\uFFFD")) { const i = text.indexOf(s, cur); out.push(i >= 0 ? [i, i + s.length] : [cur, cur]); if (i >= 0) cur = i + s.length; bytes = []; }
        else out.push([cur, cur]);
        continue;
      }
      let piece = t.replace(/▁/g, " ");
      let i = text.indexOf(piece, cur);
      if (i < 0 && piece.startsWith(" ")) { piece = piece.slice(1); i = text.indexOf(piece, cur); }
      if (i < 0 || !piece) { out.push([cur, cur]); continue; }
      out.push([i, i + piece.length]); cur = i + piece.length;
    }
    return out;
  };

  const sentence = async (text) => {
    const ids = tok.encode(text);
    const n = ids.length;
    const r = await sess.run({
      input_ids: new ort.Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, n]),
      attention_mask: new ort.Tensor("int64", new BigInt64Array(n).fill(1n), [1, n]),
    });
    const lg = r.logits.data; const C = lg.length / n;
    const offs = offsetsOf(text, ids);
    const found = [];
    for (let k = 0; k < n; k++) {
      const row = Array.from(lg.subarray(k * C, k * C + C));
      const mx = Math.max(...row); const ex = row.map((v) => Math.exp(v - mx)); const sum = ex.reduce((x, y) => x + y, 0);
      const p = 1 - ex[0] / sum; const [a, b] = offs[k];
      if (a >= b || p < THRESHOLD) continue;
      let best = 1; for (let c = 2; c < C; c++) if (row[c] > row[best]) best = c;
      const last = found[found.length - 1];
      if (last && a <= last.end) { if (p > last.p) { last.p = p; last.kind = labels[best]; } last.end = Math.max(last.end, b); }
      else found.push({ start: a, end: b, p, kind: labels[best] });
    }
    return found;
  };
  onStatus && onStatus("誤字のモデルを読み込みました（" + ((performance.now() - t0) / 1000).toFixed(1) + " 秒）");
  return { sentence };
}

/* 文章全体を文に分けて確かめる。返す位置は文章全体の中の位置 */
export async function checkTypos(text, onStatus) {
  if (!loading) loading = load(onStatus).catch((e) => { loading = null; throw e; });
  const m = await loading;
  const t0 = performance.now();
  const out = [];
  for (const s of text.matchAll(SENTENCE)) {
    const body = s[0];
    if (!body.trim()) continue;
    for (const f of await m.sentence(body)) out.push({ ...f, start: s.index + f.start, end: s.index + f.end, by: "model", label: LABEL[f.kind] || LABEL.others });
  }
  for (const s of text.matchAll(SPACE_RULE)) out.push({ start: s.index, end: s.index + s[0].length, p: 1, kind: "space", by: "rule", label: "日本語と英数字の間の空白（表記の決まり）" });
  out.sort((x, y) => x.start - y.start);
  return { found: out, ms: Math.round(performance.now() - t0) };
}
