/* ReviewSense - bộ phân tích chạy trong trình duyệt (và Node, để kiểm tra).
 * Bản chuyển từ src/preprocess.py, src/normalizer.py và TF-IDF + Logistic Regression (scikit-learn).
 * Khác bản Python ở một chỗ: tách từ bằng khớp dài nhất trên danh sách từ ghép do underthesea tạo ra
 * trên tập huấn luyện, thay cho mô hình CRF của underthesea.
 * Dữ liệu (từ điển, mô hình) do src/browser_model.py đóng gói.
 */
(function (root) {
  "use strict";
  const W = "\\p{L}\\p{N}_";                 // tương đương \w của Python (unicode)
  const B0 = `(?<![${W}])`, B1 = `(?![${W}])`;
  const re = (s, f = "gu") => new RegExp(s, f);
  const escapeRe = s => s.replace(/[.*+?^${}()|[\]\\\/]/g, "\\$&");
  const DOT = "ʘ";
  const VI_MARKS = new Set("àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ");
  const hasDiacritics = w => { for (const c of w) if (VI_MARKS.has(c)) return true; return false; };
  const isNum = t => t != null && /^\d+([.,]\d+)?$/.test(t);

  const URL_RE = /https?:\/\/\S+|www\.\S+/gu;
  const EMAIL_RE = re(`[${W}.%+-]+@[${W}.-]+\\.[a-z]{2,}${B1}`);
  const PHONE_RE = /(?<!\d)(?:\+?84|0)\d{8,10}(?!\d)/gu;
  const DECIMAL_RE = /(?<=\d)[.,](?=\d)/gu;
  const SENT_RE = /[^.!?\n]+[.!?]*/gu;
  const JUNK_RE = /[^\p{L}\p{N}_\s]|_/gu;
  const PERCENT_RE = /(\d)\s?%/gu;
  const CONTRAST_RE = re(`\\s+(?=(?:nhưng mà|nhưng|tuy nhiên|tuy vậy|có điều|mỗi tội|chỉ tội|bù lại|nhung ma|nhung|tuy nhien|tuy vay|co dieu|moi toi|chi toi|bu lai)${B1})`, "giu");
  const EMOJI_RE = /\p{Regional_Indicator}{2}|[#*0-9]️?⃣|\p{Extended_Pictographic}(?:️|\p{Emoji_Modifier})*(?:‍\p{Extended_Pictographic}(?:️|\p{Emoji_Modifier})*)*/gu;
  const LAUGH = re(`${B0}(k{2,}|(?:ha){2,}h?|(?:hi){2,}|(?:he){2,}|(?:hj){2,}|(?:ke){2,}|kaka|hí hí|he he|hi hi|ha ha)${B1}`);
  const CRY = re(`${B0}((?:hu){2,}|hic+|hix+|hjx+)${B1}`);
  const SIGH = re(`${B0}(haiz+|hazz+|haizz+a?)${B1}`);
  const UNITS = [
    [re(`(\\d)k${B1}`), "$1 nghìn"], [re(`(\\d)\\s?tr(\\d)${B1}`), "$1 triệu $2"], [re(`(\\d)\\s?tr${B1}`), "$1 triệu"],
    [re(`(\\d)\\s?h${B1}`), "$1 giờ"], [re(`(\\d)\\s?p${B1}`), "$1 phút"], [re(`(\\d)\\s?đ${B1}`), "$1 đồng"],
  ];
  const ELONG = /(\p{L})\1{2,}/u, ELONG_G = /(\p{L})\1{2,}/gu, DOUBLE_END = /(\p{L})\1$/u;
  const TOKEN_RE = /[\p{L}\p{N}_]{2,}|[!?]/gu;

  const S = a => new Set(a);
  const MODEL_WORDS = S(["galaxy", "samsung", "ss", "oppo", "vivo", "realme", "iphone", "ip", "note", "redmi", "nokia", "dòng", "con", "type", "typ", "cổng", "loại", "vsmart"]);
  const KNOW = S(["không", "chưa", "chả", "chẳng", "ai", "đâu", "có", "đã", "cho", "muốn", "cần"]);
  const ADVISE = S(["viên", "bạn", "anh", "chị", "em", "được", "đã", "nhờ"]);
  const PASSWORD = S(["quên", "đổi", "nhập", "đặt", "mở", "sai"]);
  const CUSTOMER = S(["sóc", "vụ", "quý", "với", "cho", "của"]);
  const PRICE = S(["giá", "hết", "mất", "tốn", "bán", "được"]);
  const SCREEN = S(["đẹp", "nét", "to", "lớn", "nhỏ", "độ", "rộng", "sáng", "tối", "bị", "cảm", "hiển", "amoled", "tràn", "cong", "xấu", "hơi", "thì", "khá", "rất"]);
  const RULES = {
    k: (p) => isNum(p) && p.length <= 3 ? "nghìn" : "không",
    kg: (p) => isNum(p) ? "kg" : "không",
    bt: (p) => KNOW.has(p) ? "biết" : "bình thường",
    m: (p, n) => isNum(p) || isNum(n) ? "m" : "mình",
    h: () => "giờ",
    tr: (p, n) => isNum(p) ? "triệu" : n === "ơi" ? "trời" : "tr",
    p: (p) => isNum(p) ? "phút" : "p",
    s: (p, n) => MODEL_WORDS.has(p) || isNum(p) || isNum(n) ? "s" : "sao",
    a: (p, n) => MODEL_WORDS.has(p) || isNum(n) ? "a" : "anh",
    c: (p, n) => MODEL_WORDS.has(p) || isNum(n) || isNum(p) ? "c" : "chị",
    t: (p, n) => isNum(p) || isNum(n) ? "t" : "tôi",
    v: (p, n) => isNum(n) || isNum(p) ? "v" : "vậy",
    tv: (p) => ADVISE.has(p) ? "tư vấn" : "tivi",
    mk: (p) => PASSWORD.has(p) ? "mật khẩu" : "mình",
    kh: (p) => CUSTOMER.has(p) ? "khách hàng" : "không",
    ss: (p, n) => ["với", "vs", "thì"].includes(n) ? "so sánh" : "samsung",
    km: (p) => isNum(p) ? "km" : "khuyến mãi",
    not: (p, n) => n && /^\d/.test(n) ? "note" : "không",
    bn: (p, n) => PRICE.has(p) || ["tiền", "vậy"].includes(n) ? "bao nhiêu" : "bạn",
    mh: (p, n) => SCREEN.has(n) || ["cái", "thêm", "phần"].includes(p) ? "màn hình" : "mình",
    ht: (p, n) => ["thể", "nhờ", "viên", "được"].includes(p) || ["đổi", "giúp", "khách"].includes(n) ? "hỗ trợ" : "hiện tại",
    free: (p, n) => ["fire", "frie"].includes(n) ? "free" : "miễn phí",
    cam: (p, n) => n === "ơn" ? "cảm" : (["kết", "đoan"].includes(n) || p === "màu") ? "cam" : "camera",
    bh: (p) => ["không", "chưa", "chẳng", "chả"].includes(p) ? "bao giờ" : "bảo hành",
  };

  function create(B) {
    /* ---------- emoji ---------- */
    const emojiMap = new Map();
    for (const [word, chars] of Object.entries(B.emoji.words)) for (const ch of chars.split(/\s+/).filter(Boolean)) {
      emojiMap.set(ch, word); emojiMap.set(ch.replace(/️/g, ""), word);
    }
    const emoticons = Object.entries(B.emoji.emoticons).flatMap(([w, items]) => items.map(e => [e, w]))
      .sort((a, b) => b[0].length - a[0].length)
      .map(([e, w]) => [re(`(?<![${W}/])${escapeRe(e)}+(?![${W}])`), w]);
    function replaceEmoji(text) {
      text = text.replace(EMOJI_RE, ch => { const w = emojiMap.get(ch) || emojiMap.get(ch.replace(/️/g, "")); return w ? ` ${w} ` : " "; });
      for (const [pat, w] of emoticons) text = text.replace(pat, ` ${w} `);
      return text;
    }

    /* ---------- teencode ---------- */
    const table = B.teencode.table, phrases = B.teencode.phrases;
    const phraseKeys = Object.keys(phrases).sort((a, b) => b.length - a.length);
    const phraseRe = phraseKeys.length ? re(`(?<![${W}])(${phraseKeys.map(escapeRe).join("|")})(?![${W}])`) : null;
    const D = B.diacritic, cand = D.candidates, bigram = D.bigram, ctxTotal = D.context_total;
    const vocab = new Set(); for (const forms of Object.values(cand)) for (const w of Object.keys(forms)) vocab.add(w);
    const known = t => Object.prototype.hasOwnProperty.call(table, t) || Object.prototype.hasOwnProperty.call(RULES, t) || vocab.has(t);
    function shorten(tok) {
      if (!ELONG.test(tok) && !DOUBLE_END.test(tok)) return tok;
      if (known(tok)) return tok;
      const two = tok.replace(ELONG_G, "$1$1");
      if (two !== tok && known(two)) return two;
      const one = tok.replace(ELONG_G, "$1");
      if (one !== tok) { const tr = one.replace(DOUBLE_END, "$1"); return tr !== one && known(tr) && !known(one) ? tr : one; }
      const tr = tok.replace(DOUBLE_END, "$1");
      return vocab.size && known(tr) ? tr : tok;
    }
    function teencode(text) {
      text = text.replace(LAUGH, " cười ").replace(CRY, " buồn ").replace(SIGH, " chán ");
      for (const [pat, rep] of UNITS) text = text.replace(pat, rep);
      if (phraseRe) text = text.replace(phraseRe, m => phrases[m]);
      const toks = text.split(/\s+/).filter(Boolean), out = [];
      toks.forEach((tok, i) => {
        const nw = shorten(tok);
        const prev = out.length ? out[out.length - 1].split(" ").pop() : null, nxt = i + 1 < toks.length ? toks[i + 1] : null;
        out.push(Object.prototype.hasOwnProperty.call(RULES, nw) ? RULES[nw](prev, nxt)
          : Object.prototype.hasOwnProperty.call(table, nw) ? table[nw] : nw);
      });
      return out.join(" ");
    }

    /* ---------- khôi phục dấu (bigram + Viterbi) ---------- */
    const LAM = 0.7, ALPHA = 0.1, nCand = Object.keys(cand).length;
    const rarePlain = new Set(D.rare_plain);
    const pUni = (w, base) => (((cand[base] || {})[w] || 0) + ALPHA) / (D.unigram_total + ALPHA * nCand);
    function score(prev, w, base) {
      const pu = pUni(w, base);
      if (prev == null || !bigram[prev]) return Math.log(pu);
      const pb = (bigram[prev][w] || 0) / ctxTotal[prev];
      return Math.log(LAM * pb + (1 - LAM) * pu);
    }
    function looksUnaccented(toks) {
      const words = toks.filter(t => /^\p{L}+$/u.test(t) && [...t].length >= 2);
      if (words.length < 4) return false;
      return words.filter(hasDiacritics).length / words.length <= 0.1;
    }
    function decode(toks, only) {
      const lattice = toks.map((t, i) => {
        const forms = (only == null || only.has(i)) && !hasDiacritics(t) ? cand[t] : null;
        return forms ? Object.keys(forms) : [t];
      });
      const best = [new Map(lattice[0].map(w => [w, [score(null, w, toks[0]), null]]))];
      for (let i = 1; i < toks.length; i++) {
        const layer = new Map();
        for (const w of lattice[i]) {
          let bs = -Infinity, bp = null;
          for (const p of lattice[i - 1]) { const s = best[i - 1].get(p)[0] + score(p, w, toks[i]); if (s > bs) { bs = s; bp = p; } }
          layer.set(w, [bs, bp]);
        }
        best.push(layer);
      }
      let word = null, bs = -Infinity;
      for (const [w, [s]] of best[best.length - 1]) if (s > bs) { bs = s; word = w; }
      const path = [word];
      for (let i = toks.length - 1; i > 0; i--) { word = best[i].get(word)[1]; path.push(word); }
      return path.reverse();
    }
    function restore(text) {
      const toks = text.split(/\s+/).filter(Boolean);
      if (!toks.length) return text;
      if (looksUnaccented(toks)) return decode(toks, null).join(" ");
      const only = new Set(); toks.forEach((t, i) => { if (rarePlain.has(t)) only.add(i); });
      return only.size ? decode(toks, only).join(" ") : text;
    }

    /* ---------- tách từ: khớp dài nhất trên từ ghép ---------- */
    const compounds = new Set(B.compounds); let maxLen = 1;
    for (const c of B.compounds) maxLen = Math.max(maxLen, c.split(" ").length);
    function segment(text) {
      const toks = text.split(" ").filter(Boolean), out = [];
      for (let i = 0; i < toks.length;) {
        let taken = 1;
        for (let n = Math.min(maxLen, toks.length - i); n >= 2; n--) if (compounds.has(toks.slice(i, i + n).join(" "))) { taken = n; break; }
        out.push(toks.slice(i, i + taken).join("_")); i += taken;
      }
      return out.join(" ");
    }

    /* ---------- toàn bộ tiền xử lý (preprocess_pipeline) ---------- */
    function basicClean(text) {
      return String(text ?? "").normalize("NFC").toLowerCase().replace(URL_RE, " ").replace(EMAIL_RE, " ").replace(PHONE_RE, " ").replace(/…/g, ".");
    }
    function splitSentences(text) {
      const out = [];
      for (const piece of text.replace(DECIMAL_RE, DOT).match(SENT_RE) || []) {
        const body0 = piece.replace(/[.!?]+$/u, ""), tail = piece.slice(body0.length);
        const mark = tail.includes("?") ? "?" : tail.includes("!") ? "!" : ".";
        const body = body0.split(DOT).join(".").trim();
        if (body) out.push([body, mark]);
      }
      return out;
    }
    const stripPunct = s => s.replace(DECIMAL_RE, DOT).replace(PERCENT_RE, "$1 phần trăm").replace(JUNK_RE, " ").split(DOT).join(".").replace(/\s+/gu, " ").trim();
    function preprocess(text, { seg = true, keepMarks = true } = {}) {
      const sents = splitSentences(replaceEmoji(basicClean(text))), pieces = [];
      sents.forEach(([body, mark], i) => {
        body = restore(teencode(stripPunct(body)));
        if (!body) return;
        if (seg) body = segment(body);
        const last = i === sents.length - 1;
        pieces.push(!keepMarks || (last && mark === ".") ? body : `${body} ${mark}`);
      });
      return pieces.join(" ");
    }
    const countWords = clean => clean.split(/\s+/).filter(t => /[\p{L}\p{N}]/u.test(t)).length;

    /* ---------- TF-IDF + hồi quy logistic ---------- */
    const index = new Map(B.tfidf.vocab.map((t, i) => [t, i])), idf = B.tfidf.idf, coef = B.lr.coef, b0 = B.lr.intercept;
    function features(clean) {
      const toks = clean.match(TOKEN_RE) || [], tf = new Map();
      const add = g => { const j = index.get(g); if (j != null) tf.set(j, (tf.get(j) || 0) + 1); };
      toks.forEach(add); for (let i = 0; i + 1 < toks.length; i++) add(toks[i] + " " + toks[i + 1]);
      let norm = 0; const x = [];
      for (const [j, c] of tf) { const v = c * idf[j]; x.push([j, v]); norm += v * v; }
      norm = Math.sqrt(norm) || 1;
      return x.map(([j, v]) => [j, v / norm]);
    }
    function predict(text) {
      const processed = preprocess(text), n = countWords(processed);
      if (n < B.min_words) return { skipped: true, label: null, confidence: null, probabilities: null, processed, numWords: n };
      const x = features(processed);
      const z = coef.map((row, k) => x.reduce((s, [j, v]) => s + row[j] * v, b0[k]));
      const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), sum = e.reduce((a, b) => a + b, 0), p = e.map(v => v / sum);
      const k = p.indexOf(Math.max(...p));
      // Đóng góp của từng đặc trưng vào nhãn được chọn so với trung bình hai nhãn còn lại.
      const others = [0, 1, 2].filter(c => c !== k);
      const contrib = x.map(([j, v]) => ({ term: B.tfidf.vocab[j].replace(/_/g, " "), w: v * (coef[k][j] - (coef[others[0]][j] + coef[others[1]][j]) / 2) }))
        .sort((a, b) => b.w - a.w);
      return { skipped: false, label: B.classes[k], labelIndex: k, confidence: p[k],
               probabilities: Object.fromEntries(B.classes.map((c, i) => [c, p[i]])), processed, numWords: n,
               support: contrib.filter(c => c.w > 0).slice(0, 6), against: contrib.filter(c => c.w < 0).reverse().slice(0, 4) };
    }

    /* ---------- tách vế (split_units) ---------- */
    function splitUnits(text, minWords = 2) {
      const units = [];
      const t = String(text).normalize("NFC").replace(/(?<=\d)[.,](?=\d)/gu, DOT);
      for (const piece0 of t.match(SENT_RE) || []) {
        const piece = piece0.split(DOT).join(".").trim();
        for (const c of piece.split(CONTRAST_RE).map(s => s.trim()).filter(Boolean))
          if (c.split(/\s+/).length >= minWords) units.push(c.replace(/^[ ,;:\-.]+|[ ,;:\-.]+$/gu, ""));
      }
      return units;
    }

    /* ---------- khía cạnh (detect_aspects) ---------- */
    const A = B.aspects || null, aspectRe = {}, weakRe = {};
    const mk = words => re(`(?<![${W}])(?<!đánh )(?:${words.slice().sort((a, b) => b.length - a.length).map(escapeRe).join("|")})(?![${W}])`, "u");
    if (A) {
      for (const [code, words] of Object.entries(A.words)) { const strong = words.filter(w => !A.weak[w]); if (strong.length) aspectRe[code] = mk(strong); }
      for (const w of Object.keys(A.weak)) weakRe[w] = mk([w]);
    }
    function detectAspects(norm) {
      if (!A) return [];
      const text = " " + norm.replace(/_/g, " ") + " ";
      const found = Object.keys(A.words).filter(c => aspectRe[c] && aspectRe[c].test(text));
      for (const [w, [code, blockers]] of Object.entries(A.weak))
        if (!found.includes(code) && weakRe[w].test(text) && !blockers.some(b => found.includes(b))) found.push(code);
      return Object.keys(A.words).filter(c => found.includes(c));
    }
    function analyze(text) {
      const whole = predict(text);
      const units = splitUnits(text);
      const clauses = (units.length ? units : [String(text).trim()]).map(u => {
        const r = predict(u);
        return { text: u, ...r, aspects: detectAspects(preprocess(u, { seg: false, keepMarks: false })) };
      });
      return { ...whole, clauses };
    }

    return { preprocess, predict, analyze, splitUnits, detectAspects, countWords };
  }

  const api = { create };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.RSEngine = api;
})(typeof window !== "undefined" ? window : globalThis);
