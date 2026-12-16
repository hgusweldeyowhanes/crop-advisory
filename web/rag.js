/* BM25 over the extension cards. Same tokenizer and formula as src/cropadv/rag.py. */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.BunaRag = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  function tokenize(text) {
    const raw = [];
    let buf = "";
    const source = text.toLowerCase();
    for (const char of source) {
      const code = char.codePointAt(0);
      const ethiopic = code >= 0x1200 && code <= 0x137f;
      if (/[0-9a-z]/i.test(char) || ethiopic) buf += char;
      else if (buf) {
        raw.push(buf);
        buf = "";
      }
    }
    if (buf) raw.push(buf);
    const tokens = [];
    raw.forEach((token) => {
      tokens.push(token);
      const syllabic = [...token].every((char) => {
        const code = char.codePointAt(0);
        return code >= 0x1200 && code <= 0x137f;
      });
      if (syllabic && [...token].length >= 4) tokens.push([...token].slice(0, -1).join(""));
    });
    return tokens;
  }

  function chunksFrom(manuals) {
    const rows = [];
    manuals.cards.forEach((card) => {
      const sections = [
        ["signs", "signs_en", "en"],
        ["signs", "signs_am", "am"],
        ["organic", "organic_en", "en"],
        ["organic", "organic_am", "am"],
        ["chemical", "chemical_en", "en"],
        ["chemical", "chemical_am", "am"],
        ["safety", "safety_en", "en"],
        ["safety", "safety_am", "am"],
      ];
      sections.forEach(([section, key, lang]) => {
        const title = lang === "en" ? card.name_en : card.name_am;
        const lines = Array.isArray(card[key]) ? card[key] : [card[key]];
        lines.forEach((line) => {
          rows.push({
            id: card.id,
            section,
            lang,
            text: `${title}. ${line}`,
            title_en: card.name_en,
            title_am: card.name_am,
          });
        });
      });
    });
    return rows;
  }

  function build(manuals) {
    const rows = chunksFrom(manuals);
    const docs = rows.map((row) => tokenize(row.text));
    const df = {};
    docs.forEach((doc) => {
      new Set(doc).forEach((token) => {
        df[token] = (df[token] || 0) + 1;
      });
    });
    const count = Math.max(docs.length, 1);
    const idf = {};
    Object.keys(df).forEach((token) => {
      idf[token] = Math.log(1 + (count - df[token] + 0.5) / (df[token] + 0.5));
    });
    const avgdl = docs.reduce((sum, doc) => sum + doc.length, 0) / count;
    return { manuals, rows, docs, idf, avgdl };
  }

  function search(index, query, limit) {
    const queryTokens = tokenize(query);
    const k1 = 1.2;
    const b = 0.75;
    const ranked = [];
    index.docs.forEach((doc, docIndex) => {
      if (!doc.length || !queryTokens.length) return;
      const counts = {};
      doc.forEach((token) => {
        counts[token] = (counts[token] || 0) + 1;
      });
      let score = 0;
      queryTokens.forEach((token) => {
        const freq = counts[token];
        if (!freq || index.idf[token] === undefined) return;
        const denom = freq + k1 * (1 - b + (b * doc.length) / index.avgdl);
        score += index.idf[token] * ((freq * (k1 + 1)) / denom);
      });
      if (score > 0) ranked.push({ score, docIndex });
    });
    ranked.sort((left, right) => right.score - left.score || left.docIndex - right.docIndex);
    return ranked.slice(0, limit || 5).map((hit) => ({
      ...index.rows[hit.docIndex],
      score: Math.round(hit.score * 1e6) / 1e6,
    }));
  }

  function cardFor(index, label) {
    return index.manuals.cards.find((card) => card.id === label) || null;
  }

  return { tokenize, build, search, cardFor };
});
