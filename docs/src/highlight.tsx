import type { ReactNode } from "react";

export type Lang = "sh" | "py" | "toml" | "text";

export function toLang(name: string | undefined): Lang {
  if (name === "bash" || name === "sh" || name === "shell") return "sh";
  if (name === "python" || name === "py") return "py";
  if (name === "toml") return "toml";
  return "text";
}

const GRAMMAR: Record<Exclude<Lang, "text">, RegExp> = {
  sh: /(?<com>(?<![^\s])#.*$)|(?<str>"[^"]*"|'[^']*')|(?<cmd>(?<![\w./-])(?:lucid2|pip|llama-server)(?=\s))|(?<flag>(?<![\w./-])--?[A-Za-z][\w-]*)|(?<punc>\\$)/g,
  py: /(?<com>#.*$)|(?<str>"[^"]*"|'[^']*')|(?<flag>@[\w.]+|\b[A-Za-z_]\w*(?==[^=]))|(?<kw>\b(?:import|from|as|class|def|return|if|else|for|in|lambda|not|and|or|None|True|False)\b)|(?<fn>\b[A-Za-z_]\w*(?=\())/g,
  toml: /(?<com>#.*$)|(?<str>"[^"]*")|(?<kw>^\[[^\]]+\])|(?<flag>^[A-Za-z_][\w-]*(?=\s*=))|(?<fn>\b(?:true|false|\d+(?:\.\d+)?)\b)/g,
};

function highlightLine(line: string, lang: Lang, key: number): ReactNode[] {
  if (lang === "text") return [line];
  const out: ReactNode[] = [];
  let last = 0;
  for (const m of line.matchAll(GRAMMAR[lang])) {
    const kind = Object.entries(m.groups ?? {}).find(([, v]) => v !== undefined)?.[0];
    if (!kind) continue;
    if (m.index > last) out.push(line.slice(last, m.index));
    out.push(
      <span key={`${key}-${m.index}`} className={`tok-${kind}`}>
        {m[0]}
      </span>,
    );
    last = m.index + m[0].length;
  }
  if (last < line.length) out.push(line.slice(last));
  return out;
}

export function highlight(code: string, lang: Lang = "sh"): ReactNode[] {
  const lines = code.split("\n");
  return lines.flatMap((line, i) => [
    ...highlightLine(line, lang, i),
    i < lines.length - 1 ? "\n" : "",
  ]);
}
