import { useState } from "react";
import { INSTALL, examples, flags } from "./content.ts";
import { highlight, type Lang } from "./highlight.tsx";

function useCopy(text: string) {
  const [copied, setCopied] = useState(false);
  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
    }
  }
  return { copied, copy };
}

export function InstallLine() {
  const { copied, copy } = useCopy(INSTALL);
  return (
    <div className="flex max-w-[460px]">
      <code className="flex h-11 min-w-0 flex-1 items-center overflow-x-auto whitespace-nowrap rounded-l-ui border border-r-0 border-rule bg-white px-3.5 text-[15px] text-ink shadow-[inset_0_1px_2px_rgb(0_0_0/0.08)]">
        <span className="whitespace-pre">{highlight(INSTALL)}</span>
      </code>
      <button
        type="button"
        onClick={copy}
        aria-live="polite"
        className="btn w-[76px] justify-center rounded-l-none px-0"
      >
        {copied ? "Copied" : "Copy"}
      </button>
    </div>
  );
}

export function CodeBlock({ code, lang = "sh" }: { code: string; lang?: Lang }) {
  const { copied, copy } = useCopy(code);
  return (
    <div className="relative">
      <pre className="codeblock">
        <code>
          {highlight(code, lang)}
        </code>
      </pre>
      <button
        type="button"
        onClick={copy}
        aria-live="polite"
        className="btn absolute right-2 top-2 h-7 px-3 text-[14px]"
      >
        {copied ? "Copied" : "Copy"}
      </button>
    </div>
  );
}

export default function Quickstart() {
  const [active, setActive] = useState(0);
  const example = examples[active];

  return (
    <section id="quickstart" className="container pb-20">
      <h2 className="border-b border-rule pb-3 text-[30px] font-bold">
        Quickstart
      </h2>

      <div className="mt-7 grid gap-x-12 gap-y-6 md:grid-cols-[4fr_7fr]">
        <div>
          <p>
            Install Lucid2 with search, PyTorch and Hugging Face support.
          </p>
          <div className="mt-4">
            <InstallLine />
          </div>
          <p className="mt-6">
            Run a study from a local checkpoint or a Hub model ID. Inspect its
            ranking with <code>lucid2 trials lucid2_work</code>.
          </p>
        </div>

        <div className="min-w-0">
          <div role="tablist" aria-label="Ways to run Lucid2" className="tabs">
            {examples.map((e, i) => (
              <button
                key={e.tab}
                role="tab"
                type="button"
                id={`tab-${i}`}
                aria-selected={i === active}
                aria-controls="example-panel"
                onClick={() => setActive(i)}
                className="tab"
              >
                {e.tab}
              </button>
            ))}
          </div>
          <div
            id="example-panel"
            role="tabpanel"
            aria-labelledby={`tab-${active}`}
            className="rounded-b-ui border border-t-0 border-rule bg-white p-4"
          >
            <p className="mb-3 text-[16px]">{example.note}</p>
            <CodeBlock code={example.code} lang={example.tab === "Python" ? "py" : "sh"} />
          </div>
        </div>
      </div>

      <h3 className="mt-12 text-[21px] font-semibold">Handy flags</h3>
      <div className="panel mt-4">
        <div className="overflow-x-auto">
          <table className="table table-striped table-hover min-w-[640px]">
            <thead>
              <tr>
                <th scope="col">Flag</th>
                <th scope="col">What it does</th>
              </tr>
            </thead>
            <tbody>
              {flags.map((f) => (
                <tr key={f.flag}>
                  <th scope="row" className="whitespace-nowrap">
                    <code>{f.flag}</code>
                  </th>
                  <td>{f.what}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="panel-footer">
          Every stage can also be run individually for multi-GPU setups or
          custom architectures. See <code>lucid2 --help</code>.
        </div>
      </div>
    </section>
  );
}
