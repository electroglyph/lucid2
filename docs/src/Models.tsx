import { useEffect } from "react";
import { Link } from "react-router";
import { CodeBlock } from "./Quickstart.tsx";
import { COLLECTION_URL, architectures, models } from "./content.ts";

export default function Models() {
  useEffect(() => {
    document.title = "Models - Lucid2";
    return () => {
      document.title = "Lucid2 - abliteration toolkit for open-weights LLMs";
    };
  }, []);

  return (
    <div className="container pb-20 pt-10">
      <header className="grid items-end gap-x-12 gap-y-5 border-b border-rule pb-6 md:grid-cols-[1fr_auto]">
        <div>
          <h1 className="text-[34px] font-bold">Models</h1>
          <p className="mt-3 max-w-[68ch] text-[18px]">
            Historical models released by the upstream project. Check each model card for available files. For current S³ support, see the{" "}
            <Link to="/docs/formats-and-baking">format guide</Link>.
          </p>
        </div>
        <a href={COLLECTION_URL} className="btn btn-primary">
          Browse the collection on Hugging Face
        </a>
      </header>

      <div className="panel mt-8">
        <div className="overflow-x-auto">
          <table className="table table-striped min-w-[820px]">
            <thead>
              <tr>
                <th scope="col">Model</th>
                <th scope="col">Architecture</th>
                <th scope="col">Preset</th>
                <th scope="col">Download</th>
              </tr>
            </thead>
            <tbody>
              {models.map((m) => (
                <tr key={m.name}>
                  <th scope="row">
                    {m.name}
                    <div className="text-[14.5px] font-normal text-muted">
                      from <a href={m.baseUrl}>{m.base}</a>
                    </div>
                  </th>
                  <td>{architectures[m.arch].label}</td>
                  <td>
                    <code>{m.preset}</code>
                  </td>
                  <td className="whitespace-nowrap">
                    <a href={m.ggufUrl} className="btn h-8 px-3 text-[14.5px]">
                      GGUF + LoRA
                    </a>{" "}
                    <a href={m.nativeUrl} className="btn h-8 px-3 text-[14.5px]">
                      Native model
                    </a>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="panel-footer">
          Native models are BF16, FP8, or NVFP4/MXFP8, baked with
          error-diffusion rounding. All repositories are published under{" "}
          <a href="https://huggingface.co/mrfakename">mrfakename</a> on Hugging
          Face.
        </div>
      </div>

      <div className="mt-12 grid gap-x-12 gap-y-10 md:grid-cols-2">
        <section>
          <h2 className="text-[21px] font-semibold">Architectures covered</h2>
          <dl className="mt-4 space-y-4">
            {Object.entries(architectures).map(([key, a]) => (
              <div key={key}>
                <dt className="font-semibold text-ink">{a.label}</dt>
                <dd>
                  {a.note}{" "}
                  <span className="text-muted">
                    {models
                      .filter((m) => m.arch === key)
                      .map((m) => m.name)
                      .join(", ")}
                    .
                  </span>
                </dd>
              </div>
            ))}
          </dl>
        </section>

        <section>
          <h2 className="text-[21px] font-semibold">
            Using the standalone LoRA
          </h2>
          <p className="mt-4">
            If a release includes a GGUF adapter, load it with a compatible stock
            quantization of the same base. Current S³ exports use the{" "}
            <Link to="/docs/export#optional-peft-export">PEFT adapter format</Link>.
          </p>
          <div className="mt-4">
            <CodeBlock
              code={`llama-server -m ./stock.gguf \\
  --lora ./abliteration-lora.gguf`}
            />
          </div>
          <p className="mt-4">
            To run Lucid2 on another model, see the{" "}
            <Link to="/docs/getting-started">getting started guide</Link>.
          </p>
        </section>
      </div>
    </div>
  );
}
