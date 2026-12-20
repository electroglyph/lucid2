import { useEffect } from "react";
import { Link, Route, Routes, useLocation } from "react-router";
import Benchmarks from "./Benchmarks.tsx";
import How from "./How.tsx";
import Models from "./Models.tsx";
import Quickstart, { CodeBlock } from "./Quickstart.tsx";
import { DISCORD_URL, HERETIC_URL, REPO_URL } from "./content.ts";

import Docs from "./Docs.tsx";

function ScrollManager() {
  const { pathname, hash } = useLocation();
  useEffect(() => {
    const target = hash ? document.getElementById(hash.slice(1)) : null;
    if (target) target.scrollIntoView();
    else window.scrollTo(0, 0);
  }, [pathname, hash]);
  return null;
}

function LogoMark() {
  return (
    <svg viewBox="0 0 20 22" width="20" height="22" aria-hidden="true">
      <path d="M1 1h4.5v15.5H19V21H1z" fill="#fff" />
      <rect x="8.5" y="7" width="6.5" height="6.5" rx="1" fill="#9fd0bb" />
    </svg>
  );
}

function Navbar() {
  return (
    <header className="border-b border-brand-dark bg-brand">
      <nav className="container flex h-[54px] items-center justify-between">
        <Link
          to="/"
          className="flex items-center gap-2.5 font-head text-[21px] font-bold tracking-tight text-white! no-underline!"
        >
          <LogoMark />
          Lucid2
        </Link>
        <ul className="flex items-center gap-1 text-[15.5px] font-semibold">
          {[
            ["Models", "/models"],
            ["Benchmarks", "/benchmarks"],
            ["Docs", "/docs"],
            ["Discord", DISCORD_URL],
            ["GitHub", REPO_URL],
          ].map(([text, href], i) => {
            const className =
              "block rounded-ui px-3 py-1.5 text-white/85! no-underline! hover:bg-brand-dark hover:text-white! hover:shadow-[inset_0_1px_3px_rgb(0_0_0/0.25)]";
            return (
              <li key={text} className={i === 3 ? "hidden sm:block" : ""}>
                {href.startsWith("/") ? (
                  <Link to={href} className={className}>
                    {text}
                  </Link>
                ) : (
                  <a href={href} className={className}>
                    {text}
                  </a>
                )}
              </li>
            );
          })}
        </ul>
      </nav>
    </header>
  );
}

function Hero() {
  return (
    <section
      id="top"
      className="border-b border-rule bg-band shadow-[inset_0_-1px_0_rgb(255_255_255/0.6)]"
    >
      <div className="container grid items-center gap-10 py-14 md:grid-cols-[7fr_5fr] md:py-20">
        <div>
          <h1 className="max-w-[18ch] text-balance text-[38px] font-bold sm:text-[46px]">
            Shared Subspace Steering
          </h1>
          <p className="mt-5 max-w-[54ch] text-[19px]">
            Lucid2 learns steering directions from paired groups of examples,
            searches for layers to edit, and verifies the selected weights on export.
          </p>
          <div className="mt-8 flex flex-wrap gap-3">
            <a href="#quickstart" className="btn btn-primary">
              Quickstart
            </a>
            <a href={REPO_URL} className="btn">
              GitHub
            </a>
            <Link to="/docs" className="btn">
              Docs
            </Link>
          </div>
        </div>

        <div className="panel min-w-0">
          <div className="panel-heading">Run end-to-end</div>
          <div>
            <CodeBlock
              code={`pip install "lucid2-toolkit[torch,search,hf]"

lucid2 run ./model --trials 12 --out ./export`}
            />
          </div>
          <div className="panel-footer">
            Handles model inspection, chat template and thinking-mode detection,
            prompt download, layer selection, search, verification, and baking
            automatically.
          </div>
        </div>
      </div>
    </section>
  );
}

function Why() {
  return (
    <section className="container pb-10 pt-12">
      <div className="well max-w-[820px] text-[18px]">
        Lucid2 discovers how layers write to the residual stream. Models that
        share those features can use the same implementation across architectures.
      </div>
    </section>
  );
}

function Footer() {
  return (
    <footer className="border-t border-rule bg-band">
      <div className="container grid gap-x-12 gap-y-6 py-9 text-[15.5px] md:grid-cols-[7fr_4fr]">
        <div className="max-w-[62ch] space-y-3">
          <p>
            Lucid2 is licensed under the{" "}
            <a href={`${REPO_URL}/blob/main/LICENSE`}>Apache License 2.0</a>. We
            request that you link back to the repository if you publish models
            abliterated with Lucid2. This is not required by the license, but it
            is greatly appreciated.
          </p>
          <p className="text-muted">
            While Lucid2 is an independent toolkit, it builds on directional
            refusal ablation by Arditi et al. (2024). We also acknowledge{" "}
            <a href={HERETIC_URL}>Heretic</a> for pioneering Optuna +
            KL-divergence optimization for automated abliteration, and thank{" "}
            <a href="https://huggingface.co/">Hugging Face</a> for sponsoring
            compute for the upstream project.
          </p>
        </div>
        <ul className="space-y-1.5 md:justify-self-end md:text-right">
          <li>
            <Link to="/docs">Documentation</Link>
          </li>
          <li>
            <Link to="/models">Models</Link>
          </li>
          <li>
            <Link to="/benchmarks">Benchmarks</Link>
          </li>
          <li>
            <a href={DISCORD_URL}>Discord</a>
          </li>
          <li>
            <a href={REPO_URL}>GitHub repository</a>
          </li>
          <li>
            <a href={`${REPO_URL}/tree/main/examples`}>Examples</a>
          </li>
          <li>
            <a href={`${REPO_URL}/issues`}>Issues</a>
          </li>
        </ul>
      </div>
    </footer>
  );
}

function Home() {
  return (
    <>
      <Hero />
      <Why />
      <How />
      <Quickstart />
    </>
  );
}

export default function App() {
  return (
    <>
      <ScrollManager />
      <Navbar />
      <main className="min-h-[70vh]">
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/models" element={<Models />} />
            <Route path="/benchmarks" element={<Benchmarks />} />
            <Route path="/docs" element={<Docs />} />
            <Route path="/docs/:slug" element={<Docs />} />
            <Route path="*" element={<Home />} />
          </Routes>
      </main>
      <Footer />
    </>
  );
}
